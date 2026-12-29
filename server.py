"""FastAPI backend serving the BookForYou modern web workbench.

    python server.py
"""
import csv
import ctypes
import io
import json
import os
import platform
import subprocess
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analyze_human_study import summarize_human_responses, write_summary_reports
from engine import DEMO_PRESETS, FREETEXT_PRESETS, BookForYouEngine

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
EVAL_MD_PATH = BASE_DIR / "results" / "eval.md"
EVAL_JSON_PATH = BASE_DIR / "results" / "eval.json"
EXTRACTION_EVAL_JSON_PATH = BASE_DIR / "results" / "extraction_eval.json"
LATENCY_JSON_PATH = BASE_DIR / "results" / "latency.json"
STUDY_ITEMS_PATH = BASE_DIR / "results" / "human_study" / "study_items.json"
ANSWER_KEY_PATH = BASE_DIR / "results" / "human_study" / "answer_key.json"
RESPONSES_CSV_PATH = BASE_DIR / "results" / "human_study" / "responses.csv"
SAMPLE_JSON_PATH = BASE_DIR / "data" / "sample.json"


class RecommendRequest(BaseModel):
    query_mode: Literal["catalog", "freetext", "sample", "tropes"] = "catalog"
    catalog_idxs: list[int] = Field(default_factory=lambda: [5622])
    synopsis: str = ""
    sample_qids: list[str] = Field(default_factory=lambda: ["Q1"])
    tropes: list[str] = Field(default_factory=list)
    exec_mode: str = "precomputed"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    lam: float = Field(default=0.5, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=25)


class LatencyTestRequest(BaseModel):
    catalog_idx: int = 5622
    device: Literal["cpu", "cuda", "auto"] = "cpu"


class HumanAnswerItem(BaseModel):
    query_id: str
    relevance_a: int = Field(ge=1, le=5)
    relevance_b: int = Field(ge=1, le=5)
    explainability: int = Field(ge=1, le=5)
    preference: Literal["A", "B"]


class HumanSubmitRequest(BaseModel):
    respondent_id: str
    notes: str = ""
    answers: list[HumanAnswerItem]


class CsvUploadRequest(BaseModel):
    filename: str = "uploaded.csv"
    csv_text: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = BookForYouEngine(base_dir=BASE_DIR)
    app.state.infer_lock = threading.Lock()
    yield


app = FastAPI(title="BookForYou API", lifespan=lifespan)
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _get_engine() -> BookForYouEngine:
    eng = getattr(app.state, "engine", None)
    if eng is None:
        eng = BookForYouEngine(base_dir=BASE_DIR)
        app.state.engine = eng
    if not hasattr(app.state, "infer_lock"):
        app.state.infer_lock = threading.Lock()
    return eng


_STATIC_HW_CACHE: dict | None = None


def _get_static_hw_info() -> dict:
    global _STATIC_HW_CACHE
    if _STATIC_HW_CACHE is not None:
        return _STATIC_HW_CACHE

    cpu_name = platform.processor() or platform.machine() or "Unknown CPU"
    gpus: list[dict] = []

    if os.name == "nt":
        try:
            ps_cmd = (
                "$cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);"
                "$gpus=@(Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM);"
                "@{cpu=$cpu;gpus=$gpus} | ConvertTo-Json -Compress"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out:
                parsed = json.loads(out)
                if parsed.get("cpu"):
                    cpu_name = str(parsed["cpu"]).strip()
                raw_gpus = parsed.get("gpus") or []
                if isinstance(raw_gpus, dict):
                    raw_gpus = [raw_gpus]
                for g in raw_gpus:
                    name = str((g or {}).get("Name") or "").strip()
                    if not name:
                        continue
                    low = name.lower()
                    vendor = "NVIDIA" if "nvidia" in low else "AMD" if ("amd" in low or "radeon" in low) else "Intel" if "intel" in low else "Other"
                    ram_bytes = (g or {}).get("AdapterRAM") or 0
                    vram_gb = round(float(ram_bytes) / (1024 ** 3), 2) if ram_bytes else None
                    gpus.append({"name": name, "vendor": vendor, "vram_gb": vram_gb})
        except Exception:
            pass

    if not gpus and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpus.append({
            "name": torch.cuda.get_device_name(0),
            "vendor": "NVIDIA",
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        })

    _STATIC_HW_CACHE = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_name": cpu_name,
        "cpu_threads": os.cpu_count() or 1,
        "gpus": gpus,
    }
    return _STATIC_HW_CACHE


def _detect_hardware_specs() -> dict:
    static = _get_static_hw_info()
    ram_total_gb = None
    ram_free_gb = None
    ram_used_pct = None

    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            mem = MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                ram_total_gb = round(mem.ullTotalPhys / (1024 ** 3), 2)
                ram_free_gb = round(mem.ullAvailPhys / (1024 ** 3), 2)
                ram_used_pct = int(mem.dwMemoryLoad)
        except Exception:
            pass

    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        backend = "CUDA (NVIDIA)"
        active_compute = f"{torch.cuda.get_device_name(0)} ({round(props.total_memory / (1024 ** 3), 1)} GB VRAM)"
        backend_note = "Akselerasi GPU NVIDIA CUDA aktif untuk inferensi SBERT & BART."
    elif has_mps:
        backend = "MPS (Apple Silicon)"
        active_compute = "Apple GPU (MPS)"
        backend_note = "Akselerasi Apple Metal aktif."
    else:
        backend = "CPU (PyTorch)"
        active_compute = static["cpu_name"]
        has_amd = any(g.get("vendor") == "AMD" for g in static["gpus"])
        backend_note = (
            "GPU AMD terdeteksi. Di Windows, PyTorch standar memakai CPU (AMD ROCm hanya tersedia di Linux; mode Precomputed tetap <10 ms)."
            if has_amd
            else "CUDA is not available; live inference runs on CPU (Pre-computed mode remains <10 ms)."
        )

    return {
        **static,
        "ram_total_gb": ram_total_gb,
        "ram_free_gb": ram_free_gb,
        "ram_used_pct": ram_used_pct,
        "has_cuda": has_cuda,
        "pytorch_version": torch.__version__,
        "pytorch_backend": backend,
        "active_compute": active_compute,
        "backend_note": backend_note,
    }


def _parse_eval_md(md_text: str) -> dict[str, dict]:
    """Parse section-headed Markdown tables from results/eval.md."""
    tables: dict[str, dict] = {}
    current_section = "root"
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if len(buf) >= 3:
            headers = [c.strip() for c in buf[0].strip("|").split("|")]
            rows = []
            for raw in buf[2:]:
                cols = [c.strip() for c in raw.strip("|").split("|")]
                if len(cols) == len(headers):
                    rows.append(cols)
            if rows:
                tables[current_section] = {"headers": headers, "rows": rows}
        buf = []

    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("## "):
            flush()
            current_section = s[3:].strip()
        elif s.startswith("|") and s.endswith("|"):
            buf.append(s)
        elif buf:
            flush()
    flush()
    return tables


def _load_eval_payload() -> dict:
    eval_json = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8")) if EVAL_JSON_PATH.exists() else {}
    raw_md = EVAL_MD_PATH.read_text(encoding="utf-8") if EVAL_MD_PATH.exists() else ""
    parsed = _parse_eval_md(raw_md) if raw_md else {}
    return {
        "json": eval_json,
        "main_table": parsed.get("Tabel utama (test)"),
        "wilcoxon_table": parsed.get("Uji signifikansi (Wilcoxon dua sisi, Hybrid vs sistem lain, NDCG@10)"),
        "threshold_table": parsed.get("Ambang relevansi (test, NDCG@10)"),
        "raw_md": raw_md,
    }


def _load_human_summary(eval_json: dict) -> dict:
    if not RESPONSES_CSV_PATH.exists() or not ANSWER_KEY_PATH.exists():
        return {"status": "empty", "n_rows": 0, "n_respondents": 0}
    try:
        df = pd.read_csv(RESPONSES_CSV_PATH, encoding="utf-8")
    except pd.errors.EmptyDataError:
        return {"status": "empty", "n_rows": 0, "n_respondents": 0}
    if df.empty:
        return {"status": "empty", "n_rows": 0, "n_respondents": 0}
    answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
    return summarize_human_responses(df, answer_key, eval_json)


def _pack_pool_response(eng: BookForYouEngine, res: dict) -> dict:
    ctx = res["eval_context"]
    kind = ctx["kind"]
    gt_avail = kind in ("catalog", "sample")
    q_orig = set(ctx["query_orig_tags"])
    tq_set = set(res["query"]["tags"])
    n_tq = len(tq_set)

    corpus_rel_by_thr: dict[str, int] = {}
    if kind == "catalog":
        q_mask = np.zeros(len(eng.vocab), dtype=np.float32)
        for t in q_orig:
            ix = eng.tag_to_ix.get(t)
            if ix is not None:
                q_mask[ix] = 1.0
        shared_counts = (eng.M @ q_mask).astype(np.int16)
        for ix in ctx["exclude_idxs"]:
            shared_counts[int(ix)] = -1
        for thr in range(2, 9):
            corpus_rel_by_thr[str(thr)] = int((shared_counts >= thr).sum())
        corpus_records = eng.catalog
    elif kind == "sample":
        for thr in range(2, 9):
            corpus_rel_by_thr[str(thr)] = sum(
                1 for c in ctx["pool"] if len(q_orig & c["tags"]) >= thr
            )
        corpus_records = eng.load_sample_dataset()["catalog"]
    else:
        corpus_records = eng.catalog

    packed_pool: list[dict] = []
    for rank_sbert, c in enumerate(ctx["pool"], start=1):
        cat_idx = int(c["catalog_idx"])
        book = corpus_records[cat_idx]
        cand_tags = c["tags"]
        matched = sorted(tq_set & cand_tags)
        unmatched_q = sorted(tq_set - cand_tags)
        extra = sorted(cand_tags - tq_set)
        packed_pool.append(
            {
                "catalog_idx": cat_idx,
                "book_id": str(c["id"]),
                "title": book["title"],
                "description": book["description"],
                "n_ratings": int(book.get("n_ratings", 0)),
                "popular": bool(c["popular"]),
                "rank_sbert": rank_sbert,
                "sbert_score": round(float(c["sbert"]), 6),
                "ato_score": round(float(c["ato"]), 6),
                "n_matched": len(matched),
                "n_extra": len(extra),
                "n_query_tags": n_tq,
                "matched_tags": matched,
                "unmatched_query_tags": unmatched_q,
                "extra_candidate_tags": extra,
                "orig_shared_count": len(q_orig & cand_tags) if gt_avail else 0,
            }
        )

    return {
        "query": res["query"],
        "config": res["config"],
        "timings_ms": res["timings_ms"],
        "eval_meta": {
            "kind": kind,
            "ground_truth_available": gt_avail,
            "n_query_orig_tags": len(q_orig),
            "corpus_rel_by_thr": corpus_rel_by_thr,
        },
        "pool": packed_pool,
    }


@app.get("/")
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend web/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def api_health():
    eng = _get_engine()
    return {
        "status": "ok",
        "catalog_size": len(eng.catalog),
        "vocab_size": len(eng.vocab),
    }


@app.get("/api/bootstrap")
def api_bootstrap():
    eng = _get_engine()
    eval_payload = _load_eval_payload()
    extraction_eval_data = (
        json.loads(EXTRACTION_EVAL_JSON_PATH.read_text(encoding="utf-8"))
        if EXTRACTION_EVAL_JSON_PATH.exists()
        else None
    )
    latency_data = (
        json.loads(LATENCY_JSON_PATH.read_text(encoding="utf-8"))
        if LATENCY_JSON_PATH.exists()
        else None
    )
    study_items = (
        json.loads(STUDY_ITEMS_PATH.read_text(encoding="utf-8"))
        if STUDY_ITEMS_PATH.exists()
        else {"queries": []}
    )

    enriched_presets = []
    for p in DEMO_PRESETS:
        b = eng.catalog[p["catalog_idx"]]
        desc = b["description"]
        enriched_presets.append(
            {
                **p,
                "book_id": str(b["id"]),
                "n_ratings": int(b.get("n_ratings", 0)),
                "description_short": desc[:140] + ("..." if len(desc) > 140 else ""),
            }
        )

    sample_queries = []
    if SAMPLE_JSON_PATH.exists():
        raw_s = json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))
        for qid, qdata in raw_s.get("query_books", {}).items():
            sample_queries.append(
                {
                    "query_id": qid,
                    "title": f"Query Book {qid}",
                    "synopsis": qdata.get("synopsis", ""),
                    "t_q": qdata.get("t_q", []),
                }
            )

    return {
        "catalog_size": len(eng.catalog),
        "vocab_size": len(eng.vocab),
        "has_cuda": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hardware": _detect_hardware_specs(),
        "demo_presets": enriched_presets,
        "freetext_presets": [
            {"label": k, "synopsis": v} for k, v in FREETEXT_PRESETS.items()
        ],
        "sample_queries": sample_queries,
        "top_tropes": eng.get_top_tropes(limit=40),
        "eval": eval_payload,
        "extraction_eval": extraction_eval_data,
        "latency": latency_data,
        "human_study": {
            "study_items": study_items,
            "summary": _load_human_summary(eval_payload.get("json") or {}),
        },
    }


@app.get("/api/hardware")
def api_hardware():
    return _detect_hardware_specs()


@app.get("/api/search")
def api_search(q: str = Query(default=""), limit: int = Query(default=30, ge=1, le=80)):
    eng = _get_engine()
    return {"results": eng.search_catalog(q, limit=limit)}


@app.post("/api/recommend")
def api_recommend(req: RecommendRequest):
    eng = _get_engine()
    lock = app.state.infer_lock
    try:
        with lock:
            if req.query_mode == "catalog":
                mode = req.exec_mode if req.exec_mode in ("precomputed", "live") else "precomputed"
                res = eng.recommend_multi_catalog(
                    req.catalog_idxs,
                    lam=req.lam,
                    top_k=req.top_k,
                    pool_size=100,
                    mode=mode,
                    device=req.device,
                )
            elif req.query_mode == "freetext":
                mode = (
                    req.exec_mode
                    if req.exec_mode in ("modular_fast", "closed_vocab", "live", "bart_zeroshot")
                    else "modular_fast"
                )
                res = eng.recommend_text(
                    req.synopsis,
                    lam=req.lam,
                    top_k=req.top_k,
                    pool_size=100,
                    mode=mode,
                    device=req.device,
                    use_cache=True,
                )
            elif req.query_mode == "tropes":
                res = eng.recommend_tropes(
                    req.tropes,
                    lam=req.lam,
                    top_k=req.top_k,
                    pool_size=100,
                )
            else:
                mode = "bart_zeroshot" if req.exec_mode == "bart_zeroshot" else "precomputed"
                res = eng.recommend_sample(
                    query_ids=req.sample_qids,
                    lam=req.lam,
                    top_k=req.top_k,
                    mode=mode,
                    device=req.device,
                )
    except (ValueError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _pack_pool_response(eng, res)


@app.post("/api/latency-test")
def api_latency_test(req: LatencyTestRequest):
    eng = _get_engine()
    if not (0 <= req.catalog_idx < len(eng.catalog)):
        raise HTTPException(status_code=400, detail="Invalid catalog_idx.")
    dev = "cuda" if (req.device == "cuda" and torch.cuda.is_available()) else "cpu"
    with app.state.infer_lock:
        eng.warm_models(device=dev, include_bart=True, include_sbert=True)
        res_live = eng.recommend_catalog(req.catalog_idx, lam=0.5, top_k=5, mode="live", device=dev)
        res_pre = eng.recommend_catalog(req.catalog_idx, lam=0.5, top_k=5, mode="precomputed")

    t_live = float(res_live["timings_ms"]["total_ms"])
    t_pre = max(float(res_pre["timings_ms"]["total_ms"]), 0.001)
    return {
        "book_title": eng.catalog[req.catalog_idx]["title"],
        "device": dev.upper(),
        "live": res_live["timings_ms"],
        "precomputed": res_pre["timings_ms"],
        "speedup": round(t_live / t_pre, 2),
        "reduction_pct": round(100.0 * (1.0 - t_pre / t_live), 4) if t_live > 0 else 0.0,
    }


@app.post("/api/human-study/submit")
def api_human_submit(req: HumanSubmitRequest):
    rid = req.respondent_id.strip()
    if not rid:
        raise HTTPException(status_code=400, detail="Respondent ID / Short Name is required.")
    if not req.answers:
        raise HTTPException(status_code=400, detail="At least one query evaluation must be submitted.")

    RESPONSES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not RESPONSES_CSV_PATH.exists() or RESPONSES_CSV_PATH.stat().st_size == 0
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    with RESPONSES_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "timestamp",
                    "respondent_id",
                    "query_id",
                    "relevance_a",
                    "relevance_b",
                    "explainability",
                    "preference",
                    "notes",
                ]
            )
        for ans in req.answers:
            writer.writerow(
                [
                    now_iso,
                    rid,
                    ans.query_id,
                    ans.relevance_a,
                    ans.relevance_b,
                    ans.explainability,
                    ans.preference,
                    req.notes.strip(),
                ]
            )

    eval_json = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8")) if EVAL_JSON_PATH.exists() else {}
    summary = _load_human_summary(eval_json)
    if summary.get("status") == "ok":
        write_summary_reports(summary, RESPONSES_CSV_PATH.parent)
    return {"status": "ok", "respondent_id": rid, "summary": summary}


@app.post("/api/human-study/upload-csv")
def api_human_upload_csv(req: CsvUploadRequest):
    if not req.csv_text.strip():
        raise HTTPException(status_code=400, detail="CSV file is empty.")
    if not ANSWER_KEY_PATH.exists():
        raise HTTPException(status_code=500, detail="answer_key.json file not found.")
    try:
        df = pd.read_csv(io.StringIO(req.csv_text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {exc}") from exc

    answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
    eval_json = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8")) if EVAL_JSON_PATH.exists() else {}
    try:
        summary = summarize_human_responses(df, answer_key, eval_json)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "filename": req.filename, "summary": summary}


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
