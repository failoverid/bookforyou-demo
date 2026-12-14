"""Benchmark end-to-end query latency across execution modes for BookForYou.

    python benchmark_latency.py

Measures real execution times on the 5 DEMO_PRESETS books (after 1 warmup query per
neural configuration) and writes:
    results/latency.json
    results/latency.md
"""
import json
import os
import platform
import statistics
from datetime import datetime
from pathlib import Path

import torch

from engine import DEMO_PRESETS, BookForYouEngine


def _get_cpu_name() -> str:
    proc = platform.processor()
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except OSError:
            pass
    return proc or platform.machine()


def _summarize_runs(runs: list[dict], key: str, label: str, device_label: str) -> dict:
    totals = [r["timings_ms"]["total_ms"] for r in runs]
    st1a = [r["timings_ms"]["stage1a_ms"] for r in runs]
    st1b = [r["timings_ms"]["stage1b_ms"] for r in runs]
    st2 = [r["timings_ms"]["stage2_ms"] for r in runs]
    mean_ms = statistics.mean(totals)
    return {
        "key": key,
        "label": label,
        "device": device_label,
        "n_queries": len(runs),
        "mean_stage1a_ms": round(statistics.mean(st1a), 3),
        "mean_stage1b_ms": round(statistics.mean(st1b), 3),
        "mean_stage2_ms": round(statistics.mean(st2), 3),
        "mean_total_ms": round(mean_ms, 3),
        "median_total_ms": round(statistics.median(totals), 3),
        "min_total_ms": round(min(totals), 3),
        "max_total_ms": round(max(totals), 3),
        "mean_total_s": round(mean_ms / 1000.0, 4),
        "per_query": [
            {
                "query_id": r["query_id"],
                "title": r["title"],
                **r["timings_ms"],
            }
            for r in runs
        ],
    }


def run_benchmark(base_dir: Path | None = None) -> dict:
    eng = BookForYouEngine(base_dir=base_dir)
    out_dir = eng.base_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
    cpu_name = _get_cpu_name()
    best_dev = "cuda" if has_cuda else "cpu"

    warmup_idx = DEMO_PRESETS[0]["catalog_idx"]
    warmup_desc = eng.catalog[warmup_idx]["description"]

    modes_summary: list[dict] = []

    # 1. Live Inference CPU
    print("Benchmarking 1/4: Live Inference (BART beam=4 + SBERT, CPU)...", flush=True)
    eng.warm_models(device="cpu", include_bart=True, include_sbert=True)
    eng.recommend_catalog(warmup_idx, lam=0.5, top_k=5, mode="live", device="cpu")
    cpu_runs = []
    for p in DEMO_PRESETS:
        res = eng.recommend_catalog(p["catalog_idx"], lam=0.5, top_k=5, mode="live", device="cpu")
        cpu_runs.append({"query_id": p["query_id"], "title": p["label"], "timings_ms": res["timings_ms"]})
        print(f"  CPU Live {p['query_id']}: {res['timings_ms']['total_ms']:.1f} ms", flush=True)
    modes_summary.append(
        _summarize_runs(cpu_runs, "live_cpu", "Live Inference (BART beam=4 + SBERT, CPU)", "CPU")
    )

    # 2. Live Inference GPU (if CUDA available)
    if has_cuda:
        print(f"Benchmarking 2/4: Live Inference (BART beam=4 + SBERT, GPU: {gpu_name})...", flush=True)
        eng.warm_models(device="cuda", include_bart=True, include_sbert=True)
        eng.recommend_catalog(warmup_idx, lam=0.5, top_k=5, mode="live", device="cuda")
        gpu_runs = []
        for p in DEMO_PRESETS:
            res = eng.recommend_catalog(p["catalog_idx"], lam=0.5, top_k=5, mode="live", device="cuda")
            gpu_runs.append({"query_id": p["query_id"], "title": p["label"], "timings_ms": res["timings_ms"]})
            print(f"  GPU Live {p['query_id']}: {res['timings_ms']['total_ms']:.1f} ms", flush=True)
        modes_summary.append(
            _summarize_runs(gpu_runs, "live_gpu", "Live Inference (BART beam=4 + SBERT, GPU)", f"GPU ({gpu_name})")
        )

    # 3. Modular Fast Free-Text (uncached SBERT + k-NN)
    print(f"Benchmarking 3/4: Modular Fast Free-Text (SBERT + k-NN, uncached, {best_dev.upper()})...", flush=True)
    eng.warm_models(device=best_dev, include_bart=False, include_sbert=True)
    eng.recommend_text(warmup_desc, lam=0.5, top_k=5, mode="modular_fast", device=best_dev, use_cache=False)
    fast_runs = []
    for p in DEMO_PRESETS:
        desc = eng.catalog[p["catalog_idx"]]["description"]
        res = eng.recommend_text(desc, lam=0.5, top_k=5, mode="modular_fast", device=best_dev, use_cache=False)
        fast_runs.append({"query_id": p["query_id"], "title": p["label"], "timings_ms": res["timings_ms"]})
        print(f"  Modular Fast {p['query_id']}: {res['timings_ms']['total_ms']:.2f} ms", flush=True)
    modes_summary.append(
        _summarize_runs(
            fast_runs,
            "modular_fast",
            f"Modular Fast Free-Text (SBERT + k-NN, uncached, {best_dev.upper()})",
            best_dev.upper(),
        )
    )

    # 4. Modular Pre-computed Lookup (averaged over 5 runs per book)
    print("Benchmarking 4/4: Modular Pre-computed Lookup (Catalog, 5 repeats/query)...", flush=True)
    eng.recommend_catalog(warmup_idx, lam=0.5, top_k=5, mode="precomputed")
    pre_runs = []
    for p in DEMO_PRESETS:
        reps = [eng.recommend_catalog(p["catalog_idx"], lam=0.5, top_k=5, mode="precomputed") for _ in range(5)]
        avg_timings = {
            k: round(statistics.mean(r["timings_ms"][k] for r in reps), 3)
            for k in reps[0]["timings_ms"]
        }
        pre_runs.append({"query_id": p["query_id"], "title": p["label"], "timings_ms": avg_timings})
        print(f"  Pre-computed {p['query_id']}: {avg_timings['total_ms']:.3f} ms", flush=True)
    modes_summary.append(
        _summarize_runs(pre_runs, "precomputed", "Modular Pre-computed Lookup (Catalog)", "Lookup RAM")
    )

    by_key = {m["key"]: m for m in modes_summary}
    cpu_ms = by_key["live_cpu"]["mean_total_ms"]
    gpu_ms = by_key["live_gpu"]["mean_total_ms"] if "live_gpu" in by_key else None

    for m in modes_summary:
        cur_ms = m["mean_total_ms"]
        m["speedup_vs_cpu_live"] = round(cpu_ms / cur_ms, 2) if cur_ms > 0 else None
        m["reduction_vs_cpu_pct"] = round(100.0 * (1.0 - cur_ms / cpu_ms), 4) if cpu_ms > 0 else None
        if gpu_ms is not None:
            m["speedup_vs_gpu_live"] = round(gpu_ms / cur_ms, 2) if cur_ms > 0 else None
            m["reduction_vs_gpu_pct"] = round(100.0 * (1.0 - cur_ms / gpu_ms), 4) if gpu_ms > 0 else None
        else:
            m["speedup_vs_gpu_live"] = None
            m["reduction_vs_gpu_pct"] = None

    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hardware": {
            "cpu": cpu_name,
            "gpu": gpu_name,
            "cuda_available": has_cuda,
            "torch_version": torch.__version__,
        },
        "catalog_size": len(eng.catalog),
        "vocab_size": len(eng.vocab),
        "queries": [{"query_id": p["query_id"], "catalog_idx": p["catalog_idx"], "title": p["label"]} for p in DEMO_PRESETS],
        "modes": modes_summary,
    }

    json_path = out_dir / "latency.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# Benchmark Latensi BookForYou",
        "",
        f"- Waktu pengukuran: `{payload['generated_at']}`",
        f"- Ukuran katalog: **{payload['catalog_size']:,} buku**, {payload['vocab_size']} tag trope",
        f"- CPU: `{cpu_name}`",
        f"- GPU: `{gpu_name or 'Tidak tersedia'}`",
        "- Metodologi: 5 buku query dari `DEMO_PRESETS`, didahului 1 kali *warmup* per konfigurasi neural (`torch.cuda.synchronize()` aktif untuk GPU). Mode *Pre-computed Lookup* dirata-rata dari 5 pengulangan per buku.",
        "",
        "## Ringkasan Perbandingan Latensi",
        "",
        "| Mode Eksekusi | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Rata-rata Total (ms) | Rata-rata (detik) | Speedup vs CPU Live | Penghematan vs CPU | Speedup vs GPU Live | Penghematan vs GPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in modes_summary:
        sp_gpu = f"{m['speedup_vs_gpu_live']:.1f}x" if m["speedup_vs_gpu_live"] is not None else "-"
        red_gpu = f"{m['reduction_vs_gpu_pct']:.2f}%" if m["reduction_vs_gpu_pct"] is not None else "-"
        md_lines.append(
            f"| {m['label']} | {m['mean_stage1a_ms']:.2f} | {m['mean_stage1b_ms']:.2f} | "
            f"{m['mean_stage2_ms']:.2f} | {m['mean_total_ms']:.2f} | {m['mean_total_s']:.4f} s | "
            f"{m['speedup_vs_cpu_live']:.1f}x | {m['reduction_vs_cpu_pct']:.2f}% | {sp_gpu} | {red_gpu} |"
        )

    md_lines.extend(["", "## Rincian per Buku Kueri", ""])
    for m in modes_summary:
        md_lines.extend([
            f"### {m['label']}",
            "",
            "| Query | Judul | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Total (ms) |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in m["per_query"]:
            md_lines.append(
                f"| {row['query_id']} | {row['title']} | {row['stage1a_ms']:.2f} | "
                f"{row['stage1b_ms']:.2f} | {row['stage2_ms']:.2f} | {row['total_ms']:.2f} |"
            )
        md_lines.append("")

    md_path = out_dir / "latency.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved {json_path} and {md_path}")
    return payload


if __name__ == "__main__":
    run_benchmark()
