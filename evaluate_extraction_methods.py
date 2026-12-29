"""Evaluate and compare all Stage 1A trope extraction methods against the paper's Fine-tuned BART.

    python evaluate_extraction_methods.py [--zeroshot-n 100] [--lam 0.6]

Compares:
1. Paper (Stage 1A): Fine-tuned BART (models/bart-tropes)
2. Additional 1: Modular Fast (SBERT + k-NN + Smoothed IDF)
3. Additional 2: Fast Closed-Vocab (Regex + SBERT Tag Match)
4. Additional 3: BART Zero-Shot (facebook/bart-large-mnli)
Plus SBERT-Only (lambda=1.0) as the retrieval baseline.

Measures:
- Stage 1A trope extraction quality (P@5, P@10, R@10, F1@10, Hallucination %, Latency ms)
- Stage 2 end-to-end recommendation relevance (nDCG@10 [95% CI], MRR, P@10, Serendipity, Trope Match)
- Multi-threshold relevance sensitivity (thr = 5..10 shared original tags)
- Paired two-sided Wilcoxon significance tests vs SBERT-Only and vs Fine-tuned BART.

Writes results/extraction_eval.md and results/extraction_eval.json.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from engine import BookForYouEngine

BASE_DIR = Path(__file__).resolve().parent


def dcg(rel: np.ndarray | list[int]) -> float:
    return float(sum(int(r) / np.log2(i + 2) for i, r in enumerate(rel)))


def eval_stage1a(pred_tags: list[str], true_tags: set[str], vocab_set: set[str]) -> dict:
    p5 = sum(t in true_tags for t in pred_tags[:5]) / 5.0
    p10 = sum(t in true_tags for t in pred_tags[:10]) / 10.0
    r10 = sum(t in true_tags for t in pred_tags[:10]) / len(true_tags) if true_tags else 0.0
    f1_10 = (2 * p10 * r10 / (p10 + r10)) if (p10 + r10) > 0 else 0.0
    halluc = sum(t not in vocab_set for t in pred_tags)
    return {
        "n_tags": len(pred_tags),
        "p5": p5,
        "p10": p10,
        "r10": r10,
        "f1_10": f1_10,
        "halluc": halluc,
    }


def eval_stage2(
    top_idxs: np.ndarray,
    sh: np.ndarray,
    tq: set[str],
    tagsets: list[set[str]],
    pop_mask: np.ndarray,
    k: int = 10,
    thr: int = 5,
) -> dict:
    rel = (sh[top_idxs] >= thr).astype(int)
    total_rel = int((sh >= thr).sum())
    idcg = dcg([1] * min(total_rel, k))
    seen = set().union(*(tagsets[int(j)] for j in top_idxs)) if len(top_idxs) else set()
    return {
        "ndcg": dcg(rel) / idcg if idcg > 0 else 0.0,
        "mrr": next((1.0 / i for i, x in enumerate(rel, 1) if x), 0.0),
        "p": float(rel.sum()) / k,
        "seren": sum(1 for j, x in zip(top_idxs, rel) if x and not pop_mask[int(j)]) / k,
        "tmr": len(tq & seen) / len(tq) if tq else float("nan"),
    }


def top_idx(scores: np.ndarray, q: int, n: int) -> np.ndarray:
    s = scores.copy()
    s[q] = -np.inf
    p = np.argpartition(-s, n)[:n]
    return p[np.argsort(-s[p], kind="stable")]


def bootstrap_ci(vals: list[float], rng: np.random.Generator) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    bs = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--zeroshot-n", type=int, default=100, help="number of test queries for BART Zero-Shot (0 to skip)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--thr", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.6)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    eng = BookForYouEngine(base_dir=BASE_DIR)
    cat = eng.catalog
    n_cat = len(cat)
    pos = {b["id"]: i for i, b in enumerate(cat)}
    vocab_set = set(eng.vocab)
    split = json.loads((BASE_DIR / "data" / "split.json").read_text(encoding="utf-8"))

    # Reproduce exact validation/test split from evaluate.py (seed=42)
    random.seed(42)
    held = [pos[i] for i in split["eval"] if i in pos]
    cand = random.sample(held, min(args.queries, len(held)))
    sh_map: dict[int, np.ndarray] = {}
    keep: list[int] = []
    for q in cand:
        sh = (eng.M @ eng.M[q]).astype(np.int16)
        sh[q] = -1
        if (sh >= args.thr).any():
            sh_map[q] = sh
            keep.append(q)
    random.shuffle(keep)
    half = len(keep) // 2
    test = keep[half:]
    print(f"Loaded {n_cat} catalog books | test queries: {len(test)}")

    # Load cached Fine-tuned BART query tags from evaluate.py
    qcache_path = BASE_DIR / "data" / "cache" / "query_tags.json"
    bart_cache = json.loads(qcache_path.read_text(encoding="utf-8")) if qcache_path.exists() else {}

    # Cache for additional methods so re-runs are fast
    ext_cache_path = BASE_DIR / "data" / "cache" / "extraction_eval_tags.json"
    ext_cache = json.loads(ext_cache_path.read_text(encoding="utf-8")) if ext_cache_path.exists() else {}
    for key in ("modular_fast", "closed_vocab", "bart_zeroshot"):
        ext_cache.setdefault(key, {})
        ext_cache.setdefault(f"{key}_ms", {})

    # Pre-warm SBERT vocab embeddings once before timing closed_vocab
    _ = eng._get_vocab_embeddings(eng.vocab, device=args.device)

    methods = [
        ("bart_finetuned", "Fine-tuned BART (Paper)"),
        ("modular_fast", "Modular Fast (SBERT + k-NN + IDF)"),
        ("closed_vocab", "Fast Closed-Vocab (Regex + SBERT Tag)"),
        ("bart_zeroshot", "BART Zero-Shot (bart-large-mnli)"),
    ]

    # 1. Extract tags for all test queries
    extracted: dict[str, dict[int, list[str]]] = {m[0]: {} for m in methods}
    latencies_ms: dict[str, list[float]] = {m[0]: [] for m in methods}

    for q in test:
        sq = str(q)
        if sq in bart_cache:
            extracted["bart_finetuned"][q] = list(bart_cache[sq])
        else:
            t0 = time.perf_counter()
            extracted["bart_finetuned"][q] = eng.extract_tropes_bart(cat[q]["description"], device=args.device)
            latencies_ms["bart_finetuned"].append((time.perf_counter() - t0) * 1000.0)

        if sq in ext_cache["modular_fast"]:
            extracted["modular_fast"][q] = list(ext_cache["modular_fast"][sq])
            if sq in ext_cache["modular_fast_ms"]:
                latencies_ms["modular_fast"].append(float(ext_cache["modular_fast_ms"][sq]))
        else:
            t0 = time.perf_counter()
            tags_knn = eng.extract_tropes_knn(eng.E[q], top_neighbors=25, top_n=10, exclude_idx=q)
            dt = (time.perf_counter() - t0) * 1000.0
            extracted["modular_fast"][q] = tags_knn
            ext_cache["modular_fast"][sq] = tags_knn
            ext_cache["modular_fast_ms"][sq] = round(dt, 4)
            latencies_ms["modular_fast"].append(dt)

        if sq in ext_cache["closed_vocab"]:
            extracted["closed_vocab"][q] = list(ext_cache["closed_vocab"][sq])
            if sq in ext_cache["closed_vocab_ms"]:
                latencies_ms["closed_vocab"].append(float(ext_cache["closed_vocab_ms"][sq]))
        else:
            t0 = time.perf_counter()
            tags_cv = eng.extract_tropes_closed_vocab(
                cat[q]["description"], vocab_list=eng.vocab, top_n=8, device=args.device, q_vec=eng.E[q]
            )
            dt = (time.perf_counter() - t0) * 1000.0
            extracted["closed_vocab"][q] = tags_cv
            ext_cache["closed_vocab"][sq] = tags_cv
            ext_cache["closed_vocab_ms"][sq] = round(dt, 4)
            latencies_ms["closed_vocab"].append(dt)

    # Zero-shot subset (deterministic first N test queries)
    zs_queries = test[: min(args.zeroshot_n, len(test))] if args.zeroshot_n > 0 else []
    if zs_queries:
        print(f"Running BART Zero-Shot on {len(zs_queries)} test queries...")
        for idx, q in enumerate(zs_queries, 1):
            sq = str(q)
            if sq in ext_cache["bart_zeroshot"]:
                extracted["bart_zeroshot"][q] = list(ext_cache["bart_zeroshot"][sq])
                if sq in ext_cache["bart_zeroshot_ms"]:
                    latencies_ms["bart_zeroshot"].append(float(ext_cache["bart_zeroshot_ms"][sq]))
            else:
                t0 = time.perf_counter()
                tags_zs = eng.extract_tropes_bart_zeroshot(
                    cat[q]["description"], vocab_list=eng.vocab, top_n=8, device=args.device
                )
                dt = (time.perf_counter() - t0) * 1000.0
                extracted["bart_zeroshot"][q] = tags_zs
                ext_cache["bart_zeroshot"][sq] = tags_zs
                ext_cache["bart_zeroshot_ms"][sq] = round(dt, 4)
                latencies_ms["bart_zeroshot"].append(dt)
                if idx % 10 == 0 or idx == len(zs_queries):
                    print(f"  Zero-Shot {idx}/{len(zs_queries)} ({dt:.1f} ms)", flush=True)
                    ext_cache_path.write_text(json.dumps(ext_cache), encoding="utf-8")

    ext_cache_path.write_text(json.dumps(ext_cache), encoding="utf-8")

    # Reference latency for Fine-tuned BART from latency.json if cached in query_tags.json
    lat_path = BASE_DIR / "results" / "latency.json"
    bart_ref_ms = None
    if lat_path.exists():
        lat_data = json.loads(lat_path.read_text(encoding="utf-8"))
        for row in lat_data.get("modes", []):
            if "CPU" in row.get("label", "") and "Live" in row.get("label", ""):
                bart_ref_ms = row.get("stage1a_ms")

    # 2. Precompute SBERT top-100 pool per test query
    pools: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for q in test:
        s_all = eng.E @ eng.E[q]
        pool = top_idx(s_all, q, args.pool)
        pools[q] = (pool, s_all[pool])

    # 3. Compute Stage 1A metrics & Stage 2 metrics
    stage1a_summary: dict[str, dict] = {}
    stage2_summary: dict[str, dict] = {}
    per_query_ndcg: dict[str, dict[int, float]] = {"sbert_only": {}}
    ranked_lists: dict[str, dict[int, np.ndarray]] = {"sbert_only": {}}

    sbert_metrics = []
    for q in test:
        pool, _ = pools[q]
        top_sbert = pool[: args.k]
        ranked_lists["sbert_only"][q] = top_sbert
        m = eval_stage2(top_sbert, sh_map[q], set(), eng.tagsets, eng.popular_mask, k=args.k, thr=args.thr)
        sbert_metrics.append(m)
        per_query_ndcg["sbert_only"][q] = m["ndcg"]

    rng = np.random.default_rng(42)
    lo, hi = bootstrap_ci([m["ndcg"] for m in sbert_metrics], rng)
    stage2_summary["sbert_only"] = {
        "label": "SBERT-Only (Baseline, lambda=1.0)",
        "n_queries": len(test),
        "ndcg": round(float(np.mean([m["ndcg"] for m in sbert_metrics])), 4),
        "ndcg_ci": [round(lo, 4), round(hi, 4)],
        "mrr": round(float(np.mean([m["mrr"] for m in sbert_metrics])), 4),
        "p": round(float(np.mean([m["p"] for m in sbert_metrics])), 4),
        "seren": round(float(np.mean([m["seren"] for m in sbert_metrics])), 4),
        "tmr": None,
        "p_vs_sbert": 1.0,
        "p_vs_bart": None,
    }

    for mkey, mlabel in methods:
        q_subset = [q for q in test if q in extracted[mkey]]
        if not q_subset:
            continue

        # Stage 1A
        s1_rows = [eval_stage1a(extracted[mkey][q], eng.tagsets[q], vocab_set) for q in q_subset]
        total_tags = sum(r["n_tags"] for r in s1_rows)
        total_halluc = sum(r["halluc"] for r in s1_rows)
        avg_ms = (
            float(np.mean(latencies_ms[mkey]))
            if latencies_ms[mkey]
            else (float(bart_ref_ms) if mkey == "bart_finetuned" and bart_ref_ms else None)
        )
        stage1a_summary[mkey] = {
            "label": mlabel,
            "n_queries": len(q_subset),
            "avg_tags": round(total_tags / len(q_subset), 2),
            "p5": round(float(np.mean([r["p5"] for r in s1_rows])), 4),
            "p10": round(float(np.mean([r["p10"] for r in s1_rows])), 4),
            "r10": round(float(np.mean([r["r10"] for r in s1_rows])), 4),
            "f1_10": round(float(np.mean([r["f1_10"] for r in s1_rows])), 4),
            "halluc_pct": round(100.0 * total_halluc / total_tags, 2) if total_tags else 0.0,
            "avg_ms": round(avg_ms, 2) if avg_ms is not None else None,
        }

        # Stage 2 Hybrid (lam)
        per_query_ndcg[mkey] = {}
        ranked_lists[mkey] = {}
        s2_rows = []
        for q in q_subset:
            pool, s_pool = pools[q]
            tq = set(extracted[mkey][q])
            ato = np.array(
                [len(tq & eng.tagsets[int(j)]) / len(tq) if tq else 0.0 for j in pool],
                dtype=np.float32,
            )
            final = args.lam * s_pool + (1.0 - args.lam) * ato
            order = np.argsort(-final, kind="stable")
            top_m = pool[order[: args.k]]
            ranked_lists[mkey][q] = top_m
            m = eval_stage2(top_m, sh_map[q], tq, eng.tagsets, eng.popular_mask, k=args.k, thr=args.thr)
            s2_rows.append(m)
            per_query_ndcg[mkey][q] = m["ndcg"]

        lo, hi = bootstrap_ci([m["ndcg"] for m in s2_rows], rng)
        v_cur = np.array([per_query_ndcg[mkey][q] for q in q_subset])
        v_sbert = np.array([per_query_ndcg["sbert_only"][q] for q in q_subset])
        p_sbert = float(wilcoxon(v_cur, v_sbert).pvalue) if np.any(v_cur != v_sbert) else 1.0

        p_bart = None
        if mkey != "bart_finetuned" and per_query_ndcg.get("bart_finetuned"):
            v_bart = np.array([per_query_ndcg["bart_finetuned"][q] for q in q_subset])
            p_bart = float(wilcoxon(v_cur, v_bart).pvalue) if np.any(v_cur != v_bart) else 1.0

        stage2_summary[mkey] = {
            "label": mlabel,
            "n_queries": len(q_subset),
            "ndcg": round(float(np.mean([m["ndcg"] for m in s2_rows])), 4),
            "ndcg_ci": [round(lo, 4), round(hi, 4)],
            "mrr": round(float(np.mean([m["mrr"] for m in s2_rows])), 4),
            "p": round(float(np.mean([m["p"] for m in s2_rows])), 4),
            "seren": round(float(np.mean([m["seren"] for m in s2_rows])), 4),
            "tmr": round(float(np.nanmean([m["tmr"] for m in s2_rows])), 4),
            "p_vs_sbert": round(p_sbert, 6),
            "p_vs_bart": round(p_bart, 6) if p_bart is not None else None,
        }

    # 4. Multi-threshold relevance sensitivity (thr = 5..10)
    threshold_rows = []
    active_keys = ["sbert_only"] + [m[0] for m in methods if m[0] in stage2_summary]
    for thr in range(5, 11):
        row = {"thr": thr}
        for key in active_keys:
            q_subset = [q for q in ranked_lists[key] if (sh_map[q] >= thr).any()]
            if not q_subset:
                row[key] = None
                continue
            vals_ndcg = [
                eval_stage2(ranked_lists[key][q], sh_map[q], set(), eng.tagsets, eng.popular_mask, k=args.k, thr=thr)["ndcg"]
                for q in q_subset
            ]
            vals_p = [
                eval_stage2(ranked_lists[key][q], sh_map[q], set(), eng.tagsets, eng.popular_mask, k=args.k, thr=thr)["p"]
                for q in q_subset
            ]
            row[key] = {
                "n": len(q_subset),
                "ndcg": round(float(np.mean(vals_ndcg)), 4),
                "p10": round(float(np.mean(vals_p)), 4),
            }
        threshold_rows.append(row)

    # 5. Write JSON & Markdown reports
    out_json = {
        "config": {
            "n_catalog": n_cat,
            "n_vocab": len(eng.vocab),
            "n_test_full": len(test),
            "n_zeroshot": len(zs_queries),
            "k": args.k,
            "pool": args.pool,
            "thr": args.thr,
            "lam": args.lam,
        },
        "stage1a": stage1a_summary,
        "stage2": stage2_summary,
        "thresholds": threshold_rows,
    }
    (BASE_DIR / "results" / "extraction_eval.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Evaluasi Perbandingan Metode Ekstraksi Trope (Stage 1A & Relevansi Stage 2)\n",
        f"- Katalog: **{n_cat:,} buku**, **{len(eng.vocab)} trope** (`data/vocab.json`)",
        f"- Test split: **{len(test)} query** held-out (`seed=42`, pool SBERT = `{args.pool}`, `K = {args.k}`, `lambda = {args.lam}`, relevan jika berbagi `>= {args.thr}` tag asli).",
        f"- Metode tambahan *BART Zero-Shot* dievaluasi pada `{len(zs_queries)}` test query.\n",
        "## 1. Kualitas Ekstraksi Trope (Stage 1A vs Tag Asli Goodreads)\n",
        "| Metode Ekstraksi | N | Avg Tags | P@5 | P@10 | R@10 | F1@10 | Hallucination | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mkey, _ in methods:
        if mkey not in stage1a_summary:
            continue
        r = stage1a_summary[mkey]
        lat_str = f"{r['avg_ms']:.2f}" if r["avg_ms"] is not None else "-"
        md.append(
            f"| {r['label']} | {r['n_queries']} | {r['avg_tags']:.2f} | {r['p5']:.3f} | {r['p10']:.3f} | "
            f"{r['r10']:.3f} | {r['f1_10']:.3f} | {r['halluc_pct']:.2f}% | {lat_str} |"
        )

    md += [
        "",
        f"## 2. Relevansi & Kualitas Rekomendasi End-to-End (Stage 2 Hybrid, lambda={args.lam}, K={args.k})\n",
        "| Sistem / Metode Stage 1A | N | nDCG@10 [95% CI] | MRR | P@10 | Serendipity | Trope Match | p vs SBERT | p vs BART |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ["sbert_only"] + [m[0] for m in methods]:
        if key not in stage2_summary:
            continue
        r = stage2_summary[key]
        lo, hi = r["ndcg_ci"]
        tm = f"{r['tmr']:.3f}" if r["tmr"] is not None else "-"
        ps = f"{r['p_vs_sbert']:.4f}" if key != "sbert_only" else "-"
        pb = f"{r['p_vs_bart']:.4f}" if r["p_vs_bart"] is not None else "-"
        md.append(
            f"| {r['label']} | {r['n_queries']} | {r['ndcg']:.3f} [{lo:.3f}, {hi:.3f}] | {r['mrr']:.3f} | "
            f"{r['p']:.3f} | {r['seren']:.3f} | {tm} | {ps} | {pb} |"
        )

    md += [
        "",
        "## 3. Sensitivitas Ambang Relevansi (nDCG@10 / P@10 pada Threshold 5..10 Tag Asli)\n",
        "| Ambang | SBERT-Only | Fine-tuned BART | Modular Fast (k-NN+IDF) | Fast Closed-Vocab | BART Zero-Shot |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for tr in threshold_rows:
        cells = [str(tr["thr"])]
        for key in ["sbert_only", "bart_finetuned", "modular_fast", "closed_vocab", "bart_zeroshot"]:
            val = tr.get(key)
            cells.append(f"{val['ndcg']:.3f} ({val['p10']:.3f})" if val else "-")
        md.append("| " + " | ".join(cells) + " |")

    (BASE_DIR / "results" / "extraction_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
