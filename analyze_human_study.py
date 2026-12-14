"""Analyze blind A/B Human Proofing responses and compare with offline metrics.

    python analyze_human_study.py [--csv results/human_study/responses.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

REQUIRED_COLUMNS = [
    "respondent_id",
    "query_id",
    "relevance_a",
    "relevance_b",
    "explainability",
    "preference",
]


def _normalize_pref(val) -> str:
    s = str(val or "").strip().upper()
    if s in ("A", "DAFTAR A", "LIST A"):
        return "A"
    if s in ("B", "DAFTAR B", "LIST B"):
        return "B"
    return ""


def summarize_human_responses(
    df: pd.DataFrame,
    answer_key: dict,
    eval_data: dict | None = None,
) -> dict:
    """Unblind A/B human responses and compute descriptive + significance stats."""
    if df is None or df.empty:
        return {"status": "empty", "n_rows": 0, "n_respondents": 0}

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in responses CSV: {missing}")

    key_map = answer_key.get("queries", answer_key)
    records: list[dict] = []

    for _, row in df.iterrows():
        qid = str(row["query_id"]).strip().upper()
        if qid not in key_map:
            continue
        pref = _normalize_pref(row["preference"])
        if pref not in ("A", "B"):
            continue
        try:
            rel_a = float(row["relevance_a"])
            rel_b = float(row["relevance_b"])
            expl = float(row["explainability"])
        except (TypeError, ValueError):
            continue

        kinfo = key_map[qid]
        if kinfo["A"] == "BookForYou":
            rel_bfy, rel_sbert = rel_a, rel_b
            pref_sys = "BookForYou" if pref == "A" else "SBERT-Only"
        else:
            rel_bfy, rel_sbert = rel_b, rel_a
            pref_sys = "BookForYou" if pref == "B" else "SBERT-Only"

        records.append(
            {
                "respondent_id": str(row["respondent_id"]).strip(),
                "query_id": qid,
                "book_title": kinfo.get("book_title", qid),
                "relevance_sbert": rel_sbert,
                "relevance_bookforyou": rel_bfy,
                "explainability": expl,
                "preferred_system": pref_sys,
            }
        )

    if not records:
        return {"status": "empty", "n_rows": 0, "n_respondents": 0}

    udf = pd.DataFrame(records)
    n_rows = int(len(udf))
    n_resp = int(udf["respondent_id"].nunique())
    n_queries = int(udf["query_id"].nunique())

    s_vals = udf["relevance_sbert"].to_numpy(dtype=float)
    b_vals = udf["relevance_bookforyou"].to_numpy(dtype=float)
    e_vals = udf["explainability"].to_numpy(dtype=float)

    def _sd(arr: np.ndarray) -> float:
        return float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    bfy_wins = int((udf["preferred_system"] == "BookForYou").sum())
    sbert_wins = int((udf["preferred_system"] == "SBERT-Only").sum())
    total_votes = bfy_wins + sbert_wins

    wilcoxon_p = None
    if len(b_vals) >= 5 and np.any(b_vals != s_vals):
        try:
            wilcoxon_p = float(wilcoxon(b_vals, s_vals).pvalue)
        except ValueError:
            wilcoxon_p = None

    binom_p = float(binomtest(bfy_wins, total_votes, p=0.5).pvalue) if total_votes > 0 else None

    per_query = []
    for qid, grp in udf.groupby("query_id", sort=True):
        per_query.append(
            {
                "query_id": qid,
                "book_title": str(grp["book_title"].iloc[0]),
                "n_responses": int(len(grp)),
                "sbert_mean": round(float(grp["relevance_sbert"].mean()), 3),
                "bookforyou_mean": round(float(grp["relevance_bookforyou"].mean()), 3),
                "explainability_mean": round(float(grp["explainability"].mean()), 3),
                "bookforyou_wins": int((grp["preferred_system"] == "BookForYou").sum()),
                "sbert_wins": int((grp["preferred_system"] == "SBERT-Only").sum()),
            }
        )

    offline_comp = {}
    if eval_data and "ndcg" in eval_data:
        ndcg_map = eval_data["ndcg"]
        hyb_key = next((k for k in ndcg_map if k.startswith("Hybrid")), None)
        offline_comp = {
            "sbert_ndcg10": round(float(ndcg_map.get("SBERT-Only", 0.0)), 4),
            "hybrid_ndcg10": round(float(ndcg_map.get(hyb_key, 0.0)), 4) if hyb_key else None,
            "hybrid_label": hyb_key,
            "n_test_queries": eval_data.get("n_test"),
        }

    return {
        "status": "ok",
        "n_rows": n_rows,
        "n_respondents": n_resp,
        "n_queries": n_queries,
        "sbert_relevance_mean": round(float(s_vals.mean()), 3),
        "sbert_relevance_sd": round(_sd(s_vals), 3),
        "bookforyou_relevance_mean": round(float(b_vals.mean()), 3),
        "bookforyou_relevance_sd": round(_sd(b_vals), 3),
        "relevance_diff_mean": round(float((b_vals - s_vals).mean()), 3),
        "explainability_mean": round(float(e_vals.mean()), 3),
        "explainability_sd": round(_sd(e_vals), 3),
        "bookforyou_wins": bfy_wins,
        "sbert_wins": sbert_wins,
        "bookforyou_win_rate_pct": round(100.0 * bfy_wins / total_votes, 1) if total_votes else 0.0,
        "sbert_win_rate_pct": round(100.0 * sbert_wins / total_votes, 1) if total_votes else 0.0,
        "wilcoxon_p": round(wilcoxon_p, 6) if wilcoxon_p is not None else None,
        "binom_p": round(binom_p, 6) if binom_p is not None else None,
        "per_query": per_query,
        "offline_comparison": offline_comp,
    }


def write_summary_reports(summary: dict, out_dir: Path) -> None:
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Ringkasan Hasil Evaluasi Manusia (*Human Proofing* — Blind A/B)",
        "",
        f"- Jumlah responden unik: **{summary['n_respondents']}**",
        f"- Total pasangan penilaian (responden x kueri): **{summary['n_rows']}** ({summary['n_queries']} buku kueri)",
        "",
        "## Metrik Utama (Skala Likert 1–5 & Preferensi)",
        "",
        "| Metrik | SBERT-Only | BookForYou | Selisih | Uji Statistik |",
        "|---|---:|---:|---:|---|",
        f"| Relevansi Cerita (Mean ± SD) | {summary['sbert_relevance_mean']:.2f} ± {summary['sbert_relevance_sd']:.2f} | "
        f"{summary['bookforyou_relevance_mean']:.2f} ± {summary['bookforyou_relevance_sd']:.2f} | "
        f"{summary['relevance_diff_mean']:+.2f} | "
        f"{('Wilcoxon p = ' + str(summary['wilcoxon_p'])) if summary['wilcoxon_p'] is not None else 'n < 5 atau seri'} |",
        f"| Preferensi Akhir | {summary['sbert_wins']} ({summary['sbert_win_rate_pct']:.1f}%) | "
        f"{summary['bookforyou_wins']} ({summary['bookforyou_win_rate_pct']:.1f}%) | "
        f"{summary['bookforyou_win_rate_pct'] - summary['sbert_win_rate_pct']:+.1f}% | "
        f"{('Binomial p = ' + str(summary['binom_p'])) if summary['binom_p'] is not None else '-'} |",
        f"| Kejelasan Alasan / Explainability | - | {summary['explainability_mean']:.2f} ± {summary['explainability_sd']:.2f} | - | Skala 1–5 |",
        "",
        "## Rincian per Kueri",
        "",
        "| Query | Buku Acuan | N | Relevansi SBERT | Relevansi BookForYou | Explainability | Menang BookForYou | Menang SBERT |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for q in summary["per_query"]:
        lines.append(
            f"| {q['query_id']} | {q['book_title']} | {q['n_responses']} | "
            f"{q['sbert_mean']:.2f} | {q['bookforyou_mean']:.2f} | {q['explainability_mean']:.2f} | "
            f"{q['bookforyou_wins']} | {q['sbert_wins']} |"
        )
    off = summary.get("offline_comparison") or {}
    if off.get("hybrid_ndcg10") is not None:
        lines.extend(
            [
                "",
                "## Perbandingan dengan Evaluasi Offline",
                "",
                f"- Offline (`{off.get('n_test_queries')}` test queries): **NDCG@10** naik dari `{off['sbert_ndcg10']:.3f}` (SBERT-Only) menjadi `{off['hybrid_ndcg10']:.3f}` ({off['hybrid_label']}).",
                f"- Human Proofing (`{summary['n_respondents']}` responden): **Relevansi Cerita** rata-rata `{summary['sbert_relevance_mean']:.2f}` (SBERT-Only) vs `{summary['bookforyou_relevance_mean']:.2f}` (BookForYou), preferensi BookForYou `{summary['bookforyou_win_rate_pct']:.1f}%`.",
            ]
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    default_csv = base_dir / "results" / "human_study" / "responses.csv"
    ap = argparse.ArgumentParser(description="Analyze blind A/B human proofing responses.")
    ap.add_argument("--csv", default=str(default_csv), help="Path to responses CSV file.")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"Belum ada data responden di {csv_path}. Kumpulkan respons terlebih dahulu lewat Streamlit atau Google Form.")
        return

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except pd.errors.EmptyDataError:
        print(f"Belum ada data responden di {csv_path} (file kosong).")
        return

    if df.empty:
        print(f"Belum ada data responden di {csv_path} (0 baris jawaban).")
        return

    key_path = base_dir / "results" / "human_study" / "answer_key.json"
    eval_path = base_dir / "results" / "eval.json"
    answer_key = json.loads(key_path.read_text(encoding="utf-8"))
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

    summary = summarize_human_responses(df, answer_key, eval_data)
    if summary.get("status") != "ok":
        print(f"Belum ada baris jawaban valid di {csv_path}.")
        return

    out_dir = base_dir / "results" / "human_study"
    write_summary_reports(summary, out_dir)
    print(f"Analisis selesai: {summary['n_respondents']} responden, {summary['n_rows']} penilaian.")
    print(
        f"Relevansi SBERT-Only={summary['sbert_relevance_mean']:.2f}, "
        f"BookForYou={summary['bookforyou_relevance_mean']:.2f}, "
        f"WinRate BookForYou={summary['bookforyou_win_rate_pct']:.1f}%"
    )
    print(f"Laporan disimpan di {out_dir / 'summary.md'} dan {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
