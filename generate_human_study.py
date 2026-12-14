"""Generate the blind A/B Human Proofing kit for BookForYou.

    python generate_human_study.py

Creates under results/human_study/:
- study_items.json       (blind Daftar A vs Daftar B items for Q1..Q5)
- answer_key.json        (private mapping of Daftar A/B -> SBERT-Only / BookForYou)
- kuesioner_blind_ab.md  (Indonesian Google Form ready-to-copy questionnaire)
- template_responden.csv (empty CSV template with required header columns)
"""
import csv
import json
import random
from datetime import datetime
from pathlib import Path

from engine import DEMO_PRESETS, BookForYouEngine


def _shorten(text: str, limit: int = 340) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "..."


def _pack_items(items: list[dict]) -> list[dict]:
    packed = []
    for idx, it in enumerate(items, start=1):
        packed.append(
            {
                "rank": idx,
                "book_id": it["book_id"],
                "title": it["title"],
                "n_ratings": it["n_ratings"],
                "description_short": _shorten(it["description"], 300),
                "matched_tags": it["matched_tags"],
                "n_matched": it["n_matched"],
                "n_query_tags": it["n_query_tags"],
            }
        )
    return packed


def generate_study(base_dir: Path | None = None) -> tuple[dict, dict]:
    eng = BookForYouEngine(base_dir=base_dir)
    study_dir = eng.base_dir / "results" / "human_study"
    study_dir.mkdir(parents=True, exist_ok=True)

    # Balanced random blind order for 5 queries using fixed seed 2026
    assignments = ["BookForYou", "BookForYou", "BookForYou", "SBERT-Only", "SBERT-Only"]
    rng = random.Random(2026)
    rng.shuffle(assignments)

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    study_queries: list[dict] = []
    answer_key_queries: dict[str, dict] = {}

    for preset, a_method in zip(DEMO_PRESETS, assignments):
        b_method = "SBERT-Only" if a_method == "BookForYou" else "BookForYou"
        c_idx = preset["catalog_idx"]
        qid = preset["query_id"]

        res_sbert = eng.recommend_catalog(c_idx, lam=1.0, top_k=5, mode="precomputed")
        res_bfy = eng.recommend_catalog(c_idx, lam=0.5, top_k=5, mode="precomputed")

        by_method = {
            "SBERT-Only": _pack_items(res_sbert["items"]),
            "BookForYou": _pack_items(res_bfy["items"]),
        }

        study_queries.append(
            {
                "query_id": qid,
                "catalog_idx": c_idx,
                "book_id": res_bfy["query"]["book_id"],
                "title": res_bfy["query"]["title"],
                "theme": preset["theme"],
                "description_short": _shorten(res_bfy["query"]["description"], 420),
                "description_full": res_bfy["query"]["description"],
                "query_tags": res_bfy["query"]["tags"],
                "list_a": by_method[a_method],
                "list_b": by_method[b_method],
            }
        )
        answer_key_queries[qid] = {
            "A": a_method,
            "B": b_method,
            "catalog_idx": c_idx,
            "book_title": res_bfy["query"]["title"],
        }

    study_payload = {"generated_at": timestamp, "queries": study_queries}
    key_payload = {"generated_at": timestamp, "queries": answer_key_queries}

    (study_dir / "study_items.json").write_text(
        json.dumps(study_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (study_dir / "answer_key.json").write_text(
        json.dumps(key_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write empty CSV template
    csv_header = [
        "timestamp",
        "respondent_id",
        "query_id",
        "relevance_a",
        "relevance_b",
        "explainability",
        "preference",
        "notes",
    ]
    with (study_dir / "template_responden.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)

    # Write clean Indonesian Google Form blueprint
    md = [
        "# Kuesioner Evaluasi Manusia (*Human Proofing* — Blind A/B Evaluation)",
        "",
        "Kuesioner ini memvalidasi kualitas rekomendasi buku **BookForYou** secara *blind* (tanpa memberitahu responden daftar mana yang berasal dari *baseline* SBERT-Only dan mana yang berasal dari *Hybrid* BookForYou).",
        "",
        "## Petunjuk Pengisian untuk Responden (Google Form)",
        "",
        "1. Bacalah judul dan sinopsis **Buku Acuan** pada setiap kasus (`Q1`–`Q5`).",
        "2. Bandingkan dua daftar rekomendasi (**Daftar A** dan **Daftar B**) beserta label *trope* (tema/elemen cerita) yang menyertainya.",
        "3. Berikan penilaian jujur berdasarkan kecocokan alur/pola cerita dan kejelasan alasan rekomendasinya.",
        "4. Tidak ada jawaban benar atau salah. Pengisian berlangsung sekitar 5–7 menit.",
        "",
        "## Bagian 1: Profil Responden",
        "",
        "- **ID / Nama Singkat Responden** *(isian singkat, wajib — contoh: `R01`, `Andi`)*",
        "- **Kebiasaan Membaca Novel Fiksi** *(pilihan ganda)*: Jarang / Beberapa kali setahun / Rutin setiap bulan / Pembaca aktif mingguan",
        "",
        "---",
        "",
    ]

    for q in study_queries:
        md.extend(
            [
                f"## {q['query_id']}: {q['title']}",
                "",
                f"- **Tema Kasus:** {q['theme']}",
                f"- **Trope Cerita Buku Acuan:** `{', '.join(q['query_tags'])}`",
                f"- **Sinopsis Acuan:** {q['description_short']}",
                "",
                "### Daftar A",
                "",
            ]
        )
        for item in q["list_a"]:
            tropes_str = ", ".join(item["matched_tags"]) if item["matched_tags"] else "-"
            md.append(
                f"{item['rank']}. **{item['title']}**  \n"
                f"   *Trope cocok ({item['n_matched']}/{item['n_query_tags']}):* `{tropes_str}`  \n"
                f"   *Sinopsis:* {item['description_short']}"
            )
        md.extend(["", "### Daftar B", ""])
        for item in q["list_b"]:
            tropes_str = ", ".join(item["matched_tags"]) if item["matched_tags"] else "-"
            md.append(
                f"{item['rank']}. **{item['title']}**  \n"
                f"   *Trope cocok ({item['n_matched']}/{item['n_query_tags']}):* `{tropes_str}`  \n"
                f"   *Sinopsis:* {item['description_short']}"
            )
        md.extend(
            [
                "",
                f"### Pertanyaan Penilaian ({q['query_id']})",
                "",
                f"1. **Relevansi Cerita — Daftar A** *(Skala Likert 1 = Sangat Tidak Cocok s.d. 5 = Sangat Cocok)*:  \n"
                "   Seberapa cocok alur, tema, dan nuansa cerita buku-buku di **Daftar A** dengan buku acuan?",
                f"2. **Relevansi Cerita — Daftar B** *(Skala Likert 1 = Sangat Tidak Cocok s.d. 5 = Sangat Cocok)*:  \n"
                "   Seberapa cocok alur, tema, dan nuansa cerita buku-buku di **Daftar B** dengan buku acuan?",
                f"3. **Kejelasan Alasan (*Explainability*)** *(Skala Likert 1 = Tidak Membantu s.d. 5 = Sangat Membantu)*:  \n"
                "   Apakah label *trope* yang ditampilkan membantu Anda memahami alasan buku tersebut direkomendasikan?",
                f"4. **Preferensi Akhir ({q['query_id']})** *(Pilihan ganda, wajib)*:  \n"
                "   Secara keseluruhan, daftar mana yang lebih Anda pilih? `[ ] Daftar A` / `[ ] Daftar B`",
                "",
                "---",
                "",
            ]
        )

    md.extend(
        [
            "## Panduan Rekapitulasi Jawaban",
            "",
            "1. Responden dapat mengisi langsung melalui tab **Evaluasi Offline & Human Proofing** di aplikasi Streamlit (jawaban otomatis tersimpan ke `results/human_study/responses.csv`), atau melalui Google Form.",
            "2. Jika memakai Google Form, ekspor hasilnya menjadi CSV mengikuti kolom `results/human_study/template_responden.csv` (`timestamp,respondent_id,query_id,relevance_a,relevance_b,explainability,preference,notes`), lalu jalankan:",
            "",
            "```bash",
            "python analyze_human_study.py --csv results/human_study/responses.csv",
            "```",
            "",
        ]
    )

    (study_dir / "kuesioner_blind_ab.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Generated blind human study kit in {study_dir}")
    for qid, info in answer_key_queries.items():
        print(f"  {qid} ({info['book_title']}): A={info['A']}, B={info['B']}")
    return study_payload, key_payload


if __name__ == "__main__":
    generate_study()
