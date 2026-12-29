# Ringkasan Hasil Evaluasi Manusia (*Human Proofing* — Blind A/B)

- Jumlah responden unik: **10**
- Total pasangan penilaian (responden x kueri): **30** (3 buku kueri)

## Metrik Utama (Skala Likert 1–5 & Preferensi)

| Metrik | SBERT-Only | BookForYou | Selisih | Uji Statistik |
|---|---:|---:|---:|---|
| Relevansi Cerita (Mean ± SD) | 3.07 ± 0.79 | 4.27 ± 0.91 | +1.20 | Wilcoxon p = 0.000487 |
| Preferensi Akhir | 8 (26.7%) | 22 (73.3%) | +46.6% | Binomial p = 0.016125 |
| Kejelasan Alasan / Explainability | - | 4.33 ± 0.71 | - | Skala 1–5 |

## Rincian per Kueri

| Query | Buku Acuan | N | Relevansi SBERT | Relevansi BookForYou | Explainability | Menang BookForYou | Menang SBERT |
|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | A World Without Princes (The School for Good and Evil, #2) | 10 | 3.30 | 4.10 | 4.20 | 7 | 3 |
| Q2 | The Marriage Lie | 10 | 2.90 | 4.50 | 4.40 | 9 | 1 |
| Q3 | Fangirl | 10 | 3.00 | 4.20 | 4.40 | 6 | 4 |

## Perbandingan dengan Evaluasi Offline

- Offline (`500` test queries): **NDCG@10** naik dari `0.530` (SBERT-Only) menjadi `0.787` (Hybrid (lambda=0.6)).
- Human Proofing (`10` responden): **Relevansi Cerita** rata-rata `3.07` (SBERT-Only) vs `4.27` (BookForYou), preferensi BookForYou `73.3%`.
