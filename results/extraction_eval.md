# Evaluasi Perbandingan Metode Ekstraksi Trope (Stage 1A & Relevansi Stage 2)

- Katalog: **22,656 buku**, **150 trope** (`data/vocab.json`)
- Test split: **500 query** held-out (`seed=42`, pool SBERT = `100`, `K = 10`, `lambda = 0.6`, relevan jika berbagi `>= 5` tag asli).
- Metode tambahan *BART Zero-Shot* dievaluasi pada `50` test query.

## 1. Kualitas Ekstraksi Trope (Stage 1A vs Tag Asli Goodreads)

| Metode Ekstraksi | N | Avg Tags | P@5 | P@10 | R@10 | F1@10 | Hallucination | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuned BART (Paper) | 500 | 6.75 | 0.688 | 0.478 | 0.446 | 0.436 | 0.09% | - |
| Modular Fast (SBERT + k-NN + IDF) | 500 | 9.85 | 0.702 | 0.593 | 0.552 | 0.541 | 0.00% | 0.81 |
| Fast Closed-Vocab (Regex + SBERT Tag) | 500 | 8.00 | 0.286 | 0.198 | 0.176 | 0.176 | 0.00% | 1.85 |
| BART Zero-Shot (bart-large-mnli) | 50 | 8.00 | 0.408 | 0.284 | 0.237 | 0.244 | 0.00% | 9054.79 |

## 2. Relevansi & Kualitas Rekomendasi End-to-End (Stage 2 Hybrid, lambda=0.6, K=10)

| Sistem / Metode Stage 1A | N | nDCG@10 [95% CI] | MRR | P@10 | Serendipity | Trope Match | p vs SBERT | p vs BART |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| SBERT-Only (Baseline, lambda=1.0) | 500 | 0.530 [0.503, 0.556] | 0.701 | 0.517 | 0.486 | - | - | - |
| Fine-tuned BART (Paper) | 500 | 0.787 [0.758, 0.814] | 0.863 | 0.780 | 0.713 | 0.996 | 0.0000 | - |
| Modular Fast (SBERT + k-NN + IDF) | 500 | 0.774 [0.744, 0.806] | 0.854 | 0.764 | 0.694 | 0.998 | 0.0000 | 0.8606 |
| Fast Closed-Vocab (Regex + SBERT Tag) | 500 | 0.702 [0.672, 0.733] | 0.796 | 0.697 | 0.626 | 0.815 | 0.0000 | 0.0000 |
| BART Zero-Shot (bart-large-mnli) | 50 | 0.781 [0.689, 0.864] | 0.879 | 0.768 | 0.700 | 0.870 | 0.0000 | 0.3050 |

## 3. Sensitivitas Ambang Relevansi (nDCG@10 / P@10 pada Threshold 5..10 Tag Asli)

| Ambang | SBERT-Only | Fine-tuned BART | Modular Fast (k-NN+IDF) | Fast Closed-Vocab | BART Zero-Shot |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.530 (0.517) | 0.787 (0.780) | 0.774 (0.764) | 0.702 (0.697) | 0.781 (0.768) |
| 6 | 0.457 (0.443) | 0.728 (0.720) | 0.739 (0.727) | 0.658 (0.650) | 0.719 (0.709) |
| 7 | 0.388 (0.372) | 0.673 (0.664) | 0.686 (0.673) | 0.607 (0.600) | 0.633 (0.615) |
| 8 | 0.331 (0.314) | 0.608 (0.595) | 0.616 (0.604) | 0.545 (0.529) | 0.543 (0.522) |
| 9 | 0.293 (0.271) | 0.552 (0.529) | 0.571 (0.552) | 0.499 (0.477) | 0.455 (0.431) |
| 10 | 0.245 (0.223) | 0.495 (0.476) | 0.513 (0.494) | 0.444 (0.421) | 0.438 (0.409) |
