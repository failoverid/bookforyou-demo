# Benchmark Latensi BookForYou

- Waktu pengukuran: `2026-12-12T10:35:49+07:00`
- Ukuran katalog: **22,656 buku**, 150 tag trope
- CPU: `Intel(R) Core(TM) 5 210H`
- GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
- Metodologi: 5 buku query dari `DEMO_PRESETS`, didahului 1 kali *warmup* per konfigurasi neural (`torch.cuda.synchronize()` aktif untuk GPU). Mode *Pre-computed Lookup* dirata-rata dari 5 pengulangan per buku.

## Ringkasan Perbandingan Latensi

| Mode Eksekusi | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Rata-rata Total (ms) | Rata-rata (detik) | Speedup vs CPU Live | Penghematan vs CPU | Speedup vs GPU Live | Penghematan vs GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Live Inference (BART beam=4 + SBERT, CPU) | 1539.93 | 46.55 | 0.58 | 1587.07 | 1.5871 s | 1.0x | 0.00% | 0.2x | -304.54% |
| Live Inference (BART beam=4 + SBERT, GPU) | 383.81 | 8.11 | 0.40 | 392.32 | 0.3923 s | 4.0x | 75.28% | 1.0x | 0.00% |
| Modular Fast Free-Text (SBERT + k-NN, uncached, CUDA) | 1.22 | 9.23 | 0.44 | 10.88 | 0.0109 s | 145.9x | 99.31% | 36.1x | 97.23% |
| Modular Pre-computed Lookup (Catalog) | 0.00 | 1.09 | 0.44 | 1.53 | 0.0015 s | 1040.0x | 99.90% | 257.1x | 99.61% |

## Rincian per Buku Kueri

### Live Inference (BART beam=4 + SBERT, CPU)

| Query | Judul | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|
| Q1 | A World Without Princes (The School for Good and Evil, #2) | 1518.70 | 27.55 | 0.48 | 1546.73 |
| Q2 | The Marriage Lie | 1104.47 | 46.72 | 0.57 | 1151.76 |
| Q3 | Fangirl | 1935.32 | 58.10 | 0.69 | 1994.11 |
| Q4 | Glass Sword (Red Queen, #2) | 1566.44 | 53.23 | 0.62 | 1620.29 |
| Q5 | The Witch Hunter (The Witch Hunter, #1) | 1574.73 | 47.14 | 0.57 | 1622.44 |

### Live Inference (BART beam=4 + SBERT, GPU)

| Query | Judul | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|
| Q1 | A World Without Princes (The School for Good and Evil, #2) | 428.41 | 11.04 | 0.57 | 440.02 |
| Q2 | The Marriage Lie | 290.20 | 6.73 | 0.31 | 297.24 |
| Q3 | Fangirl | 438.75 | 7.27 | 0.36 | 446.38 |
| Q4 | Glass Sword (Red Queen, #2) | 320.02 | 7.47 | 0.36 | 327.85 |
| Q5 | The Witch Hunter (The Witch Hunter, #1) | 441.65 | 8.02 | 0.41 | 450.08 |

### Modular Fast Free-Text (SBERT + k-NN, uncached, CUDA)

| Query | Judul | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|
| Q1 | A World Without Princes (The School for Good and Evil, #2) | 1.06 | 12.30 | 0.53 | 13.88 |
| Q2 | The Marriage Lie | 1.63 | 9.38 | 0.37 | 11.38 |
| Q3 | Fangirl | 1.15 | 9.53 | 0.38 | 11.07 |
| Q4 | Glass Sword (Red Queen, #2) | 1.12 | 7.61 | 0.52 | 9.25 |
| Q5 | The Witch Hunter (The Witch Hunter, #1) | 1.13 | 7.31 | 0.38 | 8.82 |

### Modular Pre-computed Lookup (Catalog)

| Query | Judul | Stage 1a (ms) | Stage 1b (ms) | Stage 2 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|
| Q1 | A World Without Princes (The School for Good and Evil, #2) | 0.00 | 1.08 | 0.45 | 1.53 |
| Q2 | The Marriage Lie | 0.00 | 1.05 | 0.36 | 1.41 |
| Q3 | Fangirl | 0.00 | 1.01 | 0.40 | 1.41 |
| Q4 | Glass Sword (Red Queen, #2) | 0.00 | 1.06 | 0.43 | 1.49 |
| Q5 | The Witch Hunter (The Witch Hunter, #1) | 0.00 | 1.24 | 0.54 | 1.78 |
