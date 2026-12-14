# Naskah Skenario Demo & Video Presentasi: BookForYou

Dokumen ini disusun mengikuti struktur **5 babak** untuk video demo berdurasi **5–8 menit** menggunakan aplikasi Streamlit (`streamlit run app.py`). Semua angka pada Babak 2–5 diambil langsung dari hasil eksekusi aktual di katalog **22.656 buku Goodreads** dan evaluasi `results/eval.md` serta `results/latency.md`.

---

## Persiapan Sebelum Merekam

1. Jalankan aplikasi dari root proyek:
   ```bash
   streamlit run app.py
   ```
2. Pastikan Anda berada di tab **Demo & Bedah Perhitungan** dengan pengaturan awal:
   - Mode Kueri: **Pilih Buku dari Katalog**
   - Sumber Pilihan: **Skenario Preset Demo (5 Buku Held-Out)**
   - Buku Demo: **Q1 — A World Without Princes (The School for Good and Evil, #2)**
   - Mode Eksekusi: **Modular / Pre-computed Lookup (<0,1 dtk)**
   - Bobot $\lambda$: klik tombol **SBERT-Only (1.0)** terlebih dahulu untuk membuka Babak 2.

---

## Babak 1: Pengenalan Masalah & Tujuan Demo (~1 menit)

- **Masalah 1 — *Narrative Gap*:** Model pencari semantik berbasis sinopsis seperti SBERT (*all-MiniLM-L6-v2*) sering terkecoh oleh kemiripan kata atau latar permukaan di sinopsis, padahal pola alur cerita dan *trope*-nya berbeda.
- **Masalah 2 — *Latency Gap*:** Pada arsitektur asli, menjalankan BART *fine-tuned* secara *live* tiap kali sinopsis masuk memakan waktu cukup lama (berkisar ~1,6 detik di CPU pada perangkat uji kami, atau ~4,6 detik di referensi paper), sehingga kurang responsif untuk demo interaktif.
- **Masalah 3 — *Evaluation Gap*:** Paper asli hanya mengukur relevansi *offline* berdasarkan jumlah tag komunitas yang sama ($\ge 5$ tag) tanpa validasi langsung dari pembaca manusia.
- **Tujuan Demo:** Membuktikan 3 hal secara langsung:
  1. Dampak *re-ranking* ATO + *Late Fusion* terhadap kualitas rekomendasi dan *intrinsic explainability*,
  2. Penghematan waktu eksekusi melalui arsitektur *Modular / Pre-computed Lookup*,
  3. Perbandingan hasil *offline* dengan protokol *Human Proofing* (*blind A/B*).

---

## Babak 2: Skenario Input & Perbandingan Metode Langsung (~2 menit)

- **Skenario Kasus (Q1):** Tunjukkan kartu kueri **A World Without Princes (The School for Good and Evil, #2)** yang memiliki **13 tag trope** hasil ekstraksi BART (`adventure`, `fairy tale`, `fairytale`, `fantasy`, `fiction`, `high fantasy`, `magic`, `paranormal`, `retelling`, `romance`, `royalty`, `science fiction fantasy`, `young adult`).
- **Aksi 1 — Baseline SBERT-Only ($\lambda = 1,00$):**
  - Tunjukkan bahwa peringkat `#1` adalah *The School for Good and Evil (#1)* (`SBERT = 0.6762`), tetapi peringkat `#2` justru ditempati oleh **Agatha Raisin and the Fairies of Fryfam (Agatha Raisin, #10)** (`SBERT = 0.5611`).
  - Jelaskan mengapa SBERT terkecoh: buku Agatha Raisin adalah novel misteri dewasa berlatar pedesaan Inggris; ia naik ke peringkat `#2` hanya karena sinopsisnya menyebut kata *"Fairies"*, padahal dari 13 *trope* kueri hanya cocok **1/13** (`fiction`, `ATO = 0.0769`).
- **Aksi 2 — BookForYou Hybrid ($\lambda = 0,50$):**
  - Klik tombol **Hybrid (0.5)** (atau geser *slider* ke `0.50`).
  - Tunjukkan pergeseran peringkat Top-5 secara langsung: buku-buku dongeng fantasi remaja (*fairy tale retelling + magic*) langsung naik menggantikan buku yang meleset, lengkap dengan pil *trope* yang cocok (*Intrinsic Explainability*) di tiap kartu buku:
    - `#1`: *The School for Good and Evil (#1)* (`12/13` trope cocok)
    - `#2`: *The Sleeping Beauty (Five Hundred Kingdoms, #5)* — naik `+43` peringkat dari `#45` (`13/13` trope cocok)
    - `#3`: *Just Ella* — naik `+15` peringkat dari `#18` (`12/13` trope cocok)
    - `#4`: *Princess of Glass (The Princesses of Westfalin, #2)* — naik `+92` peringkat dari `#96` (`12/13` trope cocok)
    - `#5`: *Beauty Sleep* — naik `+58` peringkat dari `#63` (`11/13` trope cocok)
- *(Opsional singkat)*: Pindah sejenak ke Mode **Sinopsis Bebas**, pilih contoh **Magic Academy + Enemies-to-Lovers (YA Fantasy)** pada mode **Modular Fast**, untuk menunjukkan bahwa sistem juga menangani teks bebas di luar katalog.

---

## Babak 3: Bedah Perhitungan Real-Time di Layar (~1,5 menit)

Gulir ke bagian **Transparansi Perhitungan Real-Time** dan panel **Bedah Kasus Pergeseran Peringkat & Tiebreaker**, lalu bacakan angka langsung dari layar ($\lambda = 0,50$):

1. **Contoh Buku Naik Peringkat — *Princess of Glass (The Princesses of Westfalin, #2)*:**
   - Peringkat SBERT: `#96` $\rightarrow$ Peringkat Akhir: `#4` (**naik +92 peringkat**).
   - Skor SBERT = `0.4588`.
   - Jumlah *trope* cocok = `12 / 13` $\rightarrow$ Skor ATO = `0.9231`.
   - Penggabungan *Late Fusion*:
     $$\text{Skor Akhir} = (0{,}50 \times 0{,}4588) + (0{,}50 \times 0{,}9231) = 0{,}2294 + 0{,}4615 = 0{,}6910$$

2. **Contoh Buku Turun Peringkat — *Agatha Raisin and the Fairies of Fryfam*:**
   - Peringkat SBERT: `#2` $\rightarrow$ Peringkat Akhir: `#82` (**turun -80 peringkat**).
   - Skor SBERT = `0.5611` (tinggi karena kemiripan kata).
   - Jumlah *trope* cocok = `1 / 13` (`fiction`) $\rightarrow$ Skor ATO = `0.0769`.
   - Penggabungan *Late Fusion*:
     $$\text{Skor Akhir} = (0{,}50 \times 0{,}5611) + (0{,}50 \times 0{,}0769) = 0{,}2806 + 0{,}0385 = 0{,}3190$$

3. **Contoh Kasus *Tiebreaker* (ATO Sama, Dipecah oleh SBERT):**
   - Tunjukkan pasangan peringkat `#3` dan `#4` (atau `#1` dan `#3`), yaitu **Just Ella** (`#3`) vs **Princess of Glass** (`#4`):
     - Keduanya memiliki **ATO yang persis sama**: `12/13 = 0.9231`.
     - Karena `SBERT Just Ella (0.5026)` lebih tinggi daripada `SBERT Princess of Glass (0.4588)`, skor akhir *Just Ella* (`0.7129`) mengungguli *Princess of Glass* (`0.6910`). Di sinilah SBERT berfungsi sebagai pemecah seri (*tiebreaker*).

---

## Babak 4: Demo Perbaikan Latensi (~1 menit)

Buka tab **Optimasi Latensi** dan sorot dua bagian:

1. **Uji Langsung (atau tabel `results/latency.md`):**
   - Pilih buku **Q1 — A World Without Princes**, klik **Jalankan Uji Latensi Sekarang** (CPU atau GPU) untuk membandingkan waktu proses *Live Inference* vs *Modular Pre-computed Lookup* secara langsung.
2. **Angka Benchmark Terukur (5 Buku Kueri, Katalog 22.656 Buku):**
   - **Live Inference (BART beam=4 + SBERT, CPU):** rata-rata **1.587,07 ms** (`1,59 detik`), dengan 97% waktu terserap di Stage 1a BART (`1.539,93 ms`).
   - **Live Inference (BART beam=4 + SBERT, GPU RTX 3050):** rata-rata **392,32 ms** (`0,39 detik`).
   - **Modular Fast Free-Text (SBERT + k-NN, uncached, GPU):** rata-rata **10,88 ms** (`0,011 detik`) — hemat **99,31%** dibanding Live CPU (`145,9x` lebih cepat) dan **97,23%** dibanding Live GPU (`36,1x` lebih cepat).
   - **Modular Pre-computed Lookup (Catalog):** rata-rata **1,53 ms** (`0,0015 detik`, jauh di bawah target `< 0,1 detik`) — hemat **99,90%** dibanding Live CPU (`1.040x` lebih cepat) dan **99,61%** dibanding Live GPU (`257,1x` lebih cepat).

---

## Babak 5: Hasil Evaluasi Offline & Human Proofing (~1,5 menit)

Buka tab **Evaluasi Offline & Human Proofing**:

1. **Evaluasi Offline (`results/eval.md`, 500 kueri uji, K = 10, pool = 100):**
   - **SBERT-Only:** `NDCG@10 = 0.530`, `MRR = 0.701`, `P@10 = 0.517`, `Serendipity = 0.486`.
   - **BookForYou Hybrid ($\lambda = 0,6$ hasil sapuan validasi):** `NDCG@10 = 0.788`, `MRR = 0.862`, `P@10 = 0.780`, `Serendipity = 0.713`, `Trope Match = 0.996`.
   - Uji Wilcoxon dua sisi menunjukkan kenaikan `+0.257` pada `NDCG@10` bersifat signifikan secara statistik (`p < 0.0001`).

2. **Evaluasi Manusia (*Human Proofing* — Blind A/B):**
   - Tunjukkan protokol pengujian buta (*blind A/B*) di aplikasi / kuesioner `results/human_study/kuesioner_blind_ab.md` untuk 5 buku kueri (`Q1`–`Q5`) dengan pengacakan posisi Daftar A dan Daftar B.
   - Setelah data 10–15 responden terkumpul di `results/human_study/responses.csv` dan dianalisis dengan `python analyze_human_study.py`, bacakan ringkasannya di bagian bawah tab:
     - **[ISI SETELAH 10–15 RESPONDEN TERKUMPUL]:** Jumlah responden unik = `...` orang.
     - **[ISI SETELAH 10–15 RESPONDEN TERKUMPUL]:** Rata-rata Relevansi Cerita (Likert 1–5) SBERT-Only = `...` vs BookForYou = `...` (Wilcoxon `p = ...`).
     - **[ISI SETELAH 10–15 RESPONDEN TERKUMPUL]:** Skor *Explainability* label *trope* = `... / 5` dan preferensi responden memilih BookForYou = `...%`.

3. **Penutup:** Simpulkan apakah penilaian pembaca manusia sejalan dengan peningkatan metrik *offline*, serta tegaskan bagaimana arsitektur modular menyelesaikan masalah *Narrative Gap*, *Latency Gap*, dan *Evaluation Gap*.
