# 🔮 TASK-3 DATAVIDIA 11.0 — Predicting the Impossible

Dokumentasi resmi dan catatan teknis internal **Task-3 Datavidia 11.0** (snapshot awal diambil **30 November 2026 ~13:39 WIB**).

---

## 🔗 Informasi Resmi Kompetisi (dari Kaggle)
- **Tautan Kaggle:** [https://www.kaggle.com/competitions/task-3-datavidia-11-0](https://www.kaggle.com/competitions/task-3-datavidia-11-0)
- **Penyelenggara:** Datavidia (HMIF ITB / Arkavidia)
- **Tipe:** Community Prediction Competition (Private)
- **Hadiah / Poin:** Kudos (*Does not award Points or Medals*)
- **Timeline (Snapshot 30 Nov 2026 13:39 WIB):** Dibuka ~7 jam sebelumnya (`30 Nov 2026 ~06:39 WIB`), tertulis **"2 days to go"** (*pantau jam tutup persis di halaman Kaggle Overview → Timeline dalam WIB!*).
- **Partisipasi Awal:** 264 Entrants · 31 Participants · 13 Teams · 13 Submissions.
- **Batas Submisi Harian:** Maksimal **3 submission / hari / tim** (*melebihi batas dengan alasan apa pun = diskualifikasi*).
- **Pembagian Leaderboard:**
  - **Public LB (~30% mesin di data uji):** Dipilih acak per mesin (`~300` mesin / **`1.410` query**, terverifikasi dari granularitas skor LB kelipatan `1/1410 ≈ 0.0007092`).
  - **Private LB (~70% mesin tersisa):** Menjadi penentu utama skor akhir (`~700` mesin / **`3.290` query**).
  - **Penting:** *"Pembagian dilakukan per mesin, sehingga semua query dari satu mesin berada di bagian yang sama."*
  - Dari seluruh submission yang dikirim, **1 submission terbaik** digunakan dalam evaluasi Private; jika seri, submission yang **masuk lebih dulu** menang.

---

## 📖 Deskripsi Masalah & Narasi Kasus (Verbatim dari Kaggle Overview & Description)

> *Di gudang sebuah museum telekomunikasi, ada ratusan mesin sandi tua yang tidak pernah punya buku petunjuk. Setiap mesin menerima satu kalimat, membacanya huruf demi huruf dari kiri ke kanan, lalu mencetak kalimat lain yang tampak acak. Tidak ada dua mesin yang bekerja dengan cara yang sama.*
>
> *Sekar, kurator koleksi itu, sudah berbulan-bulan mencoba memahaminya. Ia memasukkan kalimat-kalimat uji dan mencatat hasilnya dengan teliti. Dari catatannya, ia sadar bahwa mesin-mesin itu punya ingatan: kata yang sama bisa keluar dengan bentuk berbeda, tergantung kata apa saja yang sudah dibaca mesin sebelumnya di kalimat itu. Tabel penggantian huruf sederhana tidak pernah cukup untuk menjelaskannya.*
>
> *Masalahnya, sebagian besar mesin sudah rapuh. Untuk setiap mesin, Sekar hanya sempat mencetak beberapa kalimat sebelum mesinnya harus dimatikan. Setelah itu, ia hanya punya catatan pendek dan satu pertanyaan: kalau kalimat lain dimasukkan, apa yang akan keluar? Untungnya, catatan dari puluhan ribu mesin lain yang sempat ia dokumentasikan masih tersimpan rapi di arsip museum.*
>
> *Tugas ini tidak sederhana. Semua kata di catatan Sekar adalah kata buatan, sehingga kamus dan pengetahuan bahasa tidak membantu. Setiap mesin punya aturannya sendiri, dan hanya bisa dikenali dari beberapa contoh yang tersedia. Sekar membutuhkan sistem yang benar-benar bisa mempelajari cara kerja sebuah mesin dari sedikit contoh, lalu menerapkannya pada kalimat yang belum pernah dimasukkan. Keputusan akhir tetap di tangan kurator; sistem hanya membantu mereka membaca mesin yang tak lagi bisa dinyalakan.*

### Sifat Kunci Semua Mesin Sandi (`Description`)
- **Identitas Mesin:** Setiap `task_id` mewakili tepat satu mesin unik. Tidak ada dua mesin yang bekerja dengan cara persis sama.
- **Arah Baca:** Kalimat dibaca **huruf demi huruf dari kiri ke kanan, termasuk spasi**.
- **Ingatan (*Stateful Context-Dependence*):** Hasil sandi sebuah kata dapat bergantung pada kata-kata sebelumnya dalam kalimat yang sama. Tabel substitusi huruf statis tidak cukup.
- **Spasi Tidak Berubah:** Spasi tidak pernah berubah; kalimat masukan dengan $n$ kata selalu menjadi kalimat keluaran dengan $n$ kata.
- **Kosakata Buatan:** Seluruh kata masukan adalah kata buatan (pengetahuan kamus/bahasa alami tidak berlaku).
- **Target Prediksi:** Untuk setiap baris `query` di `test.csv`, model harus memprediksikan sandi **hanya dari kata terakhir** kalimat tersebut.
- **Contoh Verbatim dari Deskripsi:**
  - `masukan : nipu kelit kelit nipu gikat`
  - `keluaran: nihu clis jeliz nivu miqaz`
  - *Catatan Awal untuk Diinvestigasi di Data Mentah:* Pada contoh di atas, `kelit` (5 huruf) menjadi `clis` (4 huruf) pada posisi ke-2 dan `jeliz` (5 huruf) pada posisi ke-3; `nipu` menjadi `nihu` di posisi ke-1 dan `nivu` di posisi ke-4; huruf keluaran memunculkan huruf di luar alfabet input (mis. `c`, `j`, `z`, `v`, `q`).

### Dua Jenis Mesin di `test.csv`
| Jenis Mesin | Pola `task_id` | Akhiran `row_id` Query | Jumlah Mesin di `test.csv` | Contoh Berlabel yang Tersedia | Total Baris Query |
|---|---|---|---:|---|---:|
| **Mesin baru** | Diawali `T`, mis. `T10427` | `_q` (mis. `T10427_q0`) | **850 mesin** | **6 kalimat `support`** (`_s`) di `test.csv` (5 query per mesin) | `850 × 5 = 4.250` |
| **Mesin dari data latih** | Diawali `TR`, mis. `TR00017` | `_x` (mis. `TR00017_x0`) | **150 mesin** | **13 kalimat berlabel** dengan `task_id` sama di `train.csv` (3 query per mesin) | `150 × 3 = 450` |
| **Total `test.csv`** | `1.000` mesin | — | **1.000 mesin** | `5.100` support di `test.csv` + `150 × 13` contoh di `train.csv` | **4.700 query** |

---

## 🎯 Metrik Evaluasi & Format Pengumpulan

### 1. Metrik Evaluasi: `Accuracy@2`
Setiap baris `row_id` query diperbolehkan mengisi dua tebakan: `pred_1` ($a_i$) dan `pred_2` ($b_i$). Query ke-$i$ dihitung benar apabila **salah satu** tebakan sama persis dengan jawaban panitia ($y_i$):

$$\text{Accuracy@2} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\bigl[y_i = a_i \;\lor\; y_i = b_i\bigr]$$

- **Case-sensitive:** Huruf besar dan kecil dibedakan (*case-sensitive*), sedangkan spasi di awal dan akhir diabaikan (*stripped*).
- **Prediksi kosong dihitung salah.** Kedua tebakan boleh diisi sama, namun memberikan 2 kandidat berbeda dengan probabilitas tertinggi (*top-2 beam/ranked predictions*) berpotensi menaikkan `Accuracy@2` secara langsung dibanding mengisi `pred_1 == pred_2`.

### 2. Format File Submission (`sample_submission.csv`)
- Ukuran data total: `43,86 MB`, 3 berkas CSV, lisensi `Apache 2.0`.
- **`train.csv`:** `30.600` mesin (`TR.....`) × `13` kalimat berlabel = **`397.800` baris** (`task_id`, `row_id`, `input`, `output`).
- **`test.csv`:** `1.000` mesin = `5.100` baris `support` + `4.700` baris `query` = **`9.800` baris** (`task_id`, `row_id`, `role`, `input`, `output`).
- **`sample_submission.csv` (`109,41 kB`):** **`4.700` baris query** (`row_id,pred_1,pred_2`).
  ```csv
  row_id,pred_1,pred_2
  T10427_q0,moyuyekam,moyuyekam
  T10427_q1,nuder,nuder
  TR00017_x0,reruda,reruda
  ```
- **Alfabet Data:**
  - **Masukan (`19` huruf + spasi):** `a e i o u p t k b d g m n s l r w y h` (`5` vokal + `14` konsonan; tanpa `c f j q v x z`).
  - **Keluaran (`26` huruf + spasi):** Dapat berisi huruf apa pun dari `a` sampai `z`.

---

## ⚖️ Aturan Ketat Kompetisi (WAJIB DIPATUHI — Risiko Diskualifikasi / Nilai 0!)

### 1. Larangan Keras Data & Metode
- **DILARANG DATA EKSTERNAL & DATA SINTETIS:** *"Data eksternal dan data sintetis tidak boleh digunakan. Model hanya boleh dilatih menggunakan data yang disediakan pada kompetisi ini."*
  - **Implikasi Teknis Kritis:** Jangan membuat generator sandi sintetis buatan atau data augmentasi sintetis! Gunakan **100% data asli dari `train.csv`** (mis. membuat variasi episode *few-shot* dari 13 kalimat asli setiap mesin `TR`, serta *word-level causal transitions* dari kalimat-kalimat asli `train.csv`).
- **DILARANG LLM, AutoML, & AI Generatif untuk Prediksi:** Tidak boleh memakai LLM/AI generatif untuk menghasilkan atau memeriksa prediksi (asisten AI hanya boleh membantu penulisan kode).
- **Model Pretrained Non-LLM:** Hanya boleh jika bobot tersedia untuk publik dan dijalankan sendiri oleh tim (wajib cantumkan sumber, versi, dan modifikasi). Idealnya bangun arsitektur sendiri yang dilatih penuh dari `train.csv` sehingga 100% bebas zona abu-abu.
- **Dilarang Manual / Hardcoding / Probing:** Tidak boleh mengisi jawaban manual, menebak aturan mesin uji secara manual, *hardcoding*, atau melakukan *LB probing*.
- **Pustaka Open Source Komersial-Friendly:** Hanya library berlisensi OSI yang tidak membatasi penggunaan komersial (`PyTorch`, `NumPy`, `pandas`, `scikit-learn`, `LightGBM`, `XGBoost`, `CatBoost`, `SciPy`, `Numba`, `joblib`, dll.).

### 2. Syarat Deliverable Notebook & Model (Strict)
- Wajib menyerahkan **notebook** yang menjelaskan pemrosesan data, pengembangan model, pelatihan, dan cara menghasilkan prediksi.
- Wajib mendukung **inferensi tanpa melatih ulang model dari awal** (*zero-retraining inference*) menggunakan bobot/checkpoint tersimpan (`.pt`, `.pth`, `.h5`, `.keras`, `.pkl`, `.joblib`, dll.).
- **TIDAK BOLEH BERGANTUNG PADA `task_id` TERTENTU DI DATA UJI:** Pipeline harus generik—menerima sekumpulan contoh `(input, output)` milik sebuah mesin + `input` query dan memprediksikan kata terakhir, tanpa percabangan atau *tuning* per `task_id` uji tertentu! *(Untuk mesin `TR` di `test.csv`, himpunan contoh diambil secara seragam dari catatan `train.csv` mesin tersebut melalui pencarian kamus contoh `train.csv`, bukan hardcode ID tertentu).*
- Notebook wajib menyimpan kode yang menghasilkan output yang ditampilkan; dependensi dan langkah memuat model harus dijelaskan.

### 3. Ketentuan Tim
- 1 tim = 3 peserta dari perguruan tinggi yang sama (**Tim `p<0.5%` — Universitas Pamulang**: Pitri Wulandari, Farhat, Habib Abdul Ghani).
- Pastikan seluruh 3 anggota sudah klik **Join Competition** (`I Understand and Accept`) dan tergabung resmi dalam satu tim bernama persis `p<0.5%` di Kaggle sebelum mengirim submission.

---

## 🏆 Snapshot Leaderboard Awal (30 November 2026, 13:39 WIB — Baru ~7 Jam Berjalan)

| Peringkat | Tim | Skor Public LB (`Accuracy@2`) | Catatan Kuantum (`N_pub ≈ 1.410`) |
|---:|---|---:|---|
| 1 | `sistemhitam bentar lagi semhas` | **`0.86453`** | Target utama tim kita (≈ 1.219 / 1.410 benar) |
| 2 | `Datadataan comeback?` | `0.80212` | ≈ 1.131 / 1.410 benar |
| 3 | `bikin ai pake ai` | `0.76099` | ≈ 1.073 / 1.410 benar |
| 4 | `Trilogy` | `0.71843` | ≈ 1.013 / 1.410 benar |
| 5 | `Paving Geter` | `0.71631` | ≈ 1.010 / 1.410 benar |
| 6 | `Mangu` | `0.56241` | ≈ 793 / 1.410 benar |
| 7 | `Xcelerate` | `0.55177` | ≈ 778 / 1.410 benar |
| 8 | `ya boleh wong ditawarin -dips` | `0.37659` | ≈ 531 / 1.410 benar |
| 9 | `AVALON Urex ga srius krn FP` | `0.37446` | ≈ 528 / 1.410 benar |
| 10 | `Para Pencari Insight yang Asli` | `0.35460` | ≈ 500 / 1.410 benar |
| 11 | `ga terima kalah schematics` | `0.30141` | ≈ 425 / 1.410 benar |
| 12 | `Koding Mudan't` | `0.24539` | ≈ 346 / 1.410 benar |
| 13 | `coba coba` | `0.09574` | ≈ 135 / 1.410 benar |
| 14 | `Jsznnn` | `0.05319` | ≈ 75 / 1.410 benar |

> **Observasi Awal dari Snapshot LB & Contoh Soal:**
> 1. Seluruh skor LB di atas merupakan kelipatan persis dari `1/1410` (`30% × 4.700 = 1.410` query), mengonfirmasi Public LB = ~300 mesin dan Private LB = ~700 mesin (`3.290` query).
> 2. Peringkat #1 sudah menembus `0.86453`, membuktikan aturan mesin sandi tersebut **dapat dipelajari hingga >86%** dari 6 contoh *support* / 13 contoh *train*, jauh melampaui pendekatan naif (`0.05–0.37`).
> 3. **Langkah Wajib Pertama Setelah Dataset Selesai Diunduh:** Bedah langsung `train.csv` & `test.csv` mentah (distribusi panjang kalimat/kata, kesamaan kosa kata antar mesin, jumlah contoh transisi kata akibat spasi tidak berubah, hubungan `input` ↔ `output` pada contoh yang sama dalam `train.csv`, sifat memori *state*, dan distribusi kata ulang dalam kalimat yang sama) sebelum merancang arsitektur model.

---

## 📋 Pembaruan Aturan & FAQ Resmi Panitia (Hari 1–2)

Berikut rangkuman ketentuan kepatuhan terbaru yang **wajib dipatuhi 100%** untuk submission yang sah (Private LB):

- **Wajib Pure Encoder (FAQ #5 & #11 + pengumuman WhatsApp panitia):** Dilarang segala jenis Decoder — Decoder-Only (GPT), Encoder-Decoder, Seq2Seq, GRU, LSTM — **bahkan bila dilatih dari nol pada `train.csv`**. Prediksi harus keluar langsung dari *single forward pass* model non-autoregresif (Pure Encoder).
- **Dilarang Post-Processing Transform / Rule Solver (FAQ #4 & #17):** Tidak boleh menulis fungsi transformasi/unwrapper palindrom atau solver operasi manual apa pun pada keluaran; setiap karakter output wajib lahir dari probabilitas forward pass model.
- **Larangan Keras Tambahan (FAQ #1, #2, #9, #12, #16, #19):** Tidak boleh data sintetik/eksternal, permutasi alfabet, distilasi label aturan, kNN retrieval mesin latih, update bobot pada `test.csv` (test-time training), maupun hardcode `task_id` uji.
- **Yang Sah Digunakan:**
  - **FAQ #18 — Feature engineering otomatis hasil EDA:** hitungan huruf per kelas fonologis `mod p` dan pergeseran/kecocokan huruf output vs huruf input yang sejajar pada contoh `support`.
  - **FAQ #13 & #7 — Real prefix truncation `words[:k]`** (potong kalimat asli kiri-ke-kanan) dan **acak urutan kalimat support** dari mesin yang sama.
  - **FAQ #3 & #15 — Konteks support saat inferensi:** memasukkan contoh `support` (`6` baris `test.csv` mesin `T`, `13` baris `train.csv` mesin `TR`) ke input model saat inferensi.
- **Implikasi Internal:** `v1` (Decoder-Only, `LB = 0.64255`) dan `v2` (Enc-Dec, `LB = 0.67659`) menjadi **arsip/diagnostik saja** — tidak boleh dipilih untuk Private LB dan tidak boleh di-ensemble dengan model Pure Encoder (`v3`).
