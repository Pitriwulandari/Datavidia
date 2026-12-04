# 🎯 TASK-4 DATAVIDIA 11.0 — Blind Segmentation

Dokumentasi resmi dan catatan teknis internal **Task-4 Datavidia 11.0** (snapshot awal diambil **4 Desember 2026 ~09:30 WIB**).

---

## 🔗 Informasi Resmi Kompetisi (dari Kaggle)
- **Tautan Kaggle:** [https://www.kaggle.com/competitions/task-4-datavidia](https://www.kaggle.com/competitions/task-4-datavidia)
- **Penyelenggara:** Datavidia (HMIF ITB / Arkavidia)
- **Tipe:** Community Prediction Competition (Private)
- **Topik Resmi (dari Rules):** *Kompetisi segmentasi aset kampus* (*Blind Segmentation* — ID kelas disamarkan)
- **Hadiah / Poin:** Kudos (*Does not award Points or Medals*)
- **Timeline (Snapshot 4 Des 2026 09:30 WIB):** Dibuka ~2 jam sebelumnya (`4 Des 2026 ~07:30 WIB`), tertulis **"3 days to go"** (sesuai pengumuman panitia: **4–6 Desember 2026**; deadline Write-Up 2: **7 Desember 2026**; pantau jam tutup pasti di halaman Kaggle Overview → Timeline dalam WIB).
- **Partisipasi Awal:** 107 Entrants.
- **Batas Submisi Harian:** Maksimal **2 submission / hari / tim**.
- **Pilihan Final Private:** Maksimal **2 submission terbaik** dipilih untuk evaluasi Private; skor Private = skor tertinggi dari 2 submission terpilih (jika seri, submission yang masuk lebih dulu menang).
- **Pembagian Leaderboard:**
  - **Public LB (~30% data uji):** Menampilkan skor sementara selama kompetisi.
  - **Private LB (~70% data uji tersisa):** Penentu hasil akhir kompetisi.
  - *Catatan halaman Overview:* tertulis *"Final Submission Score = 30% Public Score + 70% Private Score"* pada bagian Leaderboard overview, namun pada bagian *Rules (General §7 & Competition-Specific)* ditegaskan Private Leaderboard menentukan hasil akhir (pada prinsipnya keduanya sama karena 30% public + 70% private atas test set penuh = skor seluruh test set).

---

## 📖 Deskripsi Masalah & Struktur Data (`Overview` & `Data`)

- **Konteks Kasus:** Aufar harus mensegmentasikan ratusan foto dengan kondisi gambar yang anomali: **ukuran berbeda, pencahayaan bervariasi, tingkat keterlihatan rendah/samar, sebagian tertutup objek lain (*occlusion*), sangat buram (*blur*), hingga kemungkinan terputar/terbalik (*rotation/flip*)**.
- **Dataset (`3,46 GB`, `705` files):**
  - `train/images/`: **`302` gambar pelatihan** (`.png`/`.jpg`).
  - `train/annotation.csv`: ID gambar dan anotasi segmen pelatihan (`category_id`, `mask`).
  - `test/images/`: **`401` gambar uji** tanpa anotasi.
  - `sample_submission.csv` (`29,69 kB`): `401` `image_id` uji (urutannya wajib identik).

### Daftar 4 Kelas Anonim (`Stuff` vs `Thing`)
| `category_id` | Nama Anonim | Jenis | Definisi Panoptic |
|---:|---|---|---|
| **1** | **Alfa** | **Stuff** | Area latar/permukaan yang tidak dibagi menjadi objek individual. Bagian terpisah memakai ID stuff yang sama digabung menjadi **1 segmen** per gambar. |
| **2** | **Beta** | **Thing** | Objek yang dapat dibedakan satu per satu (*instance*). Tiap objek terpisah mendapat **segmen tersendiri** (mis. 3 objek Beta terpisah = 3 segmen). |
| **3** | **Gama** | **Thing** | Objek yang dapat dibedakan satu per satu (*instance*). |
| **4** | **Delta** | **Thing** | Objek yang dapat dibedakan satu per satu (*instance*). |

---

## 🎯 Metrik Evaluasi: Panoptic Quality (PQ)

Penilaian memperhatikan kecocokan `category_id` dan tumpang tindih mask antara segmen prediksi ($p$) dan acuan ($g$):
- Segmen $p$ dan $g$ pada `category_id` yang sama dapat dipasangkan (1-ke-1) jika **$\text{IoU}(p, g) > 0{,}5$**.
- Segmen prediksi tanpa pasangan = $FP_c$; segmen acuan terlewat = $FN_c$.
- Rumus per kelas $c$:

$$\text{PQ}_c = \frac{\sum_{(p,g)\in TP_c} \text{IoU}(p, g)}{|TP_c| + 0.5|FP_c| + 0.5|FN_c|}$$

- Skor akhir = rata-rata $\text{PQ}_c$ untuk setiap `category_id` yang muncul pada acuan atau prediksi (ID yang hanya muncul di prediksi menyumbang $FP_c$; jika acuan dan prediksi sama-sama tidak memiliki segmen pada kelas tersebut, skor kelas bernilai $1$).

### Format Mask & Submission (`Uncompressed COCO RLE`)
- **Format RLE:** Uncompressed COCO RLE (`size`: `[tinggi, lebar]`, `counts`: daftar integer run-length **column-major** `.T.reshape(-1)` dimulai dari piksel bernilai `0` / di luar mask):
  ```python
  import numpy as np

  def encode_rle(mask: np.ndarray) -> list[int]:
      pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
      counts = []
      previous = 0
      run_length = 0
      for pixel in pixels:
          if pixel == previous:
              run_length += 1
          else:
              counts.append(run_length)
              run_length = 1
              previous = int(pixel)
      counts.append(run_length)
      return counts
  ```
- **Format CSV (`image_id,segments`):**
  - Tepat `401` baris sesuai urutan `sample_submission.csv`.
  - Kolom `segments` berisi string JSON array `[{"category_id": int, "segmentation": {"size": [H, W], "counts": [...]}}]`, atau `[]` jika tidak ada segmen.
  - **Aturan Ketat Validasi Mask:**
    1. **TIDAK BOLEH tumpang tindih (*non-overlapping*)** antar seluruh mask dalam satu gambar!
    2. Ukuran `size: [H, W]` harus sama dengan dimensi asli gambar tersebut.
    3. **Mask tidak boleh kosong** (harus ada piksel bernilai 1; piksel non-segmen dibiarkan background).

---

## ⚖️ Aturan Ketat Kompetisi (WAJIB DIPATUHI — Risiko Diskualifikasi!)

### 1. Metode & Model yang DILARANG Keras
- **Manual / Hardcoding:** Dilarang mengisi mask manual atau hardcode prediksi.
- **LLM, AutoML, & AI Generatif:** Dilarang dalam bentuk apa pun di seluruh pipeline untuk menghasilkan prediksi/konten submission.
- **Prompt-Based Segmentation (ZERO TOLERANCE):** Dilarang menggunakan model segmentasi berbasis prompt dalam bentuk apa pun (termasuk via *distillation learning* maupun *prompt-learning*): **SAM**, **CLIP**, **SigLIP**, dan model sejenis yang memakai prompt teks, titik (*point*), kotak (*box*), atau mask sebagai masukan untuk menentukan segmentasi.
- **Visual Language Model (VLM):** Dilarang menggunakan VLM dalam bentuk apa pun (GPT-4o, Gemma, LLaVA, Qwen-VL, dll.).
- **Data Eksternal Berlabel:** Dilarang menambahkan data eksternal berlabel ke pelatihan.

### 2. Metode & Fitur yang DIIZINKAN (Maksimalkan!)
- **Pure-Vision Pretrained / Image Foundation Model:** **DIIZINKAN**, selama murni menerima citra **tanpa prompt** teks maupun interaktif (mis. **DINOv2**, **ConvNeXt**, **Swin**, **Mask2Former / MaskDINO / OneFormer** dengan backbone pure-vision ImageNet/DINOv2 — pastikan konfigurasi model murni *no-prompt* dan bukan SAM/CLIP!). Bobot pretrained harus tersedia untuk publik serta dicantumkan sumber, versi, dan modifikasinya di notebook.
- **Pseudo-Labeling:** **SECARA EKSPLISIT DIIZINKAN** untuk Task-4 pada data kompetisi (terutama `401` `test/images/` tanpa menambahkan dataset eksternal!). Dengan rasio `302 train` vs `401 test`, *high-confidence pseudo-labeling* adalah senjata legal utama!
- **Hipotesis Makna Kelas:** Peserta **diizinkan dan diharapkan** membuat hipotesis mengenai apa sebenarnya 4 kelas (`Alfa/Beta/Gama/Delta` pada aset kampus) sebagai pertimbangan desain model serta menuliskannya di **Write-Up 2 (7 Desember)**.

### 3. Deliverable Wajib (Reproducible & Zero-Retraining)
- Wajib menyerahkan notebook lengkap (pemrosesan data, model, training, inferensi) + file bobot tersimpan (`.pt`, `.pth`, `.h5`, `.keras`, dll.) yang dapat menjalankan **inferensi tanpa melatih ulang dari awal**.
- Seluruh output di notebook wajib berasal dari eksekusi kode.
- Tim resmi: **Tim `p<0.5%` — Universitas Pamulang** (Pitri Wulandari, Farhat, Habib Abdul Ghani).
