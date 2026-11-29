# Paket Pengumpulan Resmi Task-2 Datavidia 11.0 — Versi `v8` (Final Auto-Selected)

- **Tim:** `p<0.5%` — Universitas Pamulang (Pitri Wulandari, Farhat, Ghani)
- **Submission Final Terpilih di Kaggle:** `submission_v8_ghani.csv` (**Public LB Macro F1 = `0.49893`**)
- **Form Pengumpulan:** `https://forms.gle/2NDHiu86ZLLDLBHb8`
- **Deadline:** 29 November 2026, pukul `23:59 WIB`

---

## 1. Dua Notebook Wajib (Maksimal 2 Notebook)
Berada di folder `ghani/task2/notebooks/v8/`:

1. **Notebook Model (Pelatihan Reproducible):**
   - `01_model_training_task2_v8_ghani.ipynb`
   - 100% *self-contained* (tanpa impor modul lokal eksternal), `SEED = 42`.
   - Sudah dieksekusi penuh dan terbukti menghasilkan ulang prediksi **`3.180/3.180 (100,00%)`** identik bit-for-bit (`SHA-256: 96b1764f07ae5cc6757f7011b216a773ab3c3726e3847b3205d0fa065826c0fa`) terhadap `submission_v8_ghani.csv`.
2. **Notebook Submission (*Zero-Retraining Inference*):**
   - `02_submission_inference_task2_v8_ghani.ipynb`
   - 100% *self-contained* dan **nol kode pelatihan** (nol `.fit()`, nol `optimizer`, nol `backward()`, nol klasterisasi).
   - Memuat langsung artefak tersimpan di `ghani/task2/models/v8/` dan mendukung ekstraksi fitur otomatis dari citra mentah `Task-2/Fenomena/<Id>/{pre.jpg, post.jpg}` apabila dijalankan di mesin baru tanpa cache (terbukti paritas `max_abs_diff = 0.00e+00` pada seluruh 15 blok fitur).
   - Terbukti menghasilkan file submission **`3.180/3.180 (100,00%)`** identik bit-for-bit (`SHA-256: 96b1764f07ae5cc6757f7011b216a773ab3c3726e3847b3205d0fa065826c0fa`) terhadap `submission_v8_ghani.csv` di Kaggle.

---

## 2. Folder Model Hasil Train (`ghani/task2/models/v8/`, 12 File, ~725 MB)
Pastikan seluruh file berikut ikut dikumpulkan dalam folder model (mis. Google Drive / arsip `.zip`):
- `mlp_v8_f0.pt`, `mlp_v8_f1.pt`, `mlp_v8_f2.pt`, `mlp_v8_f3.pt`, `mlp_v8_f4.pt` (5 bobot PyTorch `ResidualMLP`)
- `lr_v8.joblib` (5-fold Logistic Regression)
- `svm_v8.joblib` (5-fold RBF-SVM)
- `lgb_v8.joblib` (5-fold LightGBM)
- `knn_v8.joblib` (5-fold Cosine kNN)
- `feature_state_v8.joblib` (parameter transformasi tetap: *regime centering*, `StandardScaler`, `PCA(256)`)
- `cluster_mapping_v8.json` & `pretrained_spec_v8.json` (metadata pemetaan & deklarasi model *pretrained* publik)

---

## 3. Cara Menjalankan di Mesin Panitia / Google Colab / Kaggle
1. Letakkan seluruh file model di atas ke satu folder (mis. `models_v8/`).
2. Buka `02_submission_inference_task2_v8_ghani.ipynb`, atur `DATA_DIR` (ke folder `Task-2/` berisi `Fenomena/` & `sample_submission.csv`) dan `MODEL_DIR` (ke folder `models_v8/`), lalu jalankan **Run All** (*tanpa melatih ulang*).
3. File submission akhir akan tersimpan dan lolos seluruh validasi otomatis (`3.180` baris, 0 NaN, 6 kelas lengkap, SHA-256 identik dengan submission Kaggle).
