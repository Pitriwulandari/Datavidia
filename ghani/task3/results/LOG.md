# 🧪 Log Eksperimen Task-3 (Predicting the Impossible) — Ghani

- **Kompetisi:** [Task-3 Datavidia 11.0 — Predicting the Impossible](https://www.kaggle.com/competitions/task-3-datavidia-11-0)
- **Tugas:** *Few-Shot Stateful Cipher / Transducer Prediction* — memprediksi sandi kata terakhir kalimat uji (`pred_1`, `pred_2`) pada `1.000` mesin uji (`850` mesin baru `T` dengan `6` kalimat support + `5` query; `150` mesin `TR` dengan `13` kalimat di `train.csv` + `3` query; total `4.700` query).
- **Metrik Evaluasi:** **`Accuracy@2`** ($\frac{1}{N}\sum \mathbf{1}[y_i = \text{pred\_1}_i \lor y_i = \text{pred\_2}_i]$, *case-sensitive*).
- **Kepatuhan Aturan Ketat:**
  1. **NO External Data & NO Synthetic Data** (*hanya data asli `train.csv` & support `test.csv`*).
  2. **NO LLM / AutoML / GenAI** untuk menghasilkan/memeriksa prediksi; **NO hardcoding / dependency pada `task_id` uji tertentu**.
  3. Wajib **Reproducible (`SEED = 42`)** dan **Zero-Retraining Inference** dengan bobot tersimpan (`.pt`, `.joblib`, dll.).
- **Target Utama:** **Peringkat #1** (benchmark awal Leaderboard 30 Nov 2026 13:39 WIB: `#1 = 0.86453`).

## Skema Validasi Wajib (Sesuai Pembagian Panitia)
- **Split per Mesin (`GroupKFold` / `GroupShuffleSplit` berdasarkan `task_id`)** untuk evaluasi mesin baru `T`: dari `30.600` mesin `TR`, pisahkan *validation machines* terpisah di luar mesin latih, lalu untuk tiap mesin validasi simulasikan kondisi `T` (**6 kalimat asli sebagai `support`, 5 kalimat asli sisanya sebagai `query`**).
- **Evaluasi Rezim `TR` (150 mesin):** Pada mesin latih tersendiri (atau hold-out kalimat di dalam mesin dengan 13→9/10 support vs query), ukur pula akurasi mesin `TR` (`150 × 3 = 450` query = `9,57%` dari 4.700 query) serta laporan komposit `0.9043 * Acc@2_T + 0.0957 * Acc@2_TR`.

## Ringkasan Progresi Versi (`v0` EDA → `v1` → ...)

| Versi | Folder Kode | Folder Model | File Submission | CV `Accuracy@2` (T / TR / Total) | LB Public | Ringkasan Pendekatan |
|---|---|---|---|---|---|---|
| *(persiapan)* | `ghani/task3/src/` | `ghani/task3/models/` | `ghani/submissions/task3/` | *(menunggu unduhan dataset)* | - | Inisialisasi dokumentasi, aturan, dan struktur workspace Task-3. |
