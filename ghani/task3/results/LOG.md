# 🧪 Log Eksperimen Task-3 (Predicting the Impossible) — Ghani

- **Kompetisi:** [Task-3 Datavidia 11.0 — Predicting the Impossible](https://www.kaggle.com/competitions/task-3-datavidia-11-0)
- **Tugas:** *Few-Shot Stateful Cipher / Transducer Prediction* — memprediksi sandi kata terakhir kalimat uji (`pred_1`, `pred_2`) pada `1.000` mesin uji (`850` mesin baru `T` dengan `6` kalimat support + `5` query; `150` mesin `TR` dengan `13` kalimat di `train.csv` + `3` query; total `4.700` query).
- **Metrik Evaluasi:** **`Accuracy@2`** ($\frac{1}{N}\sum \mathbf{1}[y_i = \text{pred\_1}_i \lor y_i = \text{pred\_2}_i]$, *case-sensitive*).
- **Kepatuhan Aturan Ketat:**
  1. **NO External Data & NO Synthetic Data** (*hanya data asli `train.csv` & support `test.csv`*).
  2. **NO LLM / AutoML / GenAI** untuk menghasilkan/memeriksa prediksi; **NO hardcoding / dependency pada `task_id` uji tertentu**.
  3. Wajib **Reproducible (`SEED = 42`)** dan **Zero-Retraining Inference** dengan bobot tersimpan (`.pt`, `.joblib`, dll.).
- **Target Utama:** **Peringkat #1** (benchmark Leaderboard 30 Nov 2026 ~14:18 WIB: `#1 Krocoilo = 0.95744`, `#2 sistemhitam = 0.86453`, `#3 bikin ai pake ai = 0.83758`).

## Skema Validasi Wajib (Sesuai Pembagian Panitia)
- **Split per Mesin (`GroupKFold` / `GroupShuffleSplit` berdasarkan `task_id`)** untuk evaluasi mesin baru `T`: dari `30.600` mesin `TR`, pisahkan *validation machines* terpisah di luar mesin latih, lalu untuk tiap mesin validasi simulasikan kondisi `T` (**6 kalimat asli sebagai `support`, 5 kalimat asli sisanya sebagai `query`**).
- **Evaluasi Rezim `TR` (150 mesin):** Pada mesin latih tersendiri (atau hold-out kalimat di dalam mesin dengan 13→9/10 support vs query), ukur pula akurasi mesin `TR` (`150 × 3 = 450` query = `9,57%` dari 4.700 query) serta laporan komposit `0.9043 * Acc@2_T + 0.0957 * Acc@2_TR`.

## Ringkasan Progresi Versi (`v0` EDA → `v1` → ...)

| Versi | Folder Kode | Folder Model | File Submission | CV `Accuracy@2` (T / TR / Total) | LB Public | Ringkasan Pendekatan |
|---|---|---|---|---|---|---|
| **v0 (EDA Forensik)** | [src/v0/eda_forensic_task3.py](../src/v0/eda_forensic_task3.py), [src/v0/eda_deep_task3.py](../src/v0/eda_deep_task3.py) | - | - | *(audit data mentah selesai)* | - | **Fakta Empiris Kunci:** (1) `300/300` kata input sama antara train & test; (2) **`0/4700 (0,00%)`** kata target query muncul di support/train mesinnya sendiri (*wajib generalisasi aturan/karakter*, cakupan huruf support `T` `99,93%`); (3) **Deterministik 100%** pada `(tid, word_pos_0)` (`5170/5170`) & `(tid, full_in_prefix, word)` (`5325/5325`); (4) `(tid, prev_out_word, word)` cocok `93,64%` (`6320/6749`), menandakan *state* terbatas di antara kata; (5) Mesin beragam (pergeseran huruf bertahap/stateful siklus-4 seperti `TR00000`, epentesis/inversi vokal `TR00001`, rotasi suku kata + akhiran `-n` `T10164`, palindrom cermin `T10081`). |
| **v1 (Meta-ICL Transformer)** | [src/common/](../src/common/), [src/v1/](../src/v1/) | [models/v1/](../models/v1/) | `submissions/task3/sub_v1_task3.csv` | `CV = 0.59617` (`T=0.58682`, `TR=0.68444`) | `LB = 0.64255` — **[ARSIP — TIDAK SAH FINAL: Decoder-Only dilarang aturan Hari-2]** | Decoder-only char-level transformer 27,3M params (RoPE, RMSNorm, SwiGLU, KV-cache), episode packer 100% data asli dengan loss-weight per token, beam search constraint jumlah-kata + unwrapper palindrom OOD + TTA permutasi support. 58/58 unit test CPU lulus. |
| **v2 (Word-Interleaved Enc-Dec)** | [src/v2/](../src/v2/) | [models/v2/](../models/v2/) | `submissions/task3/sub_v2_task3.csv` | `CV = 0.63255` (`T=0.62682`, `TR=0.68667`) | `LB = 0.67659` — **[ARSIP — TIDAK SAH FINAL: Enc-Dec dilarang aturan Hari-2]** | Word-interleaved bi-directional encoder (6L) + causal cross-attn decoder (6L), 47,25M params, structural embeddings (`role/wpos/cpos/rcpos`), joint word beam search + KV cache, dropout/wd/label-smoothing anti-overfit, 2-GPU sharded inference + probs ensemble-ready. 66/66 unit test CPU lulus. |
| **v3 (Pure Encoder + FAQ #18)** | [src/v3/](../src/v3/) | [models/v3/](../models/v3/) | `submissions/task3/sub_v3_task3.csv` (nanti) | *(menyusul)* | - | **100% Pure Non-Autoregressive Bi-Directional Encoder** (~46M, `v3_base`): ZERO decoder/loop AR/unwrapper palindrom sesuai aturan Hari-2. FAQ #18 feature engineering (hitung `cnt_word`/`cnt_char` per kelas fonologis mod p, alignment kanal, shift/diff support→output), Multi-Hypothesis Slot Head (`K=4` + mixture loss), packed multi-query + prefix truncation, single-forward-pass inference + perm TTA. |
