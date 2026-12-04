# 🎯 Log Eksperimen Task-4 (Blind Segmentation) — Ghani

- **Kompetisi:** [Task-4 Datavidia 11.0 — Blind Segmentation](https://www.kaggle.com/competitions/task-4-datavidia)
- **Periode:** `4–6 Desember 2026` (Deadline Write-Up 2: `7 Desember 2026`)
- **Tugas:** Panoptic Segmentation `4` kelas anonim (`1=Alfa [Stuff]`, `2=Beta [Thing]`, `3=Gama [Thing]`, `4=Delta [Thing]`) pada `302` gambar train (`train/annotation.csv`) & `401` gambar uji (`test/images/`), output uncompressed COCO RLE non-overlapping.
- **Metrik Evaluasi:** **Panoptic Quality (`PQ`)** dengan ambang $\text{IoU} > 0{,}5$, rata-rata lintas kelas yang muncul di GT/prediksi (empty-empty = `1.0`).
- **Kepatuhan Aturan Ketat:**
  1. **NO Prompt-Based Segmentation** (SAM, CLIP, SigLIP, text/point/box/mask prompts, distillation dari SAM/CLIP).
  2. **NO LLM / VLM / AutoML / AI Generatif**; **NO External Labeled Data**; **NO Manual/Hardcode**.
  3. **ALLOWED:** Pure-vision pretrained / Image Foundation Models tanpa prompt (wajib dokumentasi sumber/versi/modifikasi) + **Pseudo-Labeling** pada data kompetisi + hipotesis kelas.
  4. **Wajib Reproducible & Zero-Retraining Inference** dengan checkpoint tersimpan + `2 submissions/hari`, `2 final selected`.

## Skema Validasi Wajib (`GroupKFold` / `StratifiedGroupKFold` Anti-Leakage)
*(Diisi setelah audit `v0` mengecek duplikat/near-duplicate pHash, kamera/resolusi, dan distribusi kelas antar 302 gambar train — target: 5-Fold `StratifiedGroupKFold` lokal)*

## Ringkasan Progresi Versi (`v0` EDA → `v1` → ...)

| Versi | Folder Kode | Folder Model | File Submission | CV `PQ` (`PQ` / `SQ` / `RQ` / per-kelas 1..4) | LB Public (`30%`) | Ringkasan Pendekatan |
|---|---|---|---|---|---|---|
| **v0 (EDA Forensik & Metrik Resmi)** | `src/common/`, `src/v0/` | - | - | *(audit data & unit test PQ/RLE selesai)* | - | *(diisi setelah `v0` selesai)* |
