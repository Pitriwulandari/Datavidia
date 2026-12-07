CHECKLIST PENGUMPULAN NOTEBOOK & MODEL TASK-4 DATAVIDIA 11.0
Deadline: 07 Desember 2026 pukul 23.59 WIB
Form: https://forms.gle/KkLheyMfnGLmLaxC9

Submission Final Resmi (Public LB = 0.29465):
  - Kaggle Run: kaggle_train_v2_ade - Version 3
  - Stats     : 401 rows, 0 empty, 12,147 segments, mean_area=70.39%
  - SHA256    : 99403c606e0853cc65731d125c8ffcc19e02689cf832edfbabf77937bfe92764

Isi Paket Pengumpulan (Maksimal 2 Notebook + 5 File Model .pt):
  1. `01_train_v2_ade.ipynb`  — Notebook Model (Training 5-fold Mask2Former Swin-L ADE20K, seed=42, kode eksak Version 3)
  2. `02_infer_v2_ade.ipynb`  — Notebook Submission (ZERO-RETRAINING, 100% OFFLINE, auto-discover 5 file .pt, menghasilkan submission.csv)
  3. `models/best_v2_ade_fold0.pt` .. `models/best_v2_ade_fold4.pt` — 5 checkpoint model .pt (~2.15 GB total)

Cara Reproduksi Zero-Retraining (`02_infer_v2_ade.ipynb`):
  - Kaggle : Attach dataset kompetisi `Task-4 Datavidia 11.0` + dataset/output berisi 5 file `best_v2_ade_fold{0..4}.pt`,
             Accelerator `GPU T4 x2` (atau `T4`), **Internet: OFF**, jalankan `Run All` -> `/kaggle/working/submission.csv`.
  - Lokal  : Taruh 5 file `.pt` di `./models/` (atau set `TASK4_CKPT_DIR`), set `TASK4_DATA_DIR`, jalankan `Run All` -> `./submission.csv`.

Kepatuhan Aturan:
  - Pure-vision Mask2Former Swin-Large ADE20K (`facebook/mask2former-swin-large-ade-panoptic`, `num_labels=4`).
  - Tanpa SAM/CLIP/SigLIP/VLM/LLM/AutoML/GenAI, tanpa data berlabel eksternal, tanpa mask hardcode.
  - Zero-retraining offline inference (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
