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

- **5-Fold `StratifiedGroupKFold` deterministik**, `seed=42`, cache `ghani/task4/cache/split_v1_seed42.json`.
- Ukuran fold: `{0: 61, 1: 61, 2: 60, 3: 60, 4: 60}` (total `302`).
- **Exact-duplicate pair** `train_6f257d… ↔ train_9db883…` (dHash=0 & pHash=0 dari EDA `v0`) **dikunci di Fold 2** — konstanta hard-coded di `common/splits.py` sehingga bekerja standalone di Kaggle tanpa `eda_summary.json`.
- **5 gambar ultra-dense** (`200–408` segmen: `408/356/211/204/200`) **tersebar tepat 1 per fold `0..4`** via stratifikasi `(class bitmask, density_tier>=200)`.
- **Konvensi piksel:** raw stored pixel, **TANPA EXIF transpose** (`ImageOps.exif_transpose` dilarang — dimensi GT RLE `size` = piksel mentah; 25 gambar train `Orientation=6` ditangani via augmentasi D4).
- Cache inferensi: `ghani/task4/cache/v1_1280/` — aspect-preserving ≤1280px, `pan` int32 1-based index ke `seg_ids`/`seg_cats` (id kompetisi 1..4), `orig_hw`.

## Ringkasan Progresi Versi (`v0` EDA → `v1` → ...)

| Versi | Folder Kode | Folder Model | File Submission | CV `PQ` (`PQ` / `SQ` / `RQ` / per-kelas 1..4) | LB Public (`30%`) | Ringkasan Pendekatan |
|---|---|---|---|---|---|---|
| **v0 (EDA Forensik & Metrik Resmi)** | `src/common/`, `src/v0/` | - | - | *(audit data & unit test PQ/RLE selesai)* | - | `rle.py` bit-exact vs loop Kaggle, `pq_metric.py` (kemudian vektorisasi bincount 35ms/200-seg), `submission.py` validator, `eda_forensic_task4.py` → `results/v0/eda_summary.json` + contact sheets. Temuan: 0 GT error, ~37 segmen/img median (max 408), 1 pasang duplikat bit-identical, test lebih gelap & lebih blur |
| **v1 (Mask2Former Swin-L + 5-Fold CV)** | `src/v1/` | `models/v1/` | `ghani/submissions/task4/` | OOF PQ **`0.4407`** (`rot4`+per-class sweep; per-kelas `{1:0.6925, 2:0.3348, 3:0.3920, 4:0.3433}`); fold single-view Val PQ f0=`0.4067` `{1:0.5679,2:0.3432,3:0.4121,4:0.3036}`, f1=`0.3679` `{1:0.5164,2:0.3127,3:0.3326,4:0.3098}` | **`0.25745`** (`sha256=b2e2fb95ea3648a5`, rank #39/64, #1 `0.43346`) | `facebook/mask2former-swin-large-coco-panoptic` `num_labels=4` (215.5M params), fp16 AMP + fp32 loss, diff-LR, `--grad-checkpoint`, cache `v1_1280` (302 npz), augment D4+mosaic p0.20+blur/dark/noise/elastic/dropout (cv2/numpy), TTA rot4 + Mask-WBF consensus, OOF threshold sweep per-class. Kaggle `GPU T4 x2`, `FOLDS=[0,1]`, `EPOCHS=25`, `IMG_SIZE=896`. **Catatan jujur:** gap OOF→LB `-0.183` diduga kuat domain shift test (saturation median naik ~2.1×, brightness/contrast turun, `lap_var` bimodal blur+grain, 80 gambar `1024×1024` — 20% test) → audit `v1/audit_test_domain.py` disiapkan untuk `v2` |
| **v1.1 (Diag 6-Bucket + Adaptive/Quadrant + Threshold Retune, Bobot v1)** | `src/v2/` | `models/v1/` | `ghani/submissions/task4/submission_v1_1.csv` | `PQ_testproxy` (`732` items): Baseline_v1=`0.3851` → **`Ablation_D_both = 0.4020`** (`B0=0.4515`, `B1=0.3478`, `B2=0.4091`, `B3=0.4462`, `B4=0.4687`, `B5_stacked=0.2623`) | **`0.26872`** (`+0.01127` vs v1, `sha256=c9e342d2ed1bd918`, #50/87, #1 `0.44271`) | Fast v2 engine (`rot4` + adaptive denoise/CLAHE + per-pixel coverage quadrant mosaic + retuned thresholds `stuff=0.30`, `s={2:0.45,3:0.45,4:0.45}`, `a={1:32,2:256,3:256,4:128}`) pada ckpt `v1` fold0+1 (`401` rows, `6` empty, `9090` segs). Probe `ADE20K num_queries=200` terkonfirmasi. **Temuan:** `B5_stacked=0.2623` masih rendah dengan bobot `v1` + 25% gambar test bercorak Matrix-Green / cast ekstrem → perlu retraining `v2` stacked domain-matched + `mask_lab_size=448` + ADE20K+COCO |
