"""Build Datavidia 11.0 Write Up 2 (Task-3 & Task-4) as a crisp academic A4 PDF via headless Chrome.

Strictly enforces Panitia Write Up 2 rules:
  1. Task-3 and Task-4 combined in 1 single PDF file (< 10 MB).
  2. Main body strictly <= 8 pages (EXACTLY 8 pages: 4 pages Task-3 + 4 pages Task-4),
     excluding Cover, Daftar Pustaka, and Lampiran.
  3. Proper Indonesian (EYD V) with italicized foreign technical terms.
  4. 100% empirically verified numbers, zero sugarcoating, and honest Hostile Audit transparency.
"""
from __future__ import annotations

import base64
import io
import subprocess
from pathlib import Path
import fitz
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "ghani" / "writeup"
FIG_DIR = OUT_DIR / "figures_wu2"
PREVIEW_DIR = OUT_DIR / "page_previews_wu2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def b64_img(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{data}"


def b64_img_compressed(path: Path, max_w: int = 1600, jpeg_q: int = 86) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            new_h = int(round(im.height * (max_w / im.width)))
            im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_q, optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def build_html() -> str:
    f1 = b64_img(FIG_DIR / "fig1_task3_prog_regime.png")
    f2 = b64_img(FIG_DIR / "fig2_task3_family_comp.png")
    f3 = b64_img(FIG_DIR / "fig3_task4_prog_domain.png")
    f4 = b64_img(FIG_DIR / "fig4_task4_ablation_classes.png")
    app_crops = b64_img_compressed(ROOT / "ghani" / "task4" / "results" / "v0" / "preview_class_crops.png", max_w=1350, jpeg_q=88)
    app_buckets = b64_img_compressed(ROOT / "ghani" / "task4" / "results" / "v1" / "test_domain_buckets.png", max_w=1600, jpeg_q=85)

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Write Up 2 &mdash; Datavidia 11.0 &mdash; Tim p&lt;0.5%</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    color: #0f172a;
    background: #ffffff;
    font-size: 8.85pt;
    line-height: 1.38;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}

  /* Strict fixed-height A4 sheet guarantees ZERO accidental overflow across pages! */
  .sheet {{
    width: 210mm;
    height: 297mm;
    padding: 12.5mm 15mm 14mm 15mm;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    background: #ffffff;
  }}
  .sheet:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}

  /* Header & Footer inside each non-cover sheet */
  .page-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid #1e3a5f;
    padding-bottom: 4px;
    margin-bottom: 8px;
    font-size: 7.5pt;
    color: #475569;
  }}
  .page-header .left {{ font-weight: 700; color: #1e3a5f; letter-spacing: 0.2px; }}
  .page-header .right {{ font-weight: 600; color: #0d9488; }}
  .page-footer {{
    position: absolute;
    bottom: 8.5mm;
    left: 15mm;
    right: 15mm;
    border-top: 0.8px solid #cbd5e1;
    padding-top: 4px;
    display: flex;
    justify-content: space-between;
    font-size: 7.3pt;
    color: #64748b;
  }}
  .page-footer .pg-badge {{
    font-weight: 700;
    color: #1e3a5f;
  }}

  /* Cover Page — solid crisp navy */
  .cover-sheet {{
    padding: 0;
    background: #13294b;
    color: #ffffff;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .cover-top {{
    padding: 18mm 18mm 10mm 18mm;
  }}
  .cover-pill {{
    display: inline-block;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.28);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 8.5pt;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 13mm;
  }}
  .cover-title {{
    font-size: 27pt;
    font-weight: 800;
    line-height: 1.14;
    letter-spacing: -0.5px;
    margin-bottom: 6mm;
  }}
  .cover-sub {{
    font-size: 11.6pt;
    font-weight: 400;
    line-height: 1.48;
    color: #e2e8f0;
    max-width: 168mm;
    margin-bottom: 10mm;
  }}
  .cover-divider {{
    width: 34mm;
    height: 3.5px;
    background: #2dd4bf;
    border-radius: 2px;
    margin-bottom: 10mm;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6mm;
    margin-bottom: 8mm;
  }}
  .kpi-card {{
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 8px;
    padding: 5.5mm 6mm;
  }}
  .kpi-card .tag {{
    font-size: 7.7pt;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: #5eead4;
    font-weight: 700;
    margin-bottom: 3px;
  }}
  .kpi-card .task-name {{
    font-size: 11pt;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .kpi-card .score {{
    font-size: 20pt;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.1;
    margin-bottom: 4px;
  }}
  .kpi-card .desc {{
    font-size: 8.0pt;
    color: #cbd5e1;
    line-height: 1.38;
  }}
  .kpi-card code {{
    background: rgba(255, 255, 255, 0.16);
    color: #f0fdfa;
    padding: 0.5px 4px;
  }}
  .cover-bottom {{
    background: #ffffff;
    color: #0f172a;
    padding: 12mm 18mm 14mm 18mm;
    border-top: 4px solid #2dd4bf;
  }}
  .team-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 5mm;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 3.5mm;
  }}
  .team-name {{
    font-size: 16pt;
    font-weight: 800;
    color: #1e3a5f;
  }}
  .team-inst {{
    font-size: 10pt;
    font-weight: 600;
    color: #0d9488;
  }}
  .members-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 5mm;
    margin-bottom: 6mm;
  }}
  .member-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #1e3a5f;
    border-radius: 5px;
    padding: 3.5mm 4mm;
  }}
  .member-box .m-name {{
    font-weight: 700;
    font-size: 9.5pt;
    color: #0f172a;
    margin-bottom: 2px;
  }}
  .member-box .m-role {{
    font-size: 7.5pt;
    color: #475569;
    line-height: 1.32;
  }}
  .cover-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 7.8pt;
    color: #475569;
    border-top: 1px solid #e2e8f0;
    padding-top: 3.5mm;
  }}

  /* Typography for body pages */
  .part-banner {{
    background: #1e3a5f;
    color: #ffffff;
    padding: 5.5px 11px;
    border-radius: 5px;
    margin-bottom: 7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .part-banner .pt-title {{
    font-size: 10.8pt;
    font-weight: 800;
    letter-spacing: 0.2px;
  }}
  .part-banner .pt-meta {{
    font-size: 7.6pt;
    color: #bae6fd;
    font-weight: 600;
  }}
  .part-banner.teal {{
    background: #0f6266;
  }}

  h2 {{
    font-size: 9.9pt;
    font-weight: 800;
    color: #1e3a5f;
    margin-top: 6px;
    margin-bottom: 3.5px;
    border-left: 3.2px solid #0d9488;
    padding-left: 7px;
    line-height: 1.24;
  }}
  h3 {{
    font-size: 8.9pt;
    font-weight: 700;
    color: #0f4c81;
    margin-top: 4.5px;
    margin-bottom: 2.5px;
  }}
  p {{
    margin-bottom: 5px;
    text-align: justify;
  }}
  ul, ol {{
    margin-left: 15px;
    margin-bottom: 5px;
  }}
  li {{
    margin-bottom: 2.2px;
    text-align: justify;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.6pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 3px;
    color: #0f172a;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}

  /* Callout boxes & equations */
  .callout {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #2563eb;
    border-radius: 4px;
    padding: 5.5px 8.5px;
    margin: 4.5px 0 5.5px 0;
    font-size: 8.2pt;
    line-height: 1.35;
  }}
  .callout.teal {{ border-left-color: #0d9488; background: #f0fdfa; border-color: #99f6e4; }}
  .callout.amber {{ border-left-color: #d97706; background: #fffbeb; border-color: #fde68a; }}
  .callout-title {{ font-weight: 700; color: #1e3a5f; margin-bottom: 2px; }}

  .eq-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 5px 10px;
    margin: 4.5px 0 5.5px 0;
    font-family: "Cambria Math", "Times New Roman", Georgia, serif;
    font-size: 8.9pt;
    text-align: center;
    color: #0f172a;
  }}

  /* Tables — clean booktabs style */
  table {{
    width: 100%;
    table-layout: fixed;
    border-collapse: collapse;
    margin: 4px 0 5.5px 0;
    font-size: 7.45pt;
    line-height: 1.26;
    border-bottom: 1.2px solid #1e3a5f;
  }}
  th {{
    background: #1e3a5f;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 3.6px 5px;
    border: none;
    overflow-wrap: break-word;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.20);
    color: #ffffff;
  }}
  td {{
    padding: 3.0px 5px;
    border: none;
    border-bottom: 0.5px solid #e2e8f0;
    vertical-align: top;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #ecfdf5 !important; font-weight: 700; color: #065f46; }}
  tr.arch td {{ background: #f1f5f9 !important; color: #64748b; font-style: italic; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .ctr {{ text-align: center; }}

  /* Figures */
  .fig-wrap {{
    margin: 4.5px 0 5.5px 0;
    text-align: center;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    border: 0.7px solid #e2e8f0;
    border-radius: 4px;
    display: block;
  }}
  .fig-cap {{
    font-size: 7.45pt;
    color: #475569;
    margin-top: 2.5px;
    text-align: center;
    line-height: 1.3;
  }}

  /* Two-column helper & Pipeline flow */
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px;
    margin: 4px 0 5.5px 0;
  }}
  .mini-card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 5.5px 7.5px;
    font-size: 7.95pt;
  }}
  .mini-card li {{
    text-align: left;
    line-height: 1.32;
    margin-bottom: 2px;
  }}
  .mini-card h4 {{
    font-size: 8.3pt;
    color: #1e3a5f;
    margin-bottom: 3px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 2px;
  }}
  .flow-row {{
    display: flex;
    align-items: stretch;
    gap: 3.5px;
    margin: 4.5px 0 5.5px 0;
  }}
  .flow-step {{
    flex: 1;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-top: 2.8px solid #1e3a5f;
    border-radius: 4px;
    padding: 4px 4.5px;
    font-size: 7.1pt;
    line-height: 1.25;
    text-align: center;
  }}
  .flow-step.accent {{ border-top-color: #0d9488; background: #f0fdfa; }}
  .flow-step strong {{ display: block; color: #1e3a5f; font-size: 7.4pt; margin-bottom: 1.5px; }}
  .flow-arrow {{
    display: flex;
    align-items: center;
    font-weight: 800;
    color: #0d9488;
    font-size: 9.5pt;
  }}

  /* References & Appendix */
  .ref-list {{
    margin-left: 16px;
    font-size: 8.15pt;
    line-height: 1.42;
  }}
  .ref-list li {{
    margin-bottom: 4.5px;
    text-align: justify;
  }}
  .app-img {{
    width: 100%;
    object-fit: contain;
    border: 0.8px solid #cbd5e1;
    border-radius: 4px;
    background: #ffffff;
  }}
</style>
</head>
<body>

<!-- ======================================================================= -->
<!-- COVER PAGE (DI LUAR BATAS 8 HALAMAN)                                    -->
<!-- ======================================================================= -->
<section class="sheet cover-sheet">
  <div class="cover-top">
    <div class="cover-pill">Datavidia 11.0 &bull; Arkavidia &bull; HMIF Institut Teknologi Bandung</div>
    <div class="cover-title">WRITE UP 2<br>BABAK PENYISIHAN</div>
    <div class="cover-sub">
      Arsitektur <em>Pure Non-Autoregressive Bi-Directional Encoder</em> untuk
      <strong>Task-3 (<em>Predicting the Impossible</em>)</strong> dan Segmentasi Panoptik
      <em>Pure-Vision</em> Berketahanan <em>Domain Shift</em> untuk <strong>Task-4 (<em>Blind Segmentation</em>)</strong>
    </div>
    <div class="cover-divider"></div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="tag">Bagian I &bull; Few-Shot Stateful Cipher Prediction</div>
        <div class="task-name">Task-3: Predicting the Impossible</div>
        <div class="score">0.68368 <span style="font-size:10pt;font-weight:600;color:#5eead4;">Public LB (Acc@2)</span></div>
        <div class="desc">
          CV Komposit = <strong>0.63872</strong> (<code>T=0.63365</code>, <code>TR=0.68667</code>) pada 4.700 <em>query</em> uji (850 mesin <code>T</code> + 150 mesin <code>TR</code>).<br>
          <strong>100% <em>Pure Non-Autoregressive Bi-Directional Encoder</em></strong> (Ensemble 50/50 <code>v4_base</code> 44,64M + <code>v5_chain</code> 51,02M).<br>
          Melampaui arsitektur <code>v2</code> <em>Encoder-Decoder</em> terarsip (<code>0.67659</code>) sambil mematuhi aturan Hari-2 sepenuhnya.
        </div>
      </div>
      <div class="kpi-card">
        <div class="tag">Bagian II &bull; 4-Class Anonymous Panoptic Segmentation</div>
        <div class="task-name">Task-4: Blind Segmentation</div>
        <div class="score">0.29465 <span style="font-size:10pt;font-weight:600;color:#5eead4;">Public LB (PQ)</span></div>
        <div class="desc">
          <em>Panoptic Quality</em> pada 401 citra uji (<strong>0 baris kosong</strong>, <strong>12.147 segmen</strong>, cakupan area 70,39%).<br>
          5-Fold <code>v2_ade</code> Mask2Former Swin-L (<em>ADE20K</em>, <code>M=448</code>, <code>augment_v2</code> 88% <em>stacked corruptions</em> + CPU EMA).<br>
          Verifikasi <em>zero-retraining offline</em> (<code>HF_HUB_OFFLINE=1</code>): 2 notebook + 5 <em>checkpoint</em> <code>.pt</code> identik.
        </div>
      </div>
    </div>
  </div>

  <div class="cover-bottom">
    <div class="team-header">
      <div class="team-name">Tim p&lt;0.5%</div>
      <div class="team-inst">Universitas Pamulang</div>
    </div>
    <div class="members-grid">
      <div class="member-box">
        <div class="m-name">Pitri Wulandari</div>
        <div class="m-role">Eksplorasi Data, Pra-pemrosesan &amp; Pemodelan Baseline</div>
      </div>
      <div class="member-box">
        <div class="m-name">Farhat</div>
        <div class="m-role">Analisis Data Eksploratif (EDA) &amp; Rekayasa Fitur</div>
      </div>
      <div class="member-box">
        <div class="m-name">Habib Abdul Ghani</div>
        <div class="m-role">Arsitektur <em>End-to-End</em>, Audit Forensik, <em>Ensemble</em> &amp; <em>Zero-Retraining</em></div>
      </div>
    </div>
    <div class="cover-meta">
      <div><strong>Dokumen:</strong> Write Up 2 (Isi Utama: 8 Halaman &mdash; Hal. 1&ndash;4 Task-3, Hal. 5&ndash;8 Task-4)</div>
      <div><strong>Ketua Tim:</strong> habibabdulghani01@gmail.com &bull; <strong>Tanggal:</strong> 7 Desember 2026</div>
    </div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 1 DARI 8 — TASK-3: PENDAHULUAN, EDA FORENSIK & VALIDASI       -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-3 &mdash; PREDICTING THE IMPOSSIBLE</div>
  </div>

  <div class="part-banner">
    <div class="pt-title">BAGIAN I &mdash; TASK-3: PREDICTING THE IMPOSSIBLE</div>
    <div class="pt-meta">Solusi Final Ensemble v4+v5_ep18 &bull; Public LB 0.68368 &bull; 100% Pure Encoder</div>
  </div>

  <h2>1.1 Latar Belakang Masalah, Struktur Data, dan Metrik Evaluasi</h2>
  <p>
    Task-3 Datavidia 11.0 menyajikan tantangan <em>Few-Shot Stateful Cipher / Transducer Prediction</em>: memprediksi kata sandi
    terakhir dari setiap kalimat uji berdasarkan sejumlah contoh pasangan kalimat <em>plaintext&ndash;ciphertext</em> milik mesin yang sama.
    Dataset latih terdiri atas <strong>30.600 mesin</strong> (awalan <code>TR</code>, masing-masing 13 kalimat lengkap berlabel),
    sedangkan set uji mencakup <strong>1.000 mesin</strong> dengan dua rezim evaluasi yang jelas berbeda:
  </p>
  <ul>
    <li><strong>Rezim <code>T</code> (<em>Unseen Machines</em>, 90,43% bobot):</strong> <strong>850 mesin baru</strong> yang tidak pernah muncul di data latih;
    setiap mesin hanya dibekali <strong>6 kalimat <em>support</em></strong> berlabel untuk menjawab <strong>5 <em>query</em></strong> (total <code>4.250</code> <em>query</em>).</li>
    <li><strong>Rezim <code>TR</code> (<em>Seen Machines</em>, 9,57% bobot):</strong> <strong>150 mesin</strong> dari himpunan <code>train.csv</code>
    (13 kalimat latih diketahui) untuk menjawab <strong>3 <em>query</em></strong> baru per mesin (total <code>450</code> <em>query</em>; keseluruhan <code>4.700</code> <em>query</em>).</li>
  </ul>
  <div class="eq-box">
    Accuracy@2 = (1 / N) &Sigma;<sub>i=1..N</sub> <strong>1</strong>[ y<sub>i</sub> = pred_1<sub>i</sub> &or; y<sub>i</sub> = pred_2<sub>i</sub> ]
    &nbsp;&nbsp;(<em>case-sensitive</em>, N = 4.700; komposit: 0,9043 &middot; Acc<sub>T</sub> + 0,0957 &middot; Acc<sub>TR</sub>)
  </div>

  <h2>1.2 Temuan Empiris EDA Forensik (<code>v0</code>) terhadap Mekanisme Sandi</h2>
  <p>
    Audit forensik menyeluruh atas distribusi karakter, kosakata, dan dependensi antarkata pada <code>train.csv</code> dan <code>test.csv</code>
    menghasilkan tiga temuan empiris fundamental yang membimbing seluruh desain model:
  </p>
  <ol>
    <li><strong>Nol Kebocoran Target Kata Utuh (<code>0 / 4.700 = 0,00%</code>):</strong> Seluruh kosakata kata input pada data uji identik
    <code>300 / 300</code> dengan data latih, namun <strong>tidak satu pun</strong> dari 4.700 kata target <em>query</em> pernah muncul utuh pada kalimat
    <em>support</em> maupun latih mesinnya sendiri. Sebaliknya, cakupan huruf penyusun kata target oleh himpunan <em>support</em> pada rezim <code>T</code>
    mencapai <strong>99,93%</strong>. Artinya, pencarian hafalan kata (<em>verbatim lookup</em>) mustahil berhasil; model wajib menginduksi
    aturan transformasi tingkat karakter/fonologi dari konteks <em>support</em>.</li>
    <li><strong>Determinisme 100% dan Keberadaan <em>Bounded Inter-Word State</em>:</strong> Pengujian konsistensi pemetaan membuktikan hasil
    sandi bernilai <strong>100% deterministik</strong> pada pasangan <code>(task_id, word_pos_0)</code> (<code>5.170 / 5.170</code>) maupun
    <code>(task_id, full_input_prefix, word)</code> (<code>5.325 / 5.325</code>). Sementara itu, kondisioning hanya pada satu kata sebelumnya
    <code>(task_id, prev_out_word, word)</code> konsisten sebesar <strong>93,64%</strong> (<code>6.320 / 6.749</code>), menandakan bahwa banyak mesin
    memiliki <em>state</em> terbatas lintas kata dalam kalimat (bukan sekadar substitusi kata bebas konteks).</li>
    <li><strong>Keragaman Famili Transformasi Struktural:</strong> Inspeksi mesin individual menunjukkan mekanisme beragam, antara lain pergeseran
    huruf siklik bertahap antarkata (contoh siklus-4 pada <code>TR00000</code>), epentesis dan inversi vokal (<code>TR00001</code>), rotasi suku
    kata ditambah akhiran konsonan/vokal seperti <code>-n</code> (<code>T10164</code>), pencerminan palindrom (<code>T10081</code>), serta delesi huruf.</li>
  </ol>

  <h2>1.3 Skema Validasi Disjoint-Mesin dan Pencegahan Kebocoran</h2>
  <p>
    Karena 90,43% bobot kompetisi berasal dari mesin baru (<code>T</code>), pembagian validasi acak tingkat baris akan menimbulkan kebocoran identitas
    mesin yang menyesatkan. Oleh karena itu, seluruh evaluasi lokal kami dikunci menggunakan skema <strong><em>machine-disjoint split</em></strong>
    berbasis <code>task_id</code> dari 30.600 mesin <code>TR</code>:
  </p>

  <div class="two-col">
    <div class="mini-card">
      <h4>Simulasi Rezim Validasi <code>T</code> (n = 4.250)</h4>
      <ul>
        <li>Memisahkan <strong>850 mesin validasi</strong> yang sepenuhnya terisolasi dari data pelatihan model (<em>zero task_id overlap</em>).</li>
        <li>Pada tiap mesin, tepat <strong>6 kalimat</strong> dijadikan <em>support</em> dan <strong>5 kalimat</strong> tersisa menjadi <em>query</em> uji (<code>850 &times; 5 = 4.250</code>).</li>
      </ul>
    </div>
    <div class="mini-card">
      <h4>Simulasi Rezim <code>TR</code> &amp; Skor Komposit (n = 450)</h4>
      <ul>
        <li>Dari 150 mesin <code>TR</code> terholdout kalimatnya (9&ndash;10 kalimat latih sebagai konteks, <strong>3 <em>query</em></strong>), diukur akurasi <code>n = 450</code>.</li>
        <li>Skor gabungan dihitung eksak mengikuti rasio uji resmi: <code>0,9043 &middot; Acc@2<sub>T</sub> + 0,0957 &middot; Acc@2<sub>TR</sub></code>.</li>
      </ul>
    </div>
  </div>

  <div class="callout teal">
    <div class="callout-title">Integritas Fitur Profil Mesin</div>
    Seluruh statistik pemetaan dan fitur struktural (<code>compute_machine_profile</code>) untuk mengevaluasi sebuah mesin uji hanya diekstrak dari
    kalimat <em>support</em> berlabel milik mesin tersebut tanpa mengakses distribusi <em>query</em> lain maupun tabel eksternal.
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 1 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 2 DARI 8 — TASK-3: PIVOT ATURAN & ARSITEKTUR PURE ENCODER       -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-3 &mdash; PIVOT ATURAN &amp; ARSITEKTUR PURE ENCODER</div>
  </div>

  <h2>2.1 Pivot Kepatuhan Aturan Hari-2: Pengarsipan <code>v1/v2</code> ke <em>Pure Bi-Directional Encoder</em></h2>
  <p>
    Pada fase awal kompetisi, kami mengembangkan dua arsitektur berbasis generasi berurutan: <code>v1</code> (<em>Decoder-Only Char-Level
    Transformer</em> 27,3M parameter, <code>CV 0.59617</code>, <code>LB 0.64255</code>) dan <code>v2</code> (<em>Word-Interleaved Encoder-Decoder</em>
    47,25M parameter dengan 6L Encoder + 6L Causal Decoder + <em>joint word beam search</em>, <code>CV 0.63255</code>, <code>LB 0.67659</code>).
    Namun, setelah panitia menerbitkan klarifikasi aturan Hari-2 yang <strong>melarang arsitektur <em>autoregressive decoder</em> maupun
    <em>encoder-decoder</em></strong> (serta mewajibkan <em>encoder-only</em> murni sesuai FAQ #18), tim segera mengarsipkan <code>v1</code> dan
    <code>v2</code> sebagai non-final dan membangun ulang solusi dari nol berbasis <strong>100% <em>Pure Non-Autoregressive Bi-Directional Encoder</em></strong>.
  </p>

  <div class="callout amber">
    <div class="callout-title">Jaminan Kepatuhan Arsitektural <code>v3 &rarr; v4 &rarr; v5</code></div>
    Seluruh model kandidat final (<code>v4_base</code> dan <code>v5_chain</code>) memiliki <strong>nol <em>causal mask</em></strong>,
    <strong>nol <em>decoder</em></strong>, <strong>nol perulangan generasi token <em>autoregressive</em></strong>, dan <strong>nol <em>rule-based
    unwrapper</em></strong>; seluruh posisi karakter slot target diprediksi secara paralel dalam satu <em>forward pass</em> encoder dua arah.
  </div>

  <h2>2.2 Alur Inferensi Paralel <em>Non-Autoregressive</em> (<code>v4</code> &amp; <code>v5</code>)</h2>
  <div class="flow-row">
    <div class="flow-step"><strong>1. Input Episode</strong>6&ndash;13 kalimat <em>support</em> + kalimat <em>query</em></div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>2. Profil Mesin</strong>Ekstrak fitur deterministik <code>312-d</code> / <code>612-d</code></div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>3. Bi-Dir Encoder</strong>Lapisan RoPE + RMSNorm + SwiGLU (tanpa <em>causal mask</em>)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>4. SlotHead Att.</strong><em>Support-attending</em> + paralel <code>L=22</code> slot</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>5. 8-Perm TTA</strong>Agregasi probabilitas <em>top-K</em> <code>v4 + v5</code></div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>6. Prediksi Final</strong><code>pred_1</code> &amp; <code>pred_2</code> paralel</div>
  </div>

  <h2>2.3 Evolusi Arsitektur: <code>v4_base</code> vs <code>v5_chain</code> (<em>All-Word Chain-of-Slots</em>)</h2>
  <p>
    Model pure encoder awal <code>v3</code> (~46M) hanya meraih <code>CV 0.44766</code> karena lemahnya mekanisme perhatian langsung dari
    posisi slot target terhadap pasangan karakter <em>support</em> dan hilangnya jejak <em>state</em> antarkata saat generasi paralel. Untuk
    mengatasi kedua keterbatasan tersebut secara non-autoregresif, kami merancang dua arsitektur komplementer:
  </p>

  <div class="two-col">
    <div class="mini-card">
      <h4>Model A: <code>v4_base</code> (44,64M Params, 40 Epoch A100)</h4>
      <ul>
        <li><strong><em>Machine Profile</em> <code>312-dim</code>:</strong> Ringkasan statistik pergeseran, rasio panjang, selisih kanal fonologis, serta kesesuaian huruf dihitung <strong>hanya dari <em>support</em></strong> (FAQ #18 terstruktur).</li>
        <li><strong><code>SlotHeadV4</code> (<em>Support-Attending</em>):</strong> Lapisan perhatian silang terarah antara representasi 22 slot target terhadap token mesin <em>support</em>, disertai <em>auxiliary length head</em> untuk menstabilkan batas panjang kata keluaran.</li>
        <li><strong>Stabilitas Representasi:</strong> <em>Balanced 4-group embedding</em> (peran, posisi kata, posisi karakter, posisi terbalik) yang diskalakan oleh parameter terlatih <code>g_scale</code>, dilatih dengan <code>seed=42</code>, <em>dropout</em> <code>0,10</code>, <em>weight decay</em> <code>0,10</code>, dan <em>label smoothing</em> <code>0,02</code>.</li>
      </ul>
    </div>
    <div class="mini-card">
      <h4>Model B: <code>v5_chain</code> (51,02M Params, <code>d512/h8/L14</code>, 18 Epoch)</h4>
      <ul>
        <li><strong>Supervisi <em>All-Word Chain-of-Slots</em>:</strong> Alih-alih mengawasi kata terakhir saja, encoder mengawasi seluruh posisi kata kalimat (<code>N_ROLES=7</code>; bobot kerugian kata akhir <code>2,0</code> &amp; kata perantara <code>1,0</code>) untuk memodelkan transisi <em>state</em> antarkata dalam satu lintasan paralel.</li>
        <li><strong><code>SlotHeadV5</code> (<code>SEQ=104</code>):</strong> Menyambungkan blok <code>22</code> slot target + <code>10</code> kata input <em>query</em> + <code>8</code> token mesin <em>query</em> (<code>&lt;M&gt;</code>) + <code>64</code> token <em>support</em> guna memperkaya <em>support-target alignment</em>.</li>
        <li><strong>Profil <code>612-dim</code> &amp; MoE:</strong> Ekspansi profil deterministik (&lt;15 ms/mesin, <em>bit-exact</em> pada 312 dimensi awal <code>v4</code>) serta regularisasi keseimbangan beban MoE (<code>L_bal</code>), <code>seed=123</code>, <code>dropout 0,02</code>, <code>wd 0,05</code>, <code>ls 0,005</code>.</li>
      </ul>
    </div>
  </div>

  <h2>2.4 Kalibrasi Probabilitas Multi-Hipotesis dan <em>Permutation TTA</em></h2>
  <p>
    Karena metrik evaluasi <code>Accuracy@2</code> memberi dua kesempatan jawaban (<code>pred_1</code> dan <code>pred_2</code>), kedua model
    dilatih dengan <strong><em>Multi-Hypothesis Slot Head</em></strong> (<code>K=4</code> hipotesis campuran dengan <em>minimum-loss mixture training</em>)
    sehingga model tidak merata-ratakan dua aturan sandi yang bersaing menjadi satu keluaran buram. Saat inferensi, tiap episode dijalankan dengan
    <strong>8 permutasi urutan kalimat <em>support</em> (TTA)</strong> guna menegakkan invariansi urutan contoh <em>few-shot</em> dan mengekstrak
    distribusi probabilitas kandidat kata yang siap digabungkan pada tingkat probabilitas (<code>--ensemble-probs</code>).
  </p>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 2 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 3 DARI 8 — TASK-3: PROGRESI EKSPERIMEN & ENSEMBLE               -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-3 &mdash; PROGRESI, ENSEMBLE &amp; CV vs LB</div>
  </div>

  <h2>3.1 Rekapitulasi Progresi Eksperimen Task-3 (<code>v1</code> hingga Ensemble Final)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:24%;">Versi &amp; Arsitektur</th>
        <th style="width:11%;" class="num">Param</th>
        <th style="width:10%;" class="num">CV <code>T</code></th>
        <th style="width:10%;" class="num">CV <code>TR</code></th>
        <th style="width:11%;" class="num">CV Komp.</th>
        <th style="width:11%;" class="num">Public LB</th>
        <th style="width:23%;">Status &amp; Catatan Teknis</th>
      </tr>
    </thead>
    <tbody>
      <tr class="arch">
        <td><code>v1</code> Decoder-Only Char-Transf.</td>
        <td class="num">27,30M</td>
        <td class="num">0.58682</td>
        <td class="num">0.68444</td>
        <td class="num">0.59617</td>
        <td class="num">0.64255</td>
        <td>Diarsipkan (dilarang aturan Hari-2)</td>
      </tr>
      <tr class="arch">
        <td><code>v2</code> Word-Interleaved Enc-Dec</td>
        <td class="num">47,25M</td>
        <td class="num">0.62682</td>
        <td class="num">0.68667</td>
        <td class="num">0.63255</td>
        <td class="num">0.67659</td>
        <td>Diarsipkan (dilarang aturan Hari-2)</td>
      </tr>
      <tr>
        <td><code>v3</code> Pure Encoder + FAQ #18</td>
        <td class="num">~46,00M</td>
        <td class="num">0.44565</td>
        <td class="num">0.46667</td>
        <td class="num">0.44766</td>
        <td class="num">&ndash;</td>
        <td>Baseline Pure Encoder pasca-pivot</td>
      </tr>
      <tr>
        <td><code>v4_base</code> Pure Enc + <code>SlotHeadV4</code></td>
        <td class="num">44,64M</td>
        <td class="num">0.61600</td>
        <td class="num">0.68222</td>
        <td class="num">0.62234</td>
        <td class="num">0.66241</td>
        <td><code>best_v4.pt</code> (40 ep A100, <code>312-d</code>)</td>
      </tr>
      <tr>
        <td><code>v5_ep18</code> Pure Enc + <em>Chain-of-Slots</em></td>
        <td class="num">51,02M</td>
        <td class="num">0.61482</td>
        <td class="num">0.65556</td>
        <td class="num">0.61872</td>
        <td class="num">&ndash;</td>
        <td><code>best_v5.pt</code> ep18 (<code>612-d</code>, <code>SEQ=104</code>)</td>
      </tr>
      <tr class="hl">
        <td>Ens 0,50 <code>v4_base</code> + 0,50 <code>v5_ep18</code></td>
        <td class="num">95,66M</td>
        <td class="num">0.63365</td>
        <td class="num">0.68667</td>
        <td class="num">0.63872</td>
        <td class="num">0.68368</td>
        <td>SUBMISSION FINAL TERPILIH (Pure Enc)</td>
      </tr>
      <tr>
        <td><code>v5_swa</code> (0,5&middot;ep17 + 0,5&middot;ep18)</td>
        <td class="num">51,02M</td>
        <td class="num">0.62871</td>
        <td class="num">0.69111</td>
        <td class="num">0.63468</td>
        <td class="num">&ndash;</td>
        <td><em>Weight averaging</em> stabilisasi <code>v5</code></td>
      </tr>
      <tr>
        <td>Ens 0,45 <code>v4_base</code> + 0,55 <code>v5_swa</code></td>
        <td class="num">95,66M</td>
        <td class="num">0.63976</td>
        <td class="num">0.69111</td>
        <td class="num">0.64468</td>
        <td class="num">0.68297</td>
        <td>CV lokal tertinggi; selisih LB &minus;0,00071</td>
      </tr>
    </tbody>
  </table>

  <div class="fig-wrap">
    <img src="{f1}" alt="Progresi CV vs Public LB Task-3 dan Breakdown Panjang Query">
    <div class="fig-cap">
      <strong>Gambar 1.</strong> (a) Progresi <em>CV Komposit</em> vs <em>Kaggle Public LB</em> Task-3: tim berhasil pulih dari penalti pivot <code>v3</code>
      (<code>0.4477</code>) hingga melampaui model terarsip <code>v2</code> (<code>0.67659</code>) memakai 100% <em>Pure Encoder</em> (<strong><code>0.68368</code></strong>).
      (b) Perbandingan <code>Acc@1</code> vs <code>Acc@2</code> Ensemble Final berdasarkan panjang kalimat <em>query</em> dan rezim (<code>T</code> vs <code>TR</code>).
    </div>
  </div>

  <h2>3.2 Integrasi Probabilitas <em>Top-K</em> dan Evaluasi Jujur CV vs Public LB</h2>
  <p>
    Penggabungan distribusi probabilitas kandidat kata (<code>0,50 v4_base + 0,50 v5_ep18</code>) menghasilkan lonjakan konsisten di seluruh metrik:
    CV komposit naik dari <code>0.62234</code> (<code>v4_base</code> solo) dan <code>0.61872</code> (<code>v5_ep18</code> solo) menjadi
    <strong><code>0.63872</code></strong> (<code>+0,01638</code> terhadap solo terbaik), sementara <em>Public LB</em> melonjak <strong><code>+0,02127</code></strong>
    dari <code>0.66241</code> ke <strong><code>0.68368</code></strong>. Yang paling krusial, model gabungan 100% <em>Pure Non-Autoregressive Encoder</em>
    ini turut melampaui model <code>v2</code> <em>Encoder-Decoder</em> yang sempat diarsipkan (<code>0.68368</code> vs <code>0.67659</code>).
  </p>
  <p>
    Pada iterasi akhir, penerapan <em>Stochastic Weight Averaging</em> (<code>v5_swa = 0,5&middot;ep17 + 0,5&middot;ep18</code>) meningkatkan performa solo
    <code>v5</code> secara signifikan (<code>0.61872 &rarr; 0.63468</code>) dan mendorong ensemble <code>0,45 v4_base + 0,55 v5_swa</code> ke rekor CV lokal
    tertinggi <strong><code>0.64468</code></strong>. Namun, uji pada <em>Public LB</em> mencatat skor <code>0.68297</code> (selisih tipis <code>&minus;0,00071</code>
    atau setara ~1 <em>query</em> pada subset 30% publik dibanding <code>0.68368</code>). Sesuai disiplin seleksi berbasis bukti yang telah lolos uji LB,
    submission terpilih tetap dikunci pada <code>sub_v4_v5_ep18_ens_lb068368.csv</code> tanpa memaksakan klaim keunggulan SWA di luar data validasi.
  </p>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 3 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 4 DARI 8 — TASK-3: ANALISIS ERROR PER FAMILI & KEPATUHAN        -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-3 &mdash; ANALISIS FAMILI &amp; KEPATUHAN</div>
  </div>

  <h2>4.1 Bedah Komplementaritas <code>v4_base</code> vs <code>v5_ep18</code> per Famili Sandi</h2>
  <div class="fig-wrap">
    <img src="{f2}" alt="Komplementaritas Famili Sandi Task-3 dan Perbandingan T vs TR">
    <div class="fig-cap">
      <strong>Gambar 2.</strong> (a) Akurasi <code>Acc@2</code> per famili sandi pada rezim <code>T</code> (<code>n=4.250</code>): penggabungan <code>v4_base</code>
      dan <code>v5_ep18</code> mengalahkan kedua model solo pada 6 dari 7 famili sekaligus. (b) Kenaikan skor lintas rezim <code>T</code>, <code>TR</code>, dan komposit.
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th style="width:22%;">Famili Sandi (Rezim <code>T</code>)</th>
        <th style="width:9%;" class="num"><code>n</code></th>
        <th style="width:14%;" class="num"><code>v4_base</code></th>
        <th style="width:14%;" class="num"><code>v5_ep18</code></th>
        <th style="width:15%;" class="num">Ens <code>v4+v5</code></th>
        <th style="width:26%;">Interpretasi Empiris</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>syl_dup</code> (reduplikasi suku)</td>
        <td class="num">265</td>
        <td class="num"><strong>0.6717</strong></td>
        <td class="num">0.6264</td>
        <td class="num"><strong>0.7057</strong></td>
        <td><code>v4</code> dominan; ensemble naik +0,0340</td>
      </tr>
      <tr>
        <td><code>suffix_Vn</code> (akhiran vokal)</td>
        <td class="num">405</td>
        <td class="num"><strong>0.6691</strong></td>
        <td class="num">0.6494</td>
        <td class="num"><strong>0.6815</strong></td>
        <td>Konsistensi posisi akhir kata tinggi</td>
      </tr>
      <tr>
        <td><code>suffix_Ca</code> (akhiran konsonan)</td>
        <td class="num">435</td>
        <td class="num">0.6368</td>
        <td class="num"><strong>0.6920</strong></td>
        <td class="num">0.6736</td>
        <td><code>v5</code> unggul +0,0552 via <em>chain-of-slots</em></td>
      </tr>
      <tr>
        <td><code>exact_same_len</code> (substitusi)</td>
        <td class="num">885</td>
        <td class="num">0.6373</td>
        <td class="num">0.6305</td>
        <td class="num"><strong>0.6475</strong></td>
        <td>Pemetaan karakter sejajar saling melengkapi</td>
      </tr>
      <tr>
        <td><code>other</code> (komposit / siklik)</td>
        <td class="num">1.830</td>
        <td class="num">0.5907</td>
        <td class="num">0.5880</td>
        <td class="num"><strong>0.6055</strong></td>
        <td>Segmen terbesar (43% dari <code>T</code>) &amp; tersulit</td>
      </tr>
      <tr>
        <td><code>exact_rev</code> (cermin / palindrom)</td>
        <td class="num">95</td>
        <td class="num">0.5789</td>
        <td class="num">0.5895</td>
        <td class="num"><strong>0.6000</strong></td>
        <td>Pembalikan indeks tanpa <em>unwrapper</em> manual</td>
      </tr>
      <tr>
        <td><code>has_deletion</code> (penghapusan)</td>
        <td class="num">335</td>
        <td class="num">0.5731</td>
        <td class="num">0.5761</td>
        <td class="num"><strong>0.5940</strong></td>
        <td>Pergeseran indeks membuat slot paralel lebih sulit</td>
      </tr>
    </tbody>
  </table>

  <h2>4.2 <em>Hostile Audit</em>: Keterbatasan Struktural yang Jujur</h2>
  <ul>
    <li><strong>Degradasi Akibat Panjang Kalimat (<em>Inter-Word State</em>):</strong> Pada rezim <code>T</code>, kalimat 1 kata mencapai
    <code>Acc@2 = 0.7740</code> (dan <code>TR = 0.8600</code>), tetapi merosot tajam ke <code>0.5821</code> (2&ndash;4 kata) dan <code>0.6133</code>
    (5&ndash;7 kata). Tanpa <em>decoding</em> autoregresif kata demi kata yang memang dilarang aturan, ketergantungan berantai jarak jauh masih menjadi sumber error utama.</li>
    <li><strong>Nilai Strategis <em>Multi-Hypothesis Head</em> (<code>Acc@1 &rarr; Acc@2</code>):</strong> Selisih antara <code>Acc@1</code> (<code>0.5268</code>)
    dan <code>Acc@2</code> (<code>0.6336</code>) pada rezim <code>T</code> sebesar <strong><code>+0,1068</code></strong> membuktikan bahwa pelapisan 4 hipotesis
    campuran berhasil menjaga dua interpretasi aturan sandi yang paling masuk akal secara terkalibrasi.</li>
  </ul>

  <h2>4.3 Verifikasi Kepatuhan Aturan &amp; Reproduksibilitas Task-3</h2>
  <p>
    Seluruh pipeline Task-3 telah diaudit memenuhi aturan panitia: <strong>nol data eksternal dan nol data sintetis</strong> (100% episode dilatih
    dari <code>train.csv</code> asli), <strong>nol LLM/AutoML</strong>, <strong>nol ketergantungan ID uji</strong>, dan 100% <em>Pure Non-Autoregressive
    Bi-Directional Encoder</em>. Integritas kode diverifikasi dengan <strong>18/18 unit test <code>v4</code></strong> serta <strong>20/20 unit test
    <code>v5</code></strong> lulus penuh di CPU, sedangkan inferensi submission final (<code>sha256=7df18d755d1ca1f8</code>) berjalan <em>zero-retraining</em>
    langsung dari bobot tersimpan <code>best_v4.pt</code> (535,84 MB) dan <code>best_v5.pt</code> (612,44 MB).
  </p>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 4 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 5 DARI 8 — TASK-4: PENDAHULUAN, EDA FORENSIK & VALIDASI       -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-4 &mdash; BLIND SEGMENTATION</div>
  </div>

  <div class="part-banner teal">
    <div class="pt-title">BAGIAN II &mdash; TASK-4: BLIND SEGMENTATION</div>
    <div class="pt-meta">Solusi Final 5-Fold v2_ade &bull; Public LB 0.29465 &bull; 100% Pure-Vision Zero-Retraining</div>
  </div>

  <h2>5.1 Perumusan Masalah dan Metrik <em>Panoptic Quality</em> (<code>PQ</code>)</h2>
  <p>
    Task-4 Datavidia 11.0 menuntut <strong>segmentasi panoptik buta (<em>Blind Panoptic Segmentation</em>)</strong> terhadap 4 kelas anonim
    (<code>1=Alfa</code>, <code>2=Beta</code>, <code>3=Gama</code>, <code>4=Delta</code>) pada <strong>302 citra latih</strong> (<code>.jpg/.png/.webp</code>)
    dan <strong>401 citra uji</strong> (<code>.png</code>), dengan keluaran format <em>uncompressed COCO RLE</em> yang ketat <strong>tidak saling tumpang
    tindih</strong> (<em>non-overlapping</em>). Kinerja dievaluasi menggunakan <em>Panoptic Quality</em> (Kirillov et al., 2019) pada ambang
    <code>IoU &gt; 0,5</code> yang dirata-ratakan lintas kelas aktif (skor <code>empty&ndash;empty = 1,0</code>):
  </p>
  <div class="eq-box">
    PQ = SQ &times; RQ = [ &Sigma;<sub>(p,g)&isin;TP</sub> IoU(p, g) / |TP| ] &times; [ |TP| / (|TP| + 0,5|FP| + 0,5|FN|) ]
  </div>

  <h2>5.2 Profil Empiris 4 Kelas Anonim &amp; Audit Integritas Data Latih (<code>v0</code>)</h2>
  <p>
    Analisis statistik spasial dan inspeksi visual langsung terhadap 302 citra latih (total <code>14.639</code> instans teranotasi; rata-rata
    <code>48,47</code> segmen/citra, median <code>37</code>, persentil-95 <code>122,9</code>, maksimum <code>408</code> segmen pada
    <code>train_0fd1c8&hellip;</code>) mengungkap pembagian semantik <em>Stuff</em> vs <em>Thing</em> yang sangat jelas:
  </p>

  <table>
    <thead>
      <tr>
        <th style="width:15%;">ID &amp; Kelas</th>
        <th style="width:12%;">Tipe Panoptik</th>
        <th style="width:13%;" class="num">Citra Hadir</th>
        <th style="width:12%;" class="num">Total Inst.</th>
        <th style="width:16%;" class="num">Inst/Citra (Med/Max)</th>
        <th style="width:32%;">Hipotesis Semantik Visual &amp; Karakteristik Spasial</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>1: Alfa</code></td>
        <td><strong>Stuff</strong></td>
        <td class="num">299 (99,0%)</td>
        <td class="num">299</td>
        <td class="num">1,0 / 1</td>
        <td>Latar struktural (dinding/lantai/plafon); maks 1 segmen/citra, bersinggungan dengan semua kelas</td>
      </tr>
      <tr>
        <td><code>2: Beta</code></td>
        <td><strong>Thing</strong></td>
        <td class="num">297 (98,3%)</td>
        <td class="num">9.265</td>
        <td class="num">20,0 / 388</td>
        <td>Furnitur padat (kursi, meja, lemari/rak); centroid bawah (<code>y=0,58</code>), 63,3% seluruh instans</td>
      </tr>
      <tr>
        <td><code>3: Gama</code></td>
        <td><strong>Thing</strong></td>
        <td class="num">230 (76,2%)</td>
        <td class="num">983</td>
        <td class="num">3,0 / 31</td>
        <td>Bukaan arsitektural (jendela, pintu, tirai); rasio aspek memanjang (<code>2,35</code>), area besar (1,61%)</td>
      </tr>
      <tr>
        <td><code>4: Delta</code></td>
        <td><strong>Thing</strong></td>
        <td class="num">277 (91,7%)</td>
        <td class="num">4.092</td>
        <td class="num">12,0 / 127</td>
        <td>Perlengkapan atas/elektronik (lampu, monitor, papan); centroid atas (<code>y=0,37</code>), <code>233</code> fragmen &lt;32 px</td>
      </tr>
    </tbody>
  </table>

  <h2>5.3 Dua Temuan Integritas Kritis &amp; Skema 5-Fold <code>StratifiedGroupKFold</code></h2>
  <ol>
    <li><strong>Pasangan Duplikat <em>Bit-Identical</em>:</strong> Pemindaian <em>perceptual hashing</em> menemukan <strong>1 pasang citra latih identik
    sempurna</strong> (<code>train_6f257d&hellip;</code> &harr; <code>train_9db883&hellip;</code> dengan <code>dHash=0</code> dan <code>pHash=0</code>), serta
    0 duplikat kuat antara <code>train</code> dan <code>test</code>. Pasangan ini dikunci bersama ke dalam <strong>Fold 2</strong> agar bebas kebocoran OOF.</li>
    <li><strong>Konvensi Piksel Mentah vs EXIF <code>Orientation=6</code>:</strong> Sebanyak <strong>25 dari 302 citra latih</strong> memiliki tag metadata
    EXIF <code>Orientation=6</code>, namun dimensi <code>size</code> pada RLE <em>ground truth</em> di <code>annotation.csv</code> ternyata mengikuti
    <strong>piksel mentah tersimpan (<em>raw stored pixels</em>) tanpa rotasi EXIF</strong>. Menerapkan <code>ImageOps.exif_transpose()</code> akan membalik
    koordinat 90&deg; secara fatal. Karenanya, seluruh <em>loader</em> menjaga orientasi piksel mentah apa adanya sementara variasi rotasi dipelajari
    melalui augmentasi <code>D4</code> saat pelatihan dan <code>rot4</code> saat inferensi.</li>
    <li><strong>Stratifikasi Kepadatan + Benchmark 6-Bucket Uji (<code>crc32</code>):</strong> Kami membangun <strong>5-Fold <code>StratifiedGroupKFold</code></strong>
    (<code>seed=42</code>; ukuran <code>{61, 61, 60, 60, 60}</code>) yang menyebarkan <strong>5 citra <em>ultra-dense</em></strong> (<code>408, 356, 211, 204, 200</code>
    segmen) tepat 1 citra per fold. Untuk menjembatani jarak domain terhadap test, dibangun pula benchmark validasi korup deterministik
    berbasis benih <code>crc32</code> dengan 6 <em>bucket</em> (<code>B0_clean</code>, <code>B1_noise</code>, <code>B2_blur</code>, <code>B3_dark_color</code>,
    <code>B4_mosaic_cutmix</code>, <code>B5_stacked</code>).</li>
  </ol>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 5 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 6 DARI 8 — TASK-4: AUDIT DOMAIN SHIFT & ARSITEKTUR v2_ade       -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-4 &mdash; AUDIT DOMAIN SHIFT &amp; ARSITEKTUR v2_ade</div>
  </div>

  <h2>6.1 Audit Forensik <em>Domain Shift</em>: Mengapa <code>v1</code> Anjlok &minus;0,183 dari OOF ke Public LB</h2>
  <p>
    Baseline awal <code>v1</code> (2-fold COCO Mask2Former Swin-L, <code>IMG_SIZE=896</code>) memperoleh <strong>OOF PQ bersih <code>0.4407</code></strong>,
    tetapi jatuh ke <strong>Public LB <code>0.25745</code></strong> (kesenjangan <code>&minus;0,183</code>). Alih-alih menebak, kami mengaudit seluruh statistik
    piksel 401 citra uji (<code>audit_test_domain.py</code>) dan menemukan bahwa data uji mengalami <strong>korupsi sintetis ekstrem bertumpuk</strong>:
    hanya ~12,5% citra uji yang bersih, sedangkan sisanya rusak parah di luar distribusi latih (Gambar 3b):
  </p>

  <div class="fig-wrap">
    <img src="{f3}" alt="Progresi OOF vs Public LB Task-4 dan Kuantifikasi Domain Shift Train vs Test">
    <div class="fig-cap">
      <strong>Gambar 3.</strong> (a) Progresi <em>OOF B0/B5 vs Public LB</em> Task-4: metrik <code>B5_stacked</code> jauh lebih selaras dengan realitas
      <em>Public LB</em> dibanding OOF citra bersih. (b) Lonjakan korupsian <em>Test</em> (<code>n=401</code>) dibanding <em>Train</em> (<code>n=302</code>) secara kuantitatif.
    </div>
  </div>

  <ul>
    <li><strong><em>Oversaturation &amp; Color Cast</em> Ekstrem:</strong> Citra dengan saturasi rata-rata <code>&gt;100</code> melonjak <strong>6,8&times;</strong>
    (<code>9,9% &rarr; 67,1%</code>; saturasi <code>&gt;120</code> naik <code>4,3% &rarr; 45,9%</code>), disertai pergeseran kanal RGB tajam (<em>Matrix-green</em>
    dengan <code>green_excess</code> persentil-90 = <code>45,8</code> vs <code>5,2</code> di latih, kuning/merah hangat 188 citra, biru/sian, dan skala abu-abu 13 citra).</li>
    <li><strong>Gelap, Noise, dan Blur Bimodal:</strong> Citra gelap (<em>brightness</em> <code>&lt;85</code>) naik <strong>2,8&times;</strong> (<code>14,2% &rarr; 39,2%</code>),
    <em>noise/grain</em> tinggi (<code>lap_var &gt; 2500</code>) naik <strong>7,6&times;</strong> (<code>4,0% &rarr; 30,4%</code>), dan citra kabur/pikselasi
    (<code>lap_var &lt; 250</code>) naik <strong>4,7&times;</strong> (<code>5,0% &rarr; 23,4%</code>).</li>
    <li><strong>Sintesis <em>Mosaic 2&times;2</em> &amp; <em>CutMix</em> (<code>80 / 401 = 19,95%</code>):</strong> Sebanyak 80 citra uji beresolusi tepat
    <code>1024&times;1024</code> (vs hanya <code>1 / 302 = 0,33%</code> di latih) merupakan komposisi kuadran tergeser (<em>jittered 2&times;2 mosaic</em>)
    serta sisipan <em>CutMix</em> dengan diskontinuitas tepi tajam.</li>
  </ul>

  <h2>6.2 Arsitektur Pure-Vision <code>v2_ade</code>, Augmentasi 88% &amp; Mesin Inferensi Adaptif</h2>
  <p>
    Menjawab akar masalah di atas secara penuh, versi final <strong><code>v2_ade</code></strong> dilatih ulang pada seluruh <strong>5 Fold</strong> di Kaggle
    <code>2&times;T4</code> (23&ndash;24 epoch/fold) memakai <em>backbone</em> murni tanpa <em>prompt</em> <strong><code>facebook/mask2former-swin-large-ade-panoptic</code></strong>
    (<code>215,5M</code> parameter, <code>num_labels=4</code>, <strong>200 <em>object queries</em></strong> — terkonfirmasi pada konfigurasi ADE20K guna menangkap citra
    <em>ultra-dense</em>), dengan resolusi supervisi masker diperbesar 2&times; menjadi <strong><code>mask_lab_size=448</code></strong>, presisi campuran
    <code>fp16 AMP + fp32 loss</code>, <em>differential learning rate</em>, serta <strong>CPU EMA (<code>0,995</code>)</strong>. Resep <code>augment_v2</code> menyuntikkan
    <strong>88% probabilitas korupsian bertumpuk</strong> (LSJ skala <code>0,55&ndash;1,05&times;</code>, <em>D4</em>, <em>CutMix/Mosaic 2&times;2</em>, <em>noise</em> ISO/Gaussian,
    blur/pikselasi, gelombang halus, penggelapan gama, serta pergeseran RGB &amp; saturasi tinggi) agar bobot model kebal secara intrinsik.
  </p>

  <div class="flow-row">
    <div class="flow-step"><strong>1. Input Uji</strong>Raw pixels (tanpa EXIF transpose)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>2. Restorasi Adaptif</strong>Denoise + CLAHE gelap + normalisasi <em>color-cast</em></div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>3. Kuadran 2&times;2</strong>Deteksi <code>1024&sup2;</code> + fusi cakupan per-piksel</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>4. 5-Fold TTA <code>rot4</code></strong>Inferensi <code>work=640</code> (200 queries/view)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>5. Mask-WBF + RLE</strong>Threshold per-kelas &amp; non-overlap RLE</div>
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 6 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 7 DARI 8 — TASK-4: PROGRESI, ABLASI 6-BUCKET & KOMPLEMENTARITAS -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-4 &mdash; PROGRESI &amp; ABLASI 6-BUCKET</div>
  </div>

  <h2>7.1 Rekapitulasi Progresi Eksperimen Task-4 (<code>v1 &rarr; v1.1 &rarr; v2_ade &rarr; v2_ens+</code>)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:27%;">Versi &amp; Konfigurasi Model</th>
        <th style="width:11%;" class="num">OOF B0</th>
        <th style="width:11%;" class="num">OOF B5</th>
        <th style="width:11%;" class="num">OOF Proxy</th>
        <th style="width:11%;" class="num">Public LB</th>
        <th style="width:13%;" class="num">Empty / Segs</th>
        <th style="width:16%;">Status</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>v1</code> (2-Fold COCO, <code>M=224</code>, baseline)</td>
        <td class="num">0.4407</td>
        <td class="num">&ndash;</td>
        <td class="num">0.3851*</td>
        <td class="num">0.25745</td>
        <td class="num">&ndash;</td>
        <td>Baseline awal</td>
      </tr>
      <tr>
        <td><code>v1.1</code> (Bobot <code>v1</code> + Fast v2 Eng. <code>Abl_D</code>)</td>
        <td class="num">0.4515</td>
        <td class="num">0.2623</td>
        <td class="num">0.4020*</td>
        <td class="num">0.26872</td>
        <td class="num">6 / 9.090</td>
        <td>+0,01127 LB tanpa retrain</td>
      </tr>
      <tr class="hl">
        <td><code>v2_ade</code> (5-Fold ADE20K, <code>M=448</code>, aug 88%)</td>
        <td class="num">0.4301</td>
        <td class="num">0.2788</td>
        <td class="num">0.3486&dagger;</td>
        <td class="num">0.29465</td>
        <td class="num">0 / 12.147</td>
        <td>SUBMISSION FINAL TERPILIH</td>
      </tr>
      <tr>
        <td><code>v2_coco</code> (5-Fold COCO, <code>M=448</code>, aug 88%)</td>
        <td class="num">0.4401</td>
        <td class="num">0.2694</td>
        <td class="num">0.3480&dagger;</td>
        <td class="num">&ndash;</td>
        <td class="num">&ndash;</td>
        <td>Unggul di <code>B0</code> &amp; kelas <code>Beta</code></td>
      </tr>
      <tr class="arch">
        <td><code>v2_ens+</code> (10m ADE+COCO + <code>ovl=0.65</code>)</td>
        <td class="num">0.4778</td>
        <td class="num">0.3092</td>
        <td class="num">0.3850&dagger;</td>
        <td class="num">N/A</td>
        <td class="num">0 / 13.976</td>
        <td>Pasca-kuota (kuota 0/3)</td>
      </tr>
    </tbody>
  </table>
  <p style="font-size:7.15pt;color:#475569;margin-top:-2px;margin-bottom:4px;">
    *<code>v1</code>/<code>v1.1</code> dievaluasi pada 732 item 6-bucket Fold 0&ndash;1; &dagger;<code>v2</code> dievaluasi pada 604 item 2-bucket penuh 5-Fold (<code>B0_clean</code> + <code>B5_stacked</code>).
  </p>

  <div class="fig-wrap">
    <img src="{f4}" alt="Ablasi 6-Bucket v1 ke v1.1 dan PQ per Kelas v2_ade vs v2_coco">
    <div class="fig-cap">
      <strong>Gambar 4.</strong> (a) Pembuktian terisolasi setiap komponen mesin inferensi <code>v1.1</code> pada 732 item 6-bucket dengan bobot model tetap.
      (b) Perbandingan <em>PQ</em> per kelas anonim antara <code>v2_ade</code>, <code>v2_coco</code>, dan temuan pasca-kuota <code>v2_ens+</code> (<em>pseudo-OOF 2-bucket</em>).
    </div>
  </div>

  <h2>7.2 Analisis Ablasi 6-Bucket dan Dampak Pelatihan Ulang <code>v2_ade</code></h2>
  <ul>
    <li><strong>Isolasi Efek Inferensi (<code>v1 &rarr; v1.1</code>):</strong> Pada bobot <code>v1</code> yang sama, penalaan ambang batas (<code>Abl_A</code>)
    meningkatkan skor ke <code>0.3886</code>. Penambahan <em>Adaptive Restoration</em> (<code>Abl_B</code>) mendongkrak <code>B1_noise</code> (<code>+0,0118</code>)
    dan <code>B3_dark_color</code> (<code>+0,0118</code>), sedangkan <em>Per-Pixel Coverage Quadrant Mosaic</em> (<code>Abl_C</code>) melompatkan
    <code>B4_mosaic_cutmix</code> sebesar <strong><code>+0,0510</code></strong> (<code>0.4215 &rarr; 0.4724</code>). Kombinasi keduanya (<code>Abl_D / v1.1</code>)
    mengangkat <em>Public LB</em> ke <code>0.26872</code> (<code>+0,01127</code>).</li>
    <li><strong>Kenaikan Nyata Retraining <code>v2_ade</code>:</strong> Melatih 5 fold pada <em>pretraining indoor</em> ADE20K dengan resolusi supervisi masker
    <code>448 px</code> dan <code>augment_v2</code> mendongkrak ketahanan kondisi terburuk <code>B5_stacked</code> dari <code>0.2623 &rarr; 0.2788</code>,
    mengeliminasi seluruh 6 prediksi kosong menjadi <strong>0 baris kosong</strong>, menaikkan deteksi objek valid dari <code>9.090 &rarr; 12.147</code>
    segmen (rerata cakupan area <code>70,39%</code>), serta mendorong <strong>Public LB ke <code>0.29465</code></strong> (<code>+0,02593</code> vs <code>v1.1</code>,
    <code>+0,03720</code> vs baseline <code>v1</code>).</li>
    <li><strong>Komplementaritas <em>Pretraining</em>:</strong> <code>v2_ade</code> unggul jelas pada kelas latar <code>Alfa</code> (<code>0.5686</code> vs
    <code>0.5475</code>) dan skenario ekstrem <code>B5_stacked</code> (<code>0.2788</code> vs <code>0.2694</code>), sedangkan <code>v2_coco</code> lebih kuat pada
    furnitur padat <code>Beta</code> (<code>0.2537</code> vs <code>0.2335</code>) dan citra bersih <code>B0_clean</code> (<code>0.4401</code> vs <code>0.4301</code>).</li>
  </ul>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 7 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 8 DARI 8 — TASK-4: HOSTILE AUDIT, PASCA-KUOTA & KEPATUHAN       -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-4 &mdash; HOSTILE AUDIT &amp; KEPATUHAN</div>
  </div>

  <h2>8.1 <em>Hostile Audit</em> &amp; Bedah Kegagalan Jujur Solusi Final <code>v2_ade</code></h2>
  <p>
    Secara objektif, meskipun <code>v2_ade</code> memperbaiki skor secara konsisten pada <em>Public LB</em> (<code>0.25745 &rarr; 0.26872 &rarr; 0.29465</code>)
    dan mencapai cakupan penuh tanpa baris kosong, audit kritis terhadap hasil OOF dan submission menampakkan tiga celah penting:
  </p>
  <ol>
    <li><strong>Kesenjangan Berat pada Korupsi Bertumpuk:</strong> Selisih antara <code>B0_clean = 0.4301</code> dan <code>B5_stacked = 0.2788</code>
    (serta <code>Public LB = 0.29465</code>) menegaskan bahwa kombinasi <em>noise</em> tinggi, blur ekstrem, dan pergeseran spektrum RGB masih
    menurunkan <em>recall</em> dan ketepatan batas masker di bawah ambang <code>IoU &gt; 0,5</code>.</li>
    <li><strong>Dominasi <em>False Negatives</em> pada Kelas <em>Thing</em> Padat (<code>Beta &amp; Delta</code>):</strong> Pada kelas <code>Beta</code>
    (<code>PQ = 0.2335</code>) dan <code>Delta</code> (<code>PQ = 0.2867</code>), citra dengan ratusan kursi/monitor berdekatan masih banyak menghasilkan
    <em>FN</em> (terlewat atau bergabung saat klasterisasi <em>Mask-WBF</em>). Selain itu, batas resolusi <code>work_max_side=640</code> membatasi
    ketajaman deteksi fragmen kecil (&lt;32 px) yang sering dijumpai pada kelas <code>Delta</code>.</li>
    <li><strong>Efek Kepadatan Fold pada Perbandingan OOF:</strong> Nilai <code>B0_clean</code> 5-fold <code>v2_ade</code> (<code>0.4301</code>)
    tampak lebih rendah daripada 2-fold <code>v1</code> (<code>0.4407</code>) terutama karena Fold 2&ndash;4 memuat citra berkerapatan rata-rata jauh lebih
    tinggi (<code>49,6&ndash;55,1</code> segmen/citra vs <code>43,4&ndash;44,0</code> pada Fold 0&ndash;1) sekaligus efek regularisasi dari porsi augmentasi
    korup 88% saat pelatihan.</li>
  </ol>

  <h2>8.2 Temuan Eksperimen Pasca-Kuota <code>v2_ens+</code> (Transparansi Ilmiah)</h2>
  <div class="callout amber">
    <div class="callout-title">Peringatan Integritas: Eksperimen Lokal Pasca-Kuota Harian Kaggle (Tidak Digunakan sebagai Skor Final)</div>
    Sesudah kuota pengumpulan harian tim habis (<code>0/3</code> tersisa) menjelang tenggat Kaggle, tim menyelesaikan pengujian diagnostik
    <strong><code>v2_ens+</code> (10 model: 5 fold <code>v2_ade</code> + 5 fold <code>v2_coco</code>)</strong> beserta tiga perbaikan hasil audit kegagalan:
    (1) pemicu restorasi khusus citra ber-<em>cast</em> biru ekstrem (<code>blue_ex &gt; 15</code>), (2) pemeliharaan resolusi klasterisasi ke <code>256 px</code>
    dengan <code>iou_thr=0,40</code> untuk menahan objek kecil, dan (3) penalaan <code>overlap_thr=0,65</code> pada penyusunan RLE non-tumpang-tindih.
    Pada evaluasi OOF 3-fold &times; 2-bucket, konfigurasi ini melonjakkan <code>PQ_proxy</code> menjadi <strong><code>0.3850</code></strong>
    (<code>B0=0.4778</code>, <code>B5=0.3092</code>; <code>Alfa=0.6114</code>, <code>Beta=0.2692</code>, <code>Gama=0.3342</code>, <code>Delta=0.3251</code>) dengan
    <code>13.976</code> segmen uji (<code>0</code> kosong). Sesuai prinsip kejujuran ilmiah, capaian ini dilaporkan murni sebagai referensi ablasi dan
    <strong>tidak diklaim sebagai skor submission resmi</strong>; paket final panitia tetap 100% mengikuti <code>v2_ade</code> (<code>LB 0.29465</code>).
  </div>

  <h2>8.3 Kepatuhan Aturan &amp; Audit <em>Zero-Retraining</em> Task-4</h2>
  <p>
    Seluruh sistem <code>v2_ade</code> menggunakan <em>backbone</em> murni visi berlisensi terbuka (<code>facebook/mask2former-swin-large-ade-panoptic</code>)
    <strong>tanpa</strong> model berbasis <em>prompt</em> (SAM, CLIP, SigLIP), <strong>tanpa</strong> LLM/VLM/AI Generatif, <strong>tanpa</strong> data berlabel
    eksternal, dan <strong>tanpa</strong> pelabelan manual. Kedua notebook resmi (<code>01_train_v2_ade.ipynb</code> untuk pelatihan dan
    <code>02_infer_v2_ade.ipynb</code> untuk prediksi) beserta 5 berkas bobot <code>best_v2_ade_fold0..4.pt</code> (431,36 MB/fold) telah diverifikasi
    mampu berjalan <strong>100% <em>offline</em> tanpa pelatihan ulang</strong> (<code>HF_HUB_OFFLINE=1</code>) dan menghasilkan berkas
    <code>submission_v2_ade.csv</code> dengan <em>checksum</em> SHA-256 yang identik sempurna dengan submission final Kaggle (<code>0.29465</code>).
  </p>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 8 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- DAFTAR PUSTAKA (DI LUAR BATAS 8 HALAMAN)                                -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">DAFTAR PUSTAKA</div>
  </div>

  <div class="part-banner">
    <div class="pt-title">DAFTAR PUSTAKA</div>
    <div class="pt-meta">Di Luar Batas 8 Halaman Isi Utama</div>
  </div>

  <ol class="ref-list" style="margin-top:8px;">
    <li>Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., &amp; Girdhar, R. (2022). Masked-attention Mask Transformer for Universal Image Segmentation (<em>Mask2Former</em>). <em>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</em>, 1290&ndash;1299.</li>
    <li>Ghiasi, G., Cui, Y., Srinivas, A., Qian, R., Lin, T.-Y., Cubuk, E. D., Le, Q. V., &amp; Zoph, B. (2021). Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation (<em>Large-Scale Jittering</em>). <em>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</em>, 2918&ndash;2928.</li>
    <li>Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., &amp; Wilson, A. G. (2018). Averaging weights leads to wider optima and better generalization (<em>Stochastic Weight Averaging</em>). <em>Conference on Uncertainty in Artificial Intelligence (UAI)</em>, 876&ndash;885.</li>
    <li>Kirillov, A., He, K., Girshick, R., Rother, C., &amp; Doll&aacute;r, P. (2019). Panoptic Segmentation. <em>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</em>, 9404&ndash;9413.</li>
    <li>Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Doll&aacute;r, P., &amp; Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context. <em>European Conference on Computer Vision (ECCV)</em>, 740&ndash;755.</li>
    <li>Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., &amp; Guo, B. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. <em>Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)</em>, 10012&ndash;10022.</li>
    <li>Shazeer, N. (2020). GLU Variants Improve Transformer (<em>SwiGLU</em>). <em>arXiv preprint arXiv:2002.05202</em>.</li>
    <li>Solovyev, R., Wang, W., &amp; Gabruseva, T. (2021). Weighted boxes fusion: Ensembling boxes from different object detection models. <em>Image and Vision Computing</em>, 107, 104117.</li>
    <li>Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., &amp; Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding (<em>RoPE</em>). <em>Neurocomputing</em>, 568, 127063.</li>
    <li>Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &amp; Polosukhin, I. (2017). Attention Is All You Need. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 30, 5998&ndash;6008.</li>
    <li>Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., &amp; Yoo, Y. (2019). CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. <em>Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)</em>, 6023&ndash;6032.</li>
    <li>Zhang, B., &amp; Sennrich, R. (2019). Root Mean Square Layer Normalization (<em>RMSNorm</em>). <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 32, 12360&ndash;12371.</li>
    <li>Zhou, B., Zhao, H., Puig, X., Xiao, T., Fidler, S., Barriuso, A., &amp; Torralba, A. (2019). Semantic Understanding of Scenes Through the ADE20K Dataset. <em>International Journal of Computer Vision (IJCV)</em>, 127(3), 302&ndash;321.</li>
  </ol>

  <div class="callout" style="margin-top:12px;">
    <div class="callout-title">Pernyataan Kepatuhan Lisensi &amp; Etika Kompetisi</div>
    Seluruh perangkat lunak (<code>PyTorch</code>, <code>Hugging Face Transformers</code>, <code>OpenCV</code>, <code>NumPy</code>, <code>SciPy</code>,
    <code>scikit-learn</code>, <code>Pillow</code>, <code>pandas</code>) dan bobot <em>pretrained</em> visi murni
    (<code>facebook/mask2former-swin-large-ade-panoptic</code> &amp; <code>coco-panoptic</code>) berlisensi sumber terbuka (Apache-2.0 / MIT / BSD).
    Untuk Task-3, 100% bobot encoder dilatih dari nol pada <code>train.csv</code> asli tanpa data sintetis, tanpa data eksternal, tanpa LLM/AutoML,
    serta 100% <em>Pure Non-Autoregressive Bi-Directional Encoder</em> sesuai aturan Hari-2. Untuk Task-4, tidak ada SAM, CLIP, VLM, LLM, maupun
    anotasi eksternal yang digunakan.
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Daftar Pustaka</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- LAMPIRAN A: BUKTI VISUAL EDA & DOMAIN SHIFT TASK-4                      -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">LAMPIRAN A &mdash; BUKTI VISUAL AUDIT TASK-4</div>
  </div>

  <div class="part-banner teal">
    <div class="pt-title">LAMPIRAN A &mdash; BUKTI VISUAL AUDIT KELAS &amp; DOMAIN SHIFT TASK-4</div>
    <div class="pt-meta">Di Luar Batas 8 Halaman Isi Utama &bull; Inspeksi Empiris Data Latih &amp; Uji</div>
  </div>

  <h3>A.1 Sampel Potongan 4 Kelas Anonim dari Data Latih (<code>preview_class_crops.png</code>)</h3>
  <p style="font-size:8.0pt;margin-bottom:3.5px;">
    Validasi visual hipotesis semantik kelas anonim dari 302 citra latih: <code>Alfa</code> (<em>Stuff</em> dinding/lantai/plafon),
    <code>Beta</code> (<em>Thing</em> furnitur seperti kursi/meja/rak), <code>Gama</code> (<em>Thing</em> bukaan vertikal jendela/pintu), dan
    <code>Delta</code> (<em>Thing</em> lampu/layar/monitor/papan pada area atas ruangan).
  </p>
  <div class="fig-wrap" style="margin:2px 0 7px 0;">
    <img class="app-img" style="max-height:96mm;" src="{app_crops}" alt="Potongan Visual 4 Kelas Anonim Task-4">
  </div>

  <h3>A.2 Audit Visual Bucket Korupsi Data Uji Task-4 (<code>test_domain_buckets.png</code>)</h3>
  <p style="font-size:8.0pt;margin-bottom:3.5px;">
    Sampel representatif dari 401 citra uji (<code>test/images/*.png</code>) yang memperlihatkan spektrum korupsian sintetis pemicu anjloknya
    <code>v1</code>: saturasi ekstrem, <em>color cast</em> hijau/merah/biru kuat, citra sangat gelap, blur/pikselasi, <em>noise</em> berbutir tinggi, serta
    komposisi <em>jittered mosaic</em> <code>1024&times;1024</code> yang melatarbelakangi desain <code>augment_v2</code> (88%) dan restorasi adaptif.
  </p>
  <div class="fig-wrap" style="margin:2px 0 0 0;">
    <img class="app-img" style="max-height:102mm;" src="{app_buckets}" alt="Audit Bucket Domain Shift Data Uji Task-4">
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Lampiran A</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- LAMPIRAN B: INVENTARIS ARTEFAK & BUKTI ZERO-RETRAINING                  -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 2 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">LAMPIRAN B &mdash; INVENTARIS ARTEFAK &amp; REPRODUCIBILITY</div>
  </div>

  <div class="part-banner">
    <div class="pt-title">LAMPIRAN B &mdash; INVENTARIS ARTEFAK MODEL &amp; BUKTI ZERO-RETRAINING</div>
    <div class="pt-meta">Di Luar Batas 8 Halaman Isi Utama &bull; Verifikasi Task-3 &amp; Task-4</div>
  </div>

  <h2>B.1 Inventaris Artefak Final Task-3 (<code>Ensemble v4 + v5_ep18</code> &mdash; Public LB <code>0.68368</code>)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:36%;">Komponen / Lokasi Artefak</th>
        <th style="width:19%;">Format / Ukuran</th>
        <th style="width:45%;">Keterangan &amp; Hasil Verifikasi</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>ghani/task3/notebooks/v4/colab_train_infer_v4.ipynb</code></td>
        <td>Notebook (<code>0,14 MB</code>)</td>
        <td>Pelatihan &amp; validasi <code>v4_base</code> 40 epoch di A100 (<code>seed=42</code>); 18/18 unit test CPU lulus.</td>
      </tr>
      <tr>
        <td><code>ghani/task3/notebooks/v5/colab_train_infer_v5.ipynb</code> &amp; <code>kaggle_infer_v5.ipynb</code></td>
        <td>Notebook (<code>0,23 MB</code> &amp; <code>0,22 MB</code>)</td>
        <td>Pelatihan <code>v5_chain</code> 18 epoch (<code>seed=123</code>, 20/20 unit test lulus) + notebook inferensi ensemble Kaggle.</td>
      </tr>
      <tr>
        <td><code>ghani/task3/models/v4/best_v4.pt</code> &amp; <code>ghani/task3/models/v5/best_v5.pt</code></td>
        <td>PyTorch <code>.pt</code> (<code>535,84 MB</code> &amp; <code>612,44 MB</code>)</td>
        <td>Bobot tersimpan <em>Pure Non-Autoregressive Encoder</em> <code>v4_base</code> (44,64M) &amp; <code>v5_ep18</code> (51,02M) untuk inferensi ulang tanpa latih ulang.</td>
      </tr>
      <tr class="hl">
        <td><strong>Submission Final Task-3 (<code>sub_v4_v5_ep18_ens_lb068368.csv</code>)</strong></td>
        <td><strong>4.700 baris (<code>0,68368</code> LB)</strong></td>
        <td><code>sha256: 7df18d755d1ca1f8bdfcc66a71419c6966074b9a1cad3a780d954c226597203c</code> (100% reproduktif dari probabilitas tersimpan).</td>
      </tr>
    </tbody>
  </table>

  <h2>B.2 Inventaris Artefak Final Task-4 (<code>v2_ade 5-Fold</code> &mdash; Public LB <code>0.29465</code>)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:36%;">Komponen / Lokasi Artefak</th>
        <th style="width:19%;">Format / Ukuran</th>
        <th style="width:45%;">Keterangan &amp; Hasil Verifikasi</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>ghani/task4/temp_submit/01_train_v2_ade.ipynb</code></td>
        <td>Notebook Model (<code>0,38 MB</code>)</td>
        <td>Ekstrak persis dari eksekusi <code>kaggle_train_v2_ade</code> Version 3 (<code>seed=42</code>, 5 fold, output dibersihkan).</td>
      </tr>
      <tr>
        <td><code>ghani/task4/temp_submit/02_infer_v2_ade.ipynb</code></td>
        <td>Notebook Submission (<code>0,39 MB</code>)</td>
        <td>100% <strong><em>zero-retraining</em> &amp; <em>offline</em> (<code>HF_HUB_OFFLINE=1</code>)</strong>; penemuan otomatis jalur bobot &amp; ekstrak <code>.zip</code> + <em>dry-run</em> CPU PASS.</td>
      </tr>
      <tr>
        <td><code>ghani/task4/temp_submit/models/best_v2_ade_fold0..4.pt</code> (5 berkas)</td>
        <td>PyTorch <code>.pt</code> (<code>5 &times; 431,36 MB</code>)</td>
        <td>Diverifikasi via <code>torch.load</code>: 760 tensor/fold utuh, berhenti di epoch terbaik <code>23/23/19/19/19</code> (OOF <code>best_pq</code>: <code>0.4031/0.3833/0.3033/0.3334/0.3211</code>).</td>
      </tr>
      <tr>
        <td><code>ghani/task4/temp_submit/models/postproc_v2_ade.json</code></td>
        <td>JSON (<code>738 B</code>)</td>
        <td>Konfigurasi pascapemrosesan terkalibrasi (<code>stuff_thr=0,38</code>, <code>score=0,45</code>, <code>area={{32,256,256,128}}</code>, <code>rot4</code>), tertanam juga sebagai cadangan di notebook.</td>
      </tr>
      <tr class="hl">
        <td><strong>Submission Final Task-4 (<code>submission_v2_ade.csv</code>)</strong></td>
        <td><strong>401 baris (<code>0,29465</code> LB)</strong></td>
        <td><code>sha256: 99403c606e0853cc65731d125c8ffcc19e02689cf832edfbabf77937bfe92764</code> (<code>0</code> baris kosong, <code>12.147</code> segmen, rata-rata cakupan <code>70,39%</code>).</td>
      </tr>
    </tbody>
  </table>

  <h2>B.3 Ringkasan Lingkungan Komputasi &amp; Dependensi</h2>
  <p>
    Pelatihan Task-3 (<code>v4_base</code> dan <code>v5_chain</code>) dijalankan pada akselerator <strong>Google Colab NVIDIA A100 80GB</strong>,
    sedangkan pelatihan 5-fold dan inferensi Task-4 (<code>v2_ade</code>) serta penggabungan inferensi Task-3 dijalankan pada
    <strong>Kaggle <code>2&times; NVIDIA T4 16GB</code></strong>. Eksplorasi data forensik, eksekusi rangkaian unit test (38 unit test Task-3, 25 unit test
    Task-4), serta verifikasi <em>zero-retraining offline</em> dikerjakan secara lokal pada perangkat Windows AMD64 berbasis
    <code>Python 3.10/3.12</code>, <code>PyTorch 2.x</code>, <code>Hugging Face Transformers</code>, <code>OpenCV</code>, <code>NumPy</code>,
    <code>SciPy</code>, <code>scikit-learn</code>, dan <code>Pillow</code>.
  </p>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Lampiran B</div>
  </div>
</section>

</body>
</html>
"""


def main():
    html_path = OUT_DIR / "p_lt_0.5pct_2_WU.html"
    pdf_path = OUT_DIR / "p_lt_0.5pct_2_WU.pdf"
    html_path.write_text(build_html(), encoding="utf-8")
    print(f"Wrote HTML: {html_path}")

    chrome_candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in chrome_candidates if p.exists()), None)
    assert browser is not None, "No headless Chrome/Edge found!"

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    print("Rendering PDF via:", browser.name)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Browser PDF render failed (rc={res.returncode}): {res.stderr}")

    doc = fitz.open(pdf_path)
    n_pages = len(doc)
    size_mb = pdf_path.stat().st_size / (1024 ** 2)
    print(f"SUCCESS: Rendered {pdf_path} ({size_mb:.2f} MB) | Total pages = {n_pages}")
    print("Expected breakdown: 1 Cover + 8 Body (Pages 2..9) + 1 Daftar Pustaka + 2 Lampiran = 12 pages")
    assert n_pages == 12, f"Expected 12 pages, got {n_pages}"
    assert size_mb < 10.0, f"PDF exceeds 10 MB limit: {size_mb:.2f} MB"
    for old in PREVIEW_DIR.glob("page_*.png"):
        old.unlink()
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=130)
        out_png = PREVIEW_DIR / f"page_{i+1:02d}.png"
        pix.save(str(out_png))
    doc.close()
    print(f"Rendered {n_pages} PNG page previews in {PREVIEW_DIR}")


if __name__ == "__main__":
    main()
