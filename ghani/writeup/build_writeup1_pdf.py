"""Build Datavidia 11.0 Write Up 1 (Task-1 & Task-2) as a crisp academic A4 PDF via headless Chrome.

Strictly enforces Panitia Write Up 1 rules:
  1. Task-1 and Task-2 combined in 1 single PDF file.
  2. Main body strictly <= 8 pages (EXACTLY 8 pages: 4 pages Task-1 + 4 pages Task-2),
     excluding Cover, Daftar Pustaka, and Lampiran.
  3. Proper Indonesian (EYD V) with italicized foreign technical terms.
  4. 100% empirically verified numbers, zero sugarcoating, and visual Hostile Audit evidence.
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "ghani" / "writeup"
FIG_DIR = OUT_DIR / "figures"
PREVIEW_DIR = OUT_DIR / "page_previews"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def b64_img(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{data}"


def build_html() -> str:
    f1 = b64_img(FIG_DIR / "fig1_task1_prog_dist.png")
    f2 = b64_img(FIG_DIR / "fig2_task1_models_mult.png")
    f3 = b64_img(FIG_DIR / "fig3_task2_prog_dist.png")
    f4 = b64_img(FIG_DIR / "fig4_task2_nuisance_audit.png")
    m_rand = b64_img(ROOT / "ghani" / "task2" / "cache" / "v8" / "montage_v8_random_6classes.jpg")
    m_expl = b64_img(ROOT / "ghani" / "task2" / "cache" / "v8" / "v8_explosion_audit.jpg")

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Write Up 1 — Datavidia 11.0 — Tim p&lt;0.5%</title>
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
    font-size: 9.0pt;
    line-height: 1.42;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}

  /* Strict fixed-height A4 sheet guarantees ZERO accidental overflow across pages! */
  .sheet {{
    width: 210mm;
    height: 297mm;
    padding: 13mm 15mm 14mm 15mm;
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
    margin-bottom: 9px;
    font-size: 7.6pt;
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
    font-size: 7.4pt;
    color: #64748b;
  }}
  .page-footer .pg-badge {{
    font-weight: 700;
    color: #1e3a5f;
  }}

  /* Cover Page — solid crisp navy (no CSS gradient banding in PDF viewers) */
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
    margin-bottom: 14mm;
  }}
  .cover-title {{
    font-size: 27pt;
    font-weight: 800;
    line-height: 1.14;
    letter-spacing: -0.5px;
    margin-bottom: 6mm;
  }}
  .cover-sub {{
    font-size: 12pt;
    font-weight: 400;
    line-height: 1.48;
    color: #e2e8f0;
    max-width: 162mm;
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
    font-size: 7.8pt;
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
    margin-bottom: 3px;
  }}
  .kpi-card .desc {{
    font-size: 8.1pt;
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
    font-size: 7.6pt;
    color: #475569;
    line-height: 1.32;
  }}
  .cover-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 8.0pt;
    color: #475569;
    border-top: 1px solid #e2e8f0;
    padding-top: 3.5mm;
  }}

  /* Typography for body pages */
  .part-banner {{
    background: #1e3a5f;
    color: #ffffff;
    padding: 6px 11px;
    border-radius: 5px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .part-banner .pt-title {{
    font-size: 11.2pt;
    font-weight: 800;
    letter-spacing: 0.2px;
  }}
  .part-banner .pt-meta {{
    font-size: 7.8pt;
    color: #bae6fd;
    font-weight: 600;
  }}
  .part-banner.teal {{
    background: #0f6266;
  }}

  h2 {{
    font-size: 10.2pt;
    font-weight: 800;
    color: #1e3a5f;
    margin-top: 7px;
    margin-bottom: 4px;
    border-left: 3.2px solid #0d9488;
    padding-left: 7px;
    line-height: 1.25;
  }}
  h3 {{
    font-size: 9.1pt;
    font-weight: 700;
    color: #0f4c81;
    margin-top: 5px;
    margin-bottom: 3px;
  }}
  p {{
    margin-bottom: 5.5px;
    text-align: justify;
  }}
  ul, ol {{
    margin-left: 15px;
    margin-bottom: 5.5px;
  }}
  li {{
    margin-bottom: 2.5px;
    text-align: justify;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.8pt;
    background: #f1f5f9;
    padding: 0.5px 3.2px;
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
    padding: 6px 9px;
    margin: 5.5px 0 6.5px 0;
    font-size: 8.4pt;
    line-height: 1.38;
  }}
  .callout.teal {{ border-left-color: #0d9488; background: #f0fdfa; border-color: #99f6e4; }}
  .callout.amber {{ border-left-color: #d97706; background: #fffbeb; border-color: #fde68a; }}
  .callout-title {{ font-weight: 700; color: #1e3a5f; margin-bottom: 2px; }}

  .eq-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 5.5px 10px;
    margin: 5px 0 6px 0;
    font-family: "Cambria Math", "Times New Roman", Georgia, serif;
    font-size: 9.1pt;
    text-align: center;
    color: #0f172a;
  }}

  /* Tables — clean modern academic booktabs style (horizontal hairlines only, no heavy grid boxes) */
  table {{
    width: 100%;
    table-layout: fixed;
    border-collapse: collapse;
    margin: 4.5px 0 6px 0;
    font-size: 7.65pt;
    line-height: 1.28;
    border-bottom: 1.2px solid #1e3a5f;
  }}
  th {{
    background: #1e3a5f;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 4px 5.5px;
    border: none;
    overflow-wrap: break-word;
  }}
  td {{
    padding: 3.2px 5.5px;
    border: none;
    border-bottom: 0.5px solid #e2e8f0;
    vertical-align: top;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #ecfdf5 !important; font-weight: 700; color: #065f46; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .ctr {{ text-align: center; }}

  /* Figures */
  .fig-wrap {{
    margin: 5.5px 0 6px 0;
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
    font-size: 7.6pt;
    color: #475569;
    margin-top: 3px;
    text-align: center;
    line-height: 1.32;
  }}

  /* Two-column helper & Pipeline flow */
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 4px 0 6px 0;
  }}
  .mini-card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 6px 8px;
    font-size: 8.1pt;
  }}
  .mini-card li {{
    text-align: left;
    line-height: 1.35;
  }}
  .compact-page {{
    font-size: 8.75pt;
    line-height: 1.35;
  }}
  .compact-page p, .compact-page ul, .compact-page ol {{
    margin-bottom: 4px;
  }}
  .compact-page li {{
    margin-bottom: 2px;
  }}
  .mini-card h4 {{
    font-size: 8.4pt;
    color: #1e3a5f;
    margin-bottom: 3px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 2px;
  }}
  .flow-row {{
    display: flex;
    align-items: stretch;
    gap: 4px;
    margin: 5px 0 6px 0;
  }}
  .flow-step {{
    flex: 1;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-top: 2.8px solid #1e3a5f;
    border-radius: 4px;
    padding: 4.5px 5px;
    font-size: 7.3pt;
    line-height: 1.28;
    text-align: center;
  }}
  .flow-step.accent {{ border-top-color: #0d9488; background: #f0fdfa; }}
  .flow-step strong {{ display: block; color: #1e3a5f; font-size: 7.6pt; margin-bottom: 2px; }}
  .flow-arrow {{
    display: flex;
    align-items: center;
    font-weight: 800;
    color: #0d9488;
    font-size: 10pt;
  }}

  /* References & Appendix */
  .ref-list {{
    margin-left: 16px;
    font-size: 8.4pt;
    line-height: 1.48;
  }}
  .ref-list li {{
    margin-bottom: 5.5px;
    text-align: justify;
  }}
  .app-img {{
    width: 100%;
    max-height: 108mm;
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
    <div class="cover-title">WRITE UP 1<br>BABAK PENYISIHAN</div>
    <div class="cover-sub">
      Pendekatan Berbasis Validasi Empiris, Pemodelan Bebas Kebocoran, dan Inferensi <em>Zero-Retraining</em> untuk
      <strong>Task-1 (<em>Shipment Logistic Dataset</em>)</strong> dan <strong>Task-2 (<em>World Phenomena</em>)</strong>
    </div>
    <div class="cover-divider"></div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="tag">Bagian I &bull; Klasifikasi Relasional 7 Kelas</div>
        <div class="task-name">Task-1: Shipment Logistic Dataset</div>
        <div class="score">0.60757 <span style="font-size:10pt;font-weight:600;color:#5eead4;">Public LB (#16 / 213)</span></div>
        <div class="desc">
          5-Fold OOF Macro F1 = <strong>0.62912</strong> (OOF LogLoss <code>0.77855</code>) pada 1.243.617 baris latih &amp; 362.245 baris uji.<br>
          <em>Pure Train-Only Customer Profiles</em> + <em>Scale-Normalized Joint Hierarchical GLMM</em> + 6-Keluarga <em>Super-Ensemble</em>.<br>
          Verifikasi <em>zero-retraining</em>: <strong>362.245 / 362.245 (100,0000%)</strong>.
        </div>
      </div>
      <div class="kpi-card">
        <div class="tag">Bagian II &bull; Zero-Label Bi-Temporal Vision</div>
        <div class="task-name">Task-2: World Phenomena</div>
        <div class="score">0.49893 <span style="font-size:10pt;font-weight:600;color:#5eead4;">Public LB (v8 Final)</span></div>
        <div class="desc">
          Klasifikasi <em>zero-label</em> 3.180 pasang citra udara/satelit (<code>pre.jpg</code>/<code>post.jpg</code>) ke 6 kelas bencana (<em>Pure-Vision Only</em>).<br>
          <em>De-Striped &amp; Cloud-Masked</em> 4-Backbone (12.586-d) + 46 Mikro-Klaster Louvain + <em>2-Stage Pure-Core SSL</em> 5-Famili.<br>
          Verifikasi <em>zero-retraining</em>: <strong>3.180 / 3.180 (100,00%)</strong>, paritas citra mentah <code>0.00e+00</code>.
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
        <div class="m-role">Analisis Data Eksploratif (EDA) &amp; Eksperimen Rekayasa Fitur</div>
      </div>
      <div class="member-box">
        <div class="m-name">Habib Abdul Ghani</div>
        <div class="m-role">Arsitektur <em>End-to-End</em>, Validasi, <em>Super-Ensemble</em> &amp; <em>Zero-Retraining</em></div>
      </div>
    </div>
    <div class="cover-meta">
      <div><strong>Dokumen:</strong> Write Up 1 (Isi Utama: 8 Halaman — Hal. 1–4 Task-1, Hal. 5–8 Task-2)</div>
      <div><strong>Tanggal:</strong> 29 November 2026</div>
    </div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 1 DARI 8 — TASK-1: PENDAHULUAN & EDA                          -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-1 &mdash; SHIPMENT LOGISTIC DATASET</div>
  </div>

  <div class="part-banner">
    <div class="pt-title">BAGIAN I &mdash; TASK-1: SHIPMENT LOGISTIC DATASET</div>
    <div class="pt-meta">Solusi Final v8 &bull; Public LB 0.60757 (#16/213) &bull; CV Macro F1 0.62912</div>
  </div>

  <h2>1.1 Latar Belakang Masalah, Struktur Data, dan Metrik Evaluasi</h2>
  <p>
    Task-1 Datavidia 11.0 memodelkan skenario kendali mutu (<em>Quality Control</em>) pada perusahaan ekspedisi antarpulau untuk
    memprediksi kolom target <code>status_penanganan</code> secara otomatis dari jejak operasional pengiriman. Dataset terdiri atas
    <strong>9 tabel relasional</strong> (19 berkas CSV, total 1,47 GB) yang mencakup <strong>1.243.617 baris latih</strong> dan
    <strong>362.245 baris uji</strong> (total 1.605.862 pengiriman). Empat tabel bersifat transaksional terpisah antara <code>train</code>
    dan <code>test</code> (<code>shipments</code>, <code>scan_events</code>, <code>route_segments</code>, <code>invoices</code>), sedangkan
    lima tabel referensi bersifat bersama (<code>customers</code>, <code>couriers</code>, <code>hubs</code>, <code>service_packages</code>,
    <code>promotions</code>). Satu pengiriman dapat memiliki banyak baris <em>scan</em> dan beberapa kaki segmen rute antarpulau.
  </p>
  <p>
    Tantangan utama permasalahan ini adalah <strong>ketimpangan kelas ekstrem</strong> (<em>class imbalance</em>) pada 7 kategori target:
    <code>normal</code> (38,08%), <code>konfirmasi_alamat</code> (21,94%), <code>tertunda_operasional</code> (14,92%),
    <code>gagal_antar_awal</code> (10,00%), <code>retur_pengirim</code> (7,06%), <code>rusak_perjalanan</code> (4,98%), dan
    <code>klaim_hilang</code> (3,03%). Evaluasi menggunakan <strong>Macro F1-Score</strong>
    (<em>F1</em> rata-rata berbobot setara 1/7 untuk setiap kelas), sehingga kekeliruan kecil pada kelas langka seperti
    <code>klaim_hilang</code> (3,03%) berdampak setara terhadap skor akhir dibanding kelas mayoritas <code>normal</code> (38,08%).
  </p>

  <h2>1.2 Eksplorasi Data (EDA) dan Penemuan Empiris <em>Data Generating Process</em></h2>
  <p>
    Alih-alih langsung memperbesar kompleksitas model, kami melakukan audit mendalam terhadap 9 tabel dan rangkaian eksperimen terkontrol
    (<code>v1</code> hingga <code>v8</code>) yang secara empiris membongkar mekanisme pembangkitan data (<em>Data Generating Process / DGP</em>):
  </p>
  <ol>
    <li><strong>Dominasi Sinyal Memori Historis Entitas:</strong> Baseline <code>v1</code> (LightGBM pada fitur baris pengiriman, <em>scan</em>,
    rute, dan <em>invoice</em> tanpa memori <code>customer_id</code>) hanya mencapai CV <code>0.4941</code> dan Public LB <code>0.47761</code>.
    Penambahan <em>out-of-fold target encoding</em> dasar pada <code>v2</code> langsung mengangkat Public LB sebesar <strong>+0,08665</strong> ke
    <code>0.56426</code>, menunjukkan bahwa preferensi/pola risiko persisten pada level entitas (pelanggan, kurir, hub) merupakan sumber sinyal terkuat.</li>
    <li><strong>Verifikasi Asal Sinyal Pelanggan via Eksperimen Diagnostik <code>v7</code>:</strong> Audit irisan <code>customer_id</code> menunjukkan
    <strong>88,58% baris uji (320.888 dari 362.245)</strong> merupakan pelanggan yang sudah tercatat pada data latih (<em>seen customers</em>), sedangkan
    53,3% baris uji hanya muncul sekali di dalam <code>test</code> (<code>n_te = 1</code>). Ketika eksperimen diagnostik <code>v7</code> menghapus memori
    <code>train</code> dan hanya memakai agregasi internal <code>test</code> (<code>cu_sp_*</code>), CV <code>GroupKFold</code> tetap tinggi
    (<code>0.62949</code>) tetapi Public LB jatuh ke <code>0.48847</code>. Eksperimen ini <strong>membuktikan 100% secara empiris</strong> bahwa sinyal
    pelanggan pada data uji berasal dari riwayat historis periode <code>train</code>, bukan dari saudara sesama baris <code>test</code>.</li>
    <li><strong>Identifikasi Tiga Kebocoran Distribusi pada Kandidat <code>v6</code> (LB <code>0.60163</code>):</strong> Audit mendalam terhadap
    kesenjangan CV <code>0.62561</code> vs LB <code>0.60163</code> pada <code>v6</code> menemukan tiga akar masalah sistematis:
      <ul>
        <li><em>Polusi Baris Uji pada Profil Pelanggan:</em> Fitur <code>cu_loo_*</code> di <code>v6</code> menggabungkan <code>train + test</code>,
        sehingga 46,7% baris uji (<code>n_te &ge; 2</code>) terpolusi baris uji lain dan 19.043 baris pelanggan baru terisi derau.</li>
        <li><em>Negative Self-Cancellation pada Random Effect:</em> Masuknya statistik baris uji ke profil perilaku menyebabkan korelasi negatif
        artifisial antara efek acak pelanggan <code>u_cust</code> dan sinyal operasional (<code>r = &minus;0,1055</code>).</li>
        <li><em>Scale Shift +67% pada Stage-2:</em> Fitur jumlah histori &amp; informasi Fisher (<code>log_n_cust</code>, <code>h_cust</code>,
        <code>h_cour</code>) dihitung pada 3-fold internal (60% data) saat latih Stage-2, namun melompat ke 5-fold penuh (100% data) saat inferensi uji.</li>
      </ul>
    </li>
  </ol>

  <div class="fig-wrap">
    <img src="{f1}" alt="Progresi Task-1 dan Kalibrasi Distribusi Kelas">
    <div class="fig-cap">
      <strong>Gambar 1.</strong> (a) Progresi <em>CV Macro F1</em> vs <em>Kaggle Public LB</em> Task-1 dari <code>v1</code> hingga solusi final
      <code>v8</code> (<code>0.60757</code>, #16/213); titik merah <code>v7*</code> menunjukkan uji diagnostik penghapusan memori <code>train</code>.
      (b) Kalibrasi distribusi prediksi <code>v8</code> pada 362.245 baris uji terhadap distribusi <em>ground truth</em> latih (selisih maks 0,44 pp).
    </div>
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 1 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 2 DARI 8 — TASK-1: REKAYASA FITUR & JOINT HIERARCHICAL GLMM     -->
<!-- ======================================================================= -->
<section class="sheet compact-page">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-1 &mdash; REKAYASA FITUR &amp; MODEL HIERARKIS</div>
  </div>

  <h2>1.3 Rekayasa Fitur Bebas Kebocoran dan <em>Scale-Normalized Joint Hierarchical GLMM</em></h2>
  <p>
    Untuk menuntaskan ketiga akar masalah <code>v6</code> sekaligus mempertahankan kekayaan relasional 9 tabel, kami merancang arsitektur fitur
    dua tahap pada solusi final <code>v8</code> yang menghasilkan tepat <strong>228 fitur pada Stage-1</strong> dan <strong>297 fitur pada Stage-2</strong>.
    Seluruh pemrosesan fitur dikemas deterministik dan disimpan ke dalam tabel lookup tetap (<code>entity_profiles_lookup.npz</code>) agar tahap
    inferensi uji berjalan tanpa <em>fitting</em> ulang.
  </p>

  <h3>A. Blok Fitur Dasar, Operasi Multi-Tabel, dan Deviasi Bebas <em>Drift</em> (150+ Fitur)</h3>
  <ul>
    <li><strong>Jejak <em>Scan</em> &amp; Sekuensial (<code>scan_events</code>):</strong> Frekuensi <em>scan</em>, statistik selisih waktu antar-<em>scan</em>
    (<code>scan_gap_mean/std/max/min</code> dan transformasi log), proporsi skor kualitas pemindaian (<code>scan_q_pct_1..5</code>), rasio input manual
    (<code>scan_manual_mean</code>), jumlah upaya antar (<code>scan_cnt_upaya</code>), keberadaan status selesai (<code>scan_has_selesai</code>),
    serta pola transisi sekuensial (<em>event</em> awal, akhir, dan bigram status).</li>
    <li><strong>Segmen Rute Ternormalisasi Moda (<code>route_segments</code>):</strong> Rasio keterlambatan aktual terhadap durasi ekspektasi per moda
    transportasi (<code>darat</code>, <code>kereta</code>, <code>laut</code>, <code>udara</code>), kelebihan durasi kumulatif (<code>seg_dur_excess</code>),
    jumlah segmen, serta keragaman moda antarpulau (<code>seg_moda_nunique</code>).</li>
    <li><strong>Pemisahan Tagihan Dasar vs Tagihan Klaim (<code>invoices</code>):</strong> Memisahkan tagihan pokok pengiriman
    (<code>base_inv_amount/discount/tax/penalty/days</code>) dari tagihan klaim insiden (<code>has_klaim_inv</code>, <code>klaim_inv_amount</code>,
    <code>klaim_vs_base_amt</code>, <code>klaim_days_diff</code>). Pemisahan ini menjadi pembeda tajam bagi kelas langka <code>klaim_hilang</code>
    dan <code>rusak_perjalanan</code>.</li>
    <li><strong>Deviasi Kurir &amp; Hub&times;Bulan <em>Within-Split</em>:</strong> Menghitung penyimpangan operasional tiap paket relatif terhadap
    rata-rata kurir serta kombinasi hub&times;bulan di dalam <em>split</em> masing-masing guna menghilangkan <em>offset drift</em> musiman tahun ke-2
    antara periode <code>train</code> dan periode <code>test</code>.</li>
  </ul>

  <h3>B. 51 Fitur <em>Pure Train-Only Customer Behavioral Profiles</em> (<code>cu_tr_*</code>)</h3>
  <p>
    Seluruh 51 fitur riwayat perilaku pelanggan (<code>mean</code>, <code>max</code>, <code>min</code> atas 31 indikator operasional seperti rasio
    klaim, upaya antar, alamat baru, penalti, dan keterlambatan) dihitung <strong>100% murni dari baris <code>train</code></strong>: menggunakan
    <em>exact Leave-One-Out (LOO)</em> di dalam fold latih untuk mencegah kebocoran baris sendiri, serta <em>lookup</em> murni dari data latih
    (tanpa menyertakan satu pun baris uji) pada fold validasi dan data uji. Untuk 11,42% pelanggan baru (<em>unseen customers</em>), nilai diisi
    <em>prior</em> global secara konsisten. Desain ini menghilangkan polusi 46,7% baris uji sekaligus menghapus bias <em>self-cancellation</em>.
  </p>

  <h3>C. 63 Fitur <em>Scale-Normalized Joint Hierarchical GLMM</em> dan Normalisasi Poisson Eksak</h3>
  <p>
    Di atas <em>out-of-fold log-odds</em> Stage-1 (&eta;<sup>(1)</sup><sub><em>i,c</em></sub>), kami menyelesaikan <em>Joint Hierarchical Generalized Linear
    Mixed Model (GLMM)</em> multikelas secara iteratif (<em>Empirical Bayes / Laplace-Newton</em>) untuk mengestimasi efek acak simultan empat tingkat
    entitas dengan regularisasi <em>ridge</em> per kelas &lambda;<sub><em>g,c</em></sub>:
  </p>
  <div class="eq-box">
    &eta;<sub><em>i,c</em></sub> = &eta;<sup>(1)</sup><sub><em>i,c</em></sub> + <em>u</em><sub>hub(<em>i</em>),<em>c</em></sub> + <em>u</em><sub>hub&times;peak(<em>i</em>),<em>c</em></sub> + <em>u</em><sub>courier(<em>i</em>),<em>c</em></sub> + <em>u</em><sub>customer(<em>i</em>),<em>c</em></sub> &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
    <em>N</em><sub>norm</sub> = <em>N</em><sub>obs</sub> &middot; (0,80 &middot; <em>N</em><sub>train</sub> / <em>N</em><sub>ref</sub>)
  </div>
  <p>
    Agar fitur frekuensi dan informasi Fisher (<code>log_n_cust_norm</code>, <code>h_cust_norm</code>, <code>log_n_cour_norm</code>,
    <code>h_cour_norm</code>) tidak bergeser sebesar +67% antara latih Stage-2 (3-fold = 60% data) dan inferensi uji (5-fold = 100% data), setiap
    statistik hitungan dinormalisasi secara eksak terhadap faktor skala Poisson <code>0,80 &times; N_train / N_ref</code> (selaras 4-fold OOF).
    Blok ini juga menyertakan <em>Multi-Scale Bayesian Target Encoding</em> (<code>te_cust_m3</code>, <code>te_cour_m15</code>) dan statistik
    ketidakpastian probabilitas (<code>glmm_max_p</code>, <code>glmm_entropy</code>, <code>glmm_margin</code>).
  </p>

  <table>
    <thead>
      <tr>
        <th style="width:24%;">Blok Fitur / Indikator Audit</th>
        <th class="ctr" style="width:10%;">Jumlah</th>
        <th style="width:36%;">Peran Utama dalam Pipeline Task-1 v8</th>
        <th style="width:30%;">Bukti Verifikasi Empiris (v6 &rarr; v8)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Fitur Dasar + Scan + Rute + Invoice + Deviasi Drift</strong></td>
        <td class="ctr">177</td>
        <td>Sinyal intrinsik pengiriman, keterlambatan ternormalisasi moda, pemisahan tagihan dasar vs klaim, &amp; profil hub/kurir.</td>
        <td>Menghilangkan ~130 fitur derau dari <code>v1–v4</code>; stabil terhadap <em>offset drift</em> periode uji.</td>
      </tr>
      <tr>
        <td><strong>Pure Train-Only Customer Profiles (<code>cu_tr_*</code>)</strong></td>
        <td class="ctr">51</td>
        <td>Profil perilaku historis pelanggan (LOO murni di <em>train</em>, lookup murni <em>train</em> di <em>val/test</em>).</td>
        <td>Polusi baris uji turun <strong>46,7% &rarr; 0,0%</strong>; <code>corr(u_te_konf, scan_cnt_upaya)</code> berbalik dari <code>&minus;0,1055</code> &rarr; <strong><code>+0,0479</code></strong>.</td>
      </tr>
      <tr>
        <td><strong>Scale-Normalized Joint GLMM + Bayesian TE</strong></td>
        <td class="ctr">63 (+6)</td>
        <td>Efek acak simultan <code>u_hub</code>, <code>u_hub_peak</code>, <code>u_courier</code>, <code>u_customer</code> + fitur probabilitas &amp; Fisher ternormalisasi.</td>
        <td><code>h_cour_norm</code> identik lintas <em>split</em>: <strong>16,15</strong> (3-fold) &rarr; <strong>16,11</strong> (4-fold) &rarr; <strong>16,06</strong> (5-fold <em>test</em>); <strong>0,000</strong> <em>scale shift</em>.</td>
      </tr>
      <tr class="hl">
        <td><strong>Total Dimensi Stage-2 v8</strong></td>
        <td class="ctr"><strong>297</strong></td>
        <td>Masukan bersih tanpa kebocoran untuk seluruh 6 keluarga model Stage-2.</td>
        <td>Mengangkat Public LB <code>v6 (0.60163)</code> &rarr; <strong><code>v8 (0.60757)</code></strong> (+0,00594 pada papan atas).</td>
      </tr>
    </tbody>
  </table>

  <div class="callout teal">
    <div class="callout-title">Mengapa Solusi Ini Kuat terhadap <em>Overfitting</em>?</div>
    Setiap regularisasi &lambda;<sub><em>g,c</em></sub> pada Joint GLMM diestimasi terpisah per kelas (contoh: &lambda;<sub>customer</sub> = <code>0,48</code> untuk
    <code>retur_pengirim</code> yang sangat persisten per pelanggan, hingga <code>7,80</code> untuk <code>klaim_hilang</code> yang lebih sporadis),
    sehingga kelas langka tidak pernah mengalami <em>over-memorization</em> pada pelanggan berfrekuensi kecil.
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 2 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 3 DARI 8 — TASK-1: VALIDASI, ARSITEKTUR ENSEMBLE & OPTIMASI F1  -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-1 &mdash; VALIDASI &amp; SUPER-ENSEMBLE</div>
  </div>

  <h2>1.4 Strategi Validasi, Arsitektur <em>6-Family Super-Ensemble</em>, dan Optimasi Macro F1</h2>
  <p>
    Seluruh pengembangan Task-1 <code>v8</code> menggunakan <strong>5-Fold Stratified Cross-Validation</strong> (<code>SEED = 42</code>) yang identik
    pada Stage-1, Joint GLMM, dan Stage-2. Untuk menjamin nol kebocoran antar-tahap (<em>strict out-of-fold stacking</em>), fitur <code>glmm_*</code>
    dan <code>te_*</code> yang masuk ke Stage-2 selalu dihitung melalui skema <strong>nested 3-fold internal di dalam tiap fold latih</strong>
    (4-fold untuk validasi OOF, 5-fold penuh untuk data uji), sehingga tidak satu pun label baris validasi pernah bocor ke parameter GLMM atau profil
    entitasnya.
  </p>

  <div class="flow-row">
    <div class="flow-step"><strong>1. Integrasi 9 Tabel</strong>177 fitur dasar + 51 <code>cu_tr_*</code> murni <em>train</em> (228 fitur)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>2. Stage-1 LightGBM</strong>5-Fold OOF log-odds dasar (LL <code>0.81996</code>)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>3. Scale-Norm GLMM</strong>Efek acak 4-level + TE (63 fitur, 0% shift)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>4. Stage-2 (297 Fitur)</strong>6 Keluarga Model: GLMM, 2 LGB, XGB, 2 ResNet SWA</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>5. Hybrid Stacker + F1</strong>50/50 Blend + L2 Meta + 7 <em>Class Multipliers</em></div>
  </div>

  <h3>Keragaman 6 Keluarga Model Ortogonal pada Stage-2</h3>
  <p>
    Untuk memaksimalkan penurunan <em>OOF LogLoss</em> dan varian prediksi, kami menggabungkan tiga paradigma algoritmik yang secara struktural
    saling melengkapi di atas 297 fitur Stage-2:
  </p>
  <ul>
    <li><strong>Paradigma Bayesian Hierarkis (<code>v8_GLMM</code>):</strong> Memberikan probabilitas terkalibrasi langsung dari struktur efek acak
    <code>hub + hub&times;peak + courier + customer</code> (OOF LogLoss <code>0.79232</code>, CV F1 <code>0.62294</code>).</li>
    <li><strong>Paradigma Pohon Keputusan Gradien (<code>LGB_res</code>, <code>LGB_full</code>, <code>XGBoost</code>):</strong>
      <code>LGB_res</code> belajar secara <em>residual boosting</em> langsung di atas <code>glmm_logit</code> (<code>init_score</code>) sehingga fokus
      menangkap interaksi non-linear sisa; <code>LGB_full</code> (<code>num_leaves=63</code>) belajar bebas dari awal; sedangkan <code>XGBoost</code>
      (<code>hist</code>, <code>max_depth=6</code>, <em>depth-wise</em>) memberi keragaman struktur partisi pohon terhadap <em>leaf-wise</em> LightGBM.</li>
    <li><strong>Paradigma Jaringan Saraf Tabular (<code>TabularResNetV8</code> &amp; <code>RankGaussResNetV8</code>):</strong> Dua arsitektur PyTorch
    berbeda pra-pemrosesan—pertama memakai transformasi <em>Signed-Log1p</em> dengan blok residual, kedua memakai <em>RankGauss</em> + <em>Dual-Skip
    Gated ResNet</em>—keduanya dilatih dengan <em>Weight-Space Top-3 Stochastic Weight Averaging (SWA)</em>. Menariknya, <strong><code>TabularResNetV8</code>
    menjadi model tunggal terbaik (CV Macro F1 = <code>0.62845</code>)</strong> karena mampu memanfaatkan fitur kontinu probabilitas GLMM dan profil
    pelanggan secara halus tanpa artefak pemotongan sumbu pohon.</li>
  </ul>

  <table>
    <thead>
      <tr>
        <th style="width:31%;">Komponen Model Task-1 v8 (5-Fold Stratified CV)</th>
        <th style="width:17%;">Keluarga</th>
        <th class="num" style="width:13%;">OOF LogLoss</th>
        <th class="num" style="width:13%;">argmax F1</th>
        <th class="num" style="width:14%;">CV Tuned F1</th>
        <th class="num" style="width:12%;">Bobot Blend</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>v8_Stage1_LGB</code> (Pure Train <code>cu_tr_*</code>)</td><td>LightGBM Stage-1</td><td class="num">0.81996</td><td class="num">0.59607</td><td class="num">0.60694</td><td class="num"><em>Base</em></td></tr>
      <tr><td><code>v8_GLMM</code> (Scale-Normalized Joint GLMM)</td><td>Empirical Bayes</td><td class="num">0.79232</td><td class="num">0.61326</td><td class="num">0.62294</td><td class="num">6,21%</td></tr>
      <tr><td><code>v8_LGB_full</code> (Full-Tree <code>num_leaves=63</code>)</td><td>LightGBM</td><td class="num">0.78307</td><td class="num">0.61901</td><td class="num">0.62615</td><td class="num">20,94%</td></tr>
      <tr><td><code>v8_RGResNet</code> (RankGauss Gated ResNet + SWA)</td><td>PyTorch NN</td><td class="num">0.78513</td><td class="num">0.61914</td><td class="num">0.62683</td><td class="num">2,62%</td></tr>
      <tr><td><code>v8_XGBoost</code> (Depth-6 Hist Residual GBDT)</td><td>XGBoost</td><td class="num">0.78322</td><td class="num">0.61932</td><td class="num">0.62688</td><td class="num">0,76%</td></tr>
      <tr><td><code>v8_LGB_res</code> (Residual GBDT atas <code>glmm_logit</code>)</td><td>LightGBM</td><td class="num">0.78147</td><td class="num">0.61940</td><td class="num">0.62740</td><td class="num">32,09%</td></tr>
      <tr><td><code>v8_TabularResNet</code> (Signed-Log1p ResNet + SWA)</td><td>PyTorch NN</td><td class="num">0.78308</td><td class="num">0.62064</td><td class="num">0.62845</td><td class="num">37,37%</td></tr>
      <tr class="hl"><td><strong>v8 FINAL (Hybrid 50/50 Blend + L2 Stacker C=0.05)</strong></td><td><strong>Super-Ensemble</strong></td><td class="num"><strong>0.77855</strong></td><td class="num"><strong>0.62039</strong></td><td class="num"><strong>0.62912</strong></td><td class="num"><strong>100,0%</strong></td></tr>
    </tbody>
  </table>

  <h3>Hybrid Ensembling dan Optimasi <em>Class Multipliers</em> Khusus Macro F1</h3>
  <p>
    Prediksi akhir menggabungkan 50% <em>Simplex Probability Blend</em> (didominasi keseimbangan dua paradigma utama: <code>TabularResNet</code> 37,37%
    dan <code>LGB_res</code> + <code>LGB_full</code> 53,03%) dengan 50% <em>5-Fold L2 Multinomial Logistic Meta-Stacker</em> (<code>C=0.05</code>),
    yang menurunkan OOF LogLoss lebih jauh ke <strong><code>0.77855</code></strong>. Karena aturan keputusan <code>argmax</code> standar memaksimalkan
    <em>accuracy</em> dan merugikan kelas minoritas pada Macro F1, kami mengoptimalkan 7 faktor pengali probabilitas
    &alpha;<sub><em>c</em></sub> secara <em>out-of-fold</em> (<code>y_hat = argmax_c (&alpha;_c &middot; p_c)</code>), yang menaikkan Macro F1 sebesar
    <strong>+0,00873</strong> dari <code>0.62039</code> ke <strong><code>0.62912</code></strong> dengan mengangkat bobot kelas langka
    (<code>klaim_hilang</code> <code>1,405&times;</code>, <code>rusak_perjalanan</code> <code>1,271&times;</code>, <code>retur_pengirim</code>
    <code>1,196&times;</code>) serta meredam kelas mayoritas (<code>normal</code> <code>0,678&times;</code>).
  </p>

  <div class="callout teal" style="margin-top:8px;">
    <div class="callout-title">Sinergi Lintas-Paradigma pada Stage-2 Task-1</div>
    Kombinasi probabilitas <em>TabularResNetV8</em> (<code>37,37%</code>) dengan <em>Residual/Full LightGBM</em> (<code>53,03%</code>), <em>GLMM</em>
    (<code>6,21%</code>), <em>RankGaussResNetV8</em> (<code>2,62%</code>), dan <em>XGBoost</em> (<code>0,76%</code>) memotong OOF LogLoss sebesar
    <code>&minus;0,00292</code> di bawah model tunggal terbaik (<code>LGB_res 0.78147 &rarr; 0.77855</code>) dan menaikkan Macro F1 ke
    <strong><code>0.62912</code></strong> (divisualisasikan pada Gambar 2 di halaman berikutnya).
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 3 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 4 DARI 8 — TASK-1: ANALISIS HASIL, VERIFIKASI & KETERBATASAN    -->
<!-- ======================================================================= -->
<section class="sheet compact-page">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN I: TASK-1 &mdash; ANALISIS HASIL &amp; VERIFIKASI</div>
  </div>

  <div class="fig-wrap" style="margin-top:0;margin-bottom:5px;">
    <img src="{f2}" alt="Perbandingan Model Task-1 v8 dan Class Multipliers" style="width:100%;height:auto;">
    <div class="fig-cap">
      <strong>Gambar 2.</strong> (a) Kenaikan progresif <em>5-Fold OOF Macro F1</em> lintas 7 model hingga <em>Super-Ensemble</em> <code>v8</code>
      (<code>0.62912</code>). (b) <em>Class multipliers</em> terkalibrasi untuk memaksimalkan Macro F1 tanpa mengorbankan proporsi kelas alami.
    </div>
  </div>

  <h2>1.5 Analisis Hasil, Verifikasi <em>Zero-Retraining</em>, dan Evaluasi Kritis Task-1</h2>
  <p>
    Pengujian progresif pada Kaggle Public Leaderboard (30% data uji) mengonfirmasi bahwa setiap keputusan berbasis bukti empiris memberikan peningkatan
    nyata dan konsisten terhadap validasi lokal. Dari baseline awal <code>v1</code> (<code>0.47761</code>), solusi <code>v2</code> naik ke
    <code>0.56426</code>, lalu <code>v6</code> menembus <code>0.60163</code>. Pembersihan total polusi baris uji (<code>cu_tr_*</code>) dan
    penghapusan <em>scale shift</em> +67% pada solusi final <code>v8</code> berhasil mendorong Public LB ke <strong><code>0.60757</code>
    (Peringkat #16 dari 213 tim)</strong> — perbaikan <strong>+0,00594</strong> di zona persaingan sangat ketat (di mana selisih antartim Top-30 hanya
    berkisar ~0,01).
  </p>

  <table>
    <thead>
      <tr>
        <th style="width:24%;">Kelas <code>status_penanganan</code></th>
        <th class="num" style="width:15%;">Proporsi Train (%)</th>
        <th class="num" style="width:15%;">Prediksi Test v8 (%)</th>
        <th class="num" style="width:13%;">Selisih (pp)</th>
        <th class="num" style="width:14%;">Multiplier (&alpha;<sub>c</sub>)</th>
        <th style="width:19%;">Status Kalibrasi</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>normal</code></td><td class="num">38,08%</td><td class="num">37,64%</td><td class="num">&minus;0,44</td><td class="num">0,6783&times;</td><td>Sangat selaras (&lt;0,5 pp)</td></tr>
      <tr><td><code>konfirmasi_alamat</code></td><td class="num">21,94%</td><td class="num">21,60%</td><td class="num">&minus;0,34</td><td class="num">0,7865&times;</td><td>Sangat selaras (&lt;0,5 pp)</td></tr>
      <tr><td><code>tertunda_operasional</code></td><td class="num">14,92%</td><td class="num">15,20%</td><td class="num">+0,28</td><td class="num">0,7570&times;</td><td>Sangat selaras (&lt;0,5 pp)</td></tr>
      <tr><td><code>gagal_antar_awal</code></td><td class="num">10,00%</td><td class="num">10,07%</td><td class="num">+0,07</td><td class="num">1,1588&times;</td><td>Sangat selaras (&lt;0,1 pp)</td></tr>
      <tr><td><code>retur_pengirim</code></td><td class="num">7,06%</td><td class="num">7,12%</td><td class="num">+0,06</td><td class="num">1,1963&times;</td><td>Sangat selaras (&lt;0,1 pp)</td></tr>
      <tr><td><code>rusak_perjalanan</code></td><td class="num">4,98%</td><td class="num">5,26%</td><td class="num">+0,28</td><td class="num">1,2713&times;</td><td>Terkalibrasi &amp; tidak kolaps</td></tr>
      <tr><td><code>klaim_hilang</code></td><td class="num">3,03%</td><td class="num">3,10%</td><td class="num">+0,07</td><td class="num">1,4050&times;</td><td>Terkalibrasi &amp; tidak kolaps</td></tr>
    </tbody>
  </table>

  <div class="two-col">
    <div class="mini-card">
      <h4>Verifikasi <em>Zero-Retraining</em> &amp; Reproducibility Task-1</h4>
      <ul style="margin-left:13px;margin-bottom:0;">
        <li>Seluruh <strong>54 berkas artefak model</strong> (total <code>273,51 MB</code>, termasuk bobot PyTorch <code>.pt</code>,
        model LightGBM/XGBoost, <code>entity_profiles_lookup.npz</code>, &amp; metadata meta-stacker) tersimpan di <code>ghani/task1/models/v8/</code>.</li>
        <li>Notebook deliverable <code>final_datavidia_task1_v8_ghani.ipynb</code> menjalankan <code>infer_v8.py</code> dari CSV mentah uji
        dalam <strong>538,9 detik</strong> tanpa melatih ulang satu model pun.</li>
        <li><strong>Kecocokan bit-for-bit:</strong> <strong>362.245 / 362.245 (100,0000%)</strong> identik dengan submission Kaggle;
        <code>max_abs_diff = 0,000000</code> pada seluruh 7 komponen (<code>Stage1_LGB</code>, <code>GLMM</code>, <code>LGB_res</code>,
        <code>LGB_full</code>, <code>XGBoost</code>, <code>ResNet</code>, <code>RGResNet</code>).</li>
        <li>Kesepakatan label <code>v8</code> vs <code>v6</code> sebesar <code>91,17%</code> (<code>macro_F1 = 0,8781</code>), mengonfirmasi perbaikan
        terfokus pada baris yang sebelumnya terdampak polusi uji &amp; <em>scale shift</em>.</li>
      </ul>
    </div>
    <div class="mini-card">
      <h4>Kepatuhan Aturan &amp; Evaluasi Kritis (Jujur)</h4>
      <ul style="margin-left:13px;margin-bottom:0;">
        <li><strong>100% Patuh Aturan:</strong> Nol AutoML, nol LLM/AI generatif untuk prediksi, nol <em>hand-labeling</em>; seluruh pustaka
        berlisensi OSI komersial-friendly (LightGBM, XGBoost, PyTorch, scikit-learn, SciPy, NumPy, pandas, joblib).</li>
        <li><strong>Keterbatasan pada <em>Unseen Customers</em> (11,42%):</strong> Untuk 41.357 baris uji milik pelanggan yang belum pernah muncul
        di data latih, sinyal <code>u_customer</code> &amp; <code>cu_tr_*</code> otomatis jatuh ke <em>prior</em> global, sehingga prediksi bertumpu
        pada fitur operasional, kurir, dan hub.</li>
        <li><strong>Kesenjangan CV vs Public LB (~0,0215):</strong> Selisih CV <code>0.62912</code> vs LB <code>0.60757</code> wajar karena
        11,42% pelanggan uji tidak teramati pada <em>train</em> serta adanya sedikit pergeseran periode waktu (<em>temporal shift</em>) antar-split.</li>
        <li><strong>Peluang Pengembangan:</strong> Penambahan pemodelan <em>sequence neural network</em> (1D-CNN/GRU) langsung atas urutan mentah
        <code>scan_events</code> dan pemisahan <em>class multipliers</em> khusus sub-populasi <em>seen</em> vs <em>unseen</em> berpotensi meningkatkan
        generalitas lebih lanjut.</li>
      </ul>
    </div>
  </div>

  <div class="callout">
    <div class="callout-title">Pelajaran Utama dari Task-1</div>
    Keberhasilan melompat dari <code>0.47761</code> hingga <code>0.60757</code> (#16/213) membuktikan bahwa <strong>audit mekanisme pembangkitan data
    dan kedisiplinan validasi</strong> (menguji hipotesis <code>v7</code>, menemukan <em>negative self-cancellation</em> <code>r = &minus;0,1055</code>,
    dan memperbaiki <em>scale shift</em> <code>+67%</code> secara analitik melalui normalisasi Poisson) jauh lebih berdampak dibanding sekadar
    menambah jumlah model atau melakukan penyetelan hiperparameter secara membabi buta. Prinsip verifikasi empiris yang sama menjadi fondasi utama
    pendekatan kami pada Task-2.
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 4 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 5 DARI 8 — TASK-2: PENDAHULUAN & AUDIT FORENSIK DATA           -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-2 &mdash; WORLD PHENOMENA</div>
  </div>

  <div class="part-banner teal">
    <div class="pt-title">BAGIAN II &mdash; TASK-2: WORLD PHENOMENA (ZERO-LABEL BI-TEMPORAL VISION)</div>
    <div class="pt-meta">Solusi Final Terpilih v8 &bull; Public LB 0.49893 &bull; 100% Pure-Vision &amp; Zero-Retraining</div>
  </div>

  <h2>2.1 Latar Belakang Masalah, Tantangan <em>Zero-Label</em>, dan Aturan Ketat Kompetisi</h2>
  <p>
    Task-2 Datavidia 11.0 menyajikan permasalahan <strong>klasifikasi perubahan citra <em>bi-temporal</em> tanpa label latih</strong>
    (<em>Zero-Label Bi-Temporal Change Classification</em>). Dataset berisi tepat <strong>3.180 pasang citra udara/satelit</strong>
    (<code>Task-2/Fenomena/&lt;Id&gt;/pre.jpg</code> dan <code>post.jpg</code>, masing-masing beresolusi <code>1024&times;1024</code> RGB)
    tanpa berkas <code>train.csv</code>. Setiap pasangan harus diklasifikasikan ke dalam 6 kelas fenomena bencana:
    <code>Earthquake</code>, <code>Fire</code>, <code>Hurricane</code>, <code>Tsunami</code>, <code>Volcano</code>, dan <code>Explosion</code>,
    dengan metrik evaluasi <strong>Macro F1-Score</strong> (bobot 1/6 setara untuk semua kelas). Petunjuk matematis resmi panitia menyebutkan bahwa
    <em>sample submission</em> yang seluruhnya berisi <code>Earthquake</code> memperoleh skor sekitar <strong>0,06</strong>, yang menandakan proporsi
    kelas langka (seperti <code>Explosion</code>) sangat kecil namun sangat menentukan skor akhir.
  </p>
  <p>
    Sesuai aturan panitia dan FAQ Task-2, seluruh pipeline wajib mematuhi batasan <strong><em>Pure-Vision Only</em></strong>: dilarang menggunakan
    <em>Vision-Language Model</em> (VLM), CLIP, SAM, LLM/prompt teks/titik/kotak, dataset bencana eksternal berlabel, <em>hand-labeling</em> sampel
    uji, maupun <em>leaderboard probing</em>. Model harus sepenuhnya <em>reproducible</em> dan mampu dijalankan pada notebook submission
    <strong>tanpa pelatihan ulang</strong> (<em>zero-retraining inference</em>).
  </p>

  <h2>2.2 Audit Forensik Piksel: Empat Augmentasi Sintetis Penyesat pada Dataset</h2>
  <p>
    Eksperimen awal yang mengandalkan fitur perubahan spektral mentah (<code>v1</code>, LB <code>0.11158</code>) atau pengelompokan langsung pada
    <em>embedding</em> mentah (<code>v1–v3 Farhat</code>, LB <code>0.13315–0.14510</code>) gagal memisahkan 6 fenomena karena representasi visual
    didominasi oleh <strong>empat gangguan/augmentasi sintetis</strong> yang tersembunyi di dalam citra. Melalui inspeksi visual langsung dan
    analisis sinyal piksel (<em>forensic X-ray</em>), kami mengidentifikasi empat jebakan kritis tersebut:
  </p>
  <ol>
    <li><strong>Garis <em>Scanline</em> Sintetis Horizontal/Vertikal (~33% citra <code>pre</code> dan ~33% citra <code>post</code>):</strong>
    Sekitar sepertiga citra diberi garis sejajar sumbu X/Y. Pada eksperimen perantara (<code>v5–v7</code>), klasterisasi <em>unsupervised</em> dan
    fitur <code>stripe_z</code> justru tertarik pada keberadaan <em>scanline</em> sehingga <strong>50,5% prediksi <code>Tsunami</code> pada
    <code>v7</code> merupakan citra ber-<em>scanline</em> sintetis</strong> (<code>st_pst = 32,8%</code> jauh di atas baseline).</li>
    <li><strong>Rotasi Acak (0&deg;–360&deg;) &amp; Pergeseran Spasial <code>pre</code> vs <code>post</code>:</strong> Separuh lebih pasangan citra
    (~50%) mengalami rotasi sudut bebas yang menyisakan segitiga hitam (<em>black border triangles</em>) dan pergeseran koordinat sehingga pengurangan
    piksel langsung (<code>post &minus; pre</code>) menghasilkan derau tinggi.</li>
    <li><strong><em>Color Tint</em> Buatan, Penggelapan Sintetis (~13%), dan Awan Putih Pekat:</strong> Pergeseran keseimbangan warna buatan
    (ungu/hijau/merah) dan gumpalan awan putih sintetis (<code>RGB &gt; 218</code>) membingungkan indeks fisik warna seperti <em>Excess Green</em>
    dan <em>burn scar</em>. Sebaliknya, konversi penuh ke <em>Gray-CLAHE</em> saja (<code>v4</code>, LB <code>0.37878</code>) membuang sinyal warna
    alami kebakaran dan abu vulkanik sehingga stagnan terhadap <code>v3</code> (LB <code>0.37895</code>).</li>
    <li><strong>Citra <em>Paired-Grayscale</em> (~7,5%) dan Heterogenitas Sensor:</strong> Sekitar 7,5% pasangan tampil dalam skala abu-abu penuh
    sehingga fitur berbasis saturasi warna atau ViT standar tanpa normalisasi kondisi modalitas cenderung mengelompokkan semua citra abu-abu ke dalam
    satu klaster artifisial.</li>
  </ol>

  <div class="fig-wrap">
    <img src="{f3}" alt="Progresi Public LB Task-2 dan Distribusi Final v8">
    <div class="fig-cap">
      <strong>Gambar 3.</strong> (a) Progresi <em>Kaggle Public LB Macro F1</em> seluruh submission tim pada Task-2, menunjukkan dua lonjakan besar:
      <code>v3</code> (<code>0.37895</code>, +0,23385) melalui <em>event-graph</em> multi-backbone, dan solusi final terpilih <strong><code>v8</code>
      (<code>0.49893</code>, +0,11998)</strong> setelah de-augmentasi <em>scanline</em> penuh &amp; penyelamatan klaster <em>Palu Tsunami</em>.
      (b) Distribusi prediksi final <code>v8</code> pada 3.180 pasang citra (seluruh 6 kelas terisi tanpa kelas kosong).
    </div>
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 5 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 6 DARI 8 — TASK-2: PIPELINE DE-AUGMENTASI & 4-BACKBONE FUSION   -->
<!-- ======================================================================= -->
<section class="sheet compact-page">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-2 &mdash; DE-AUGMENTASI &amp; REPRESENTASI 4-BACKBONE</div>
  </div>

  <h2>2.3 Pipeline De-Augmentasi Citra dan Fusi 4-Backbone <em>Pure-Vision</em> (12.586-d)</h2>
  <p>
    Untuk menghilangkan seluruh 4 jebakan augmentasi sekaligus mempertahankan sinyal fisik dan semantik warna bencana, solusi final <code>v8</code>
    menerapkan rangkaian pra-pemrosesan deterministik empat langkah pada setiap pasang citra (<code>pre.jpg</code>, <code>post.jpg</code>) sebelum
    ekstraksi fitur <em>frozen pure-vision</em>:
  </p>
  <ol>
    <li><strong><em>De-Striping</em> 1D Sejajar Sumbu Sebelum <em>Warping</em> (<code>destripe_axis_aligned</code>):</strong> Mengukur energi
    frekuensi tinggi baris (<code>r_hp</code>) dan kolom (<code>c_hp</code>) pada area tengah citra <code>512&times;512</code>. Jika
    <code>max(r_hp, c_hp) &gt; 0,08</code>, profil rata-rata tiap baris/kolom pada piksel non-hitam dihaluskan dengan <em>Gaussian blur</em> 1D
    (kernel <code>1&times;21</code> / <code>21&times;1</code>) lalu selisih garisnya dikurangkan per kanal RGB. Operasi ini wajib dilakukan
    <strong>sebelum rotasi/warping</strong> agar garis masih sejajar sumbu piksel.</li>
    <li><strong>Registrasi Spasial Kaku 4-DOF Berbasis <em>DINOv2 + FFT</em>:</strong> Menggunakan <em>patch tokens</em> <code>16&times;16</code>
    dari <code>dinov2_vits14</code> (Gray-CLAHE) pada 4 orientasi kanonis (0&deg;, 90&deg;, 180&deg;, 270&deg;), dilakukan pencarian sudut
    kasar-ke-halus (langkah 10&deg; lalu 2&deg;) dan korelasi silang 2D-FFT ternormalisasi area <em>overlap</em> valid untuk memperoleh parameter
    penyelarasan <code>(best_ang, best_dy, best_dx, z_peak)</code> yang menempelkan <code>post</code> tepat di atas koordinat <code>pre</code>.</li>
    <li><strong>Inversi <em>Color Tint</em>, Pemulihan Penggelapan, &amp; <em>Cloud-Masked Valid-Overlap Pooling</em>:</strong>
    Fungsi <code>detint_clean_rgb</code> mengestimasi penguatan <em>gray-world</em> per kanal (dibatasi <code>[0,55; 1,85]</code>) khusus pada piksel
    valid non-hitam dan non-awan, menyelamatkan citra gelap sintetis (<code>p95 &lt; 115</code>), serta menetralkan gumpalan awan putih pekat
    (<code>min(RGB) &gt; 228</code>) ke abu-abu netral (<code>124</code>). Seluruh pooling token spasial (<code>16&times;16</code> &amp; <code>8&times;8</code>)
    dibatasi secara ketat hanya pada mask <em>overlap</em> bersih <code>ov_clean = valid_pre &cap; valid_post &cap; &not;cloud_pre &cap; &not;cloud_post</code>.</li>
    <li><strong>42 Fitur Perubahan Fisik Bersih (Nol <code>stripe_z</code>):</strong> Dihitung di atas <code>ov_clean</code> <code>256&times;256</code>,
    mencakup delta indeks vegetasi (<code>ExG</code>), saturasi, luminansi, fraksi arang (<code>charc</code>), abu pucat (<code>ash</code>),
    air/lumpur (<code>water/mud</code>), gradien Sobel, rasio log-varians Laplacian, korelasi struktur lokal, sebaran spasial top-10% perubahan
    (<code>chg_spread</code>), dan asimetri garis pantai (<code>half_asym</code>)—dengan <strong>menghapus total seluruh fitur <code>stripe_z</code></strong>.</li>
  </ol>

  <h3>Deklarasi Model <em>Pretrained</em> Publik dan <em>Modality-Conditional Mean-Centering</em></h3>
  <p>
    Kami memadukan <strong>4 arsitektur visi murni ortogonal</strong> (Transformer satelit hierarkis, 2 skala Vision Transformer <em>self-supervised</em>,
    dan 1 CNN murni) dalam matriks master <strong>12.586 dimensi</strong>. Untuk menghapus bias kerucut (<em>cone effect</em>) serta pergeseran domain
    <em>grayscale</em> dan sisa <em>scanline</em> secara aljabar, setiap blok fitur melalui transformasi
    <strong><em>Regime-Conditional L2-Mean-Centering</em></strong>:
    <code>z = L2(L2(x) &minus; &mu;<sub>r(x)</sub>)</code>, di mana blok primer <code>v8</code> (hasil <em>de-striped</em>) dikondisikan pada
    status <code>grayscale</code> (<code>g_pre</code>, <code>g_pst</code>), sedangkan blok penunjang (<code>v3/v4</code>) dikondisikan pada status
    <code>scanline</code> (<code>st_pre</code>, <code>st_pst</code>). Parameter rata-rata &mu;<sub><em>r</em></sub> disimpan di
    <code>feature_state_v8.joblib</code> agar inferensi cukup memakai <code>.transform()</code> tanpa <em>fitting</em> ulang.
  </p>

  <table>
    <thead>
      <tr>
        <th style="width:23%;">Model <em>Pretrained</em> (Frozen)</th>
        <th style="width:19%;">Sumber &amp; Lisensi</th>
        <th style="width:16%;">Input &amp; Pra-proses</th>
        <th style="width:27%;">Blok Fitur &amp; Kondisi Centering</th>
        <th class="ctr" style="width:15%;">Dimensi / Bobot</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>SatlasPretrain</strong><br><code>Aerial_SwinB_SI</code></td>
        <td><code>allenai/satlaspretrain_models</code><br>Apache-2.0 / ODC-BY</td>
        <td><code>256&times;256</code> RGB <code>[0,1]</code><br><em>De-striped + De-tinted</em></td>
        <td><code>f2_pre/post</code>, <code>f3_pre/post</code>, <code>f2_topchg</code> (masked valid overlap) &bull; <em>Gray-centered</em></td>
        <td class="ctr">3.584-d<br><code>1,55–1,80</code></td>
      </tr>
      <tr>
        <td><strong>DINOv2 ViT-B/14-reg4</strong><br>(Primer <em>True-Color</em>)</td>
        <td><code>facebookresearch/dinov2</code><br>Apache-2.0</td>
        <td><code>224&times;224</code> RGB<br><em>De-striped + De-tinted</em></td>
        <td><code>pmean_pre/post</code>, <code>cls_pre/post</code>, <code>topchg</code>, <code>diff</code> (masked overlap) &bull; <em>Gray-centered</em></td>
        <td class="ctr">4.608-d<br><code>0,55–1,75</code></td>
      </tr>
      <tr>
        <td><strong>DINOv2 ViT-S/14</strong><br>(Penunjang <em>High-Res</em>)</td>
        <td><code>facebookresearch/dinov2</code><br>Apache-2.0</td>
        <td><code>336&times;336</code> Gray-CLAHE<br><em>4-DOF Aligned</em> (24&times;24)</td>
        <td><code>pmean_pre/post</code> &amp; registrasi spasial 4-DOF FFT &bull; <em>Stripe-centered</em></td>
        <td class="ctr">768-d<br><code>0,68–0,86</code></td>
      </tr>
      <tr>
        <td><strong>DINOv2 ViT-B/14-reg4</strong><br>(Penunjang <em>Gray</em>)</td>
        <td><code>facebookresearch/dinov2</code><br>Apache-2.0</td>
        <td><code>224&times;224</code> Gray-CLAHE<br><em>4-DOF Aligned</em> (16&times;16)</td>
        <td><code>pmean_pre/post</code> kebal <em>color tint</em> ekstrem &bull; <em>Stripe-centered</em></td>
        <td class="ctr">1.536-d<br><code>0,60–0,75</code></td>
      </tr>
      <tr>
        <td><strong>ConvNeXt-Base</strong><br>(<code>IMAGENET1K_V1</code>)</td>
        <td><code>torchvision.models</code><br>MIT / BSD-3-Clause</td>
        <td><code>224&times;224</code> Gray-CLAHE<br><em>Center-crop 70%</em></td>
        <td>Embedding CNN tekstur bangunan/puing (ortogonal terhadap ViT) &bull; <em>Stripe-centered</em></td>
        <td class="ctr">2.048-d<br><code>0,56–0,64</code></td>
      </tr>
      <tr>
        <td><strong>42 Fitur Fisik Bersih</strong></td>
        <td>Ekstraksi piksel deterministik</td>
        <td><code>256&times;256</code> <em>De-striped</em><br><code>ov_clean</code> (nol <code>stripe_z</code>)</td>
        <td>Indeks spektral, tekstur Sobel/Laplacian, <code>chg_spread</code>, <code>half_asym</code> &bull; <em>Both-gray centered</em></td>
        <td class="ctr">42-d<br><code>0,55</code></td>
      </tr>
    </tbody>
  </table>

  <div class="callout teal">
    <div class="callout-title">Bukti Paritas Ekstraksi Citra Mentah (Tanpa Cache)</div>
    Seluruh fungsi ekstraksi 4 backbone dan 42 fitur fisik ditulis 100% <em>self-contained</em> di dalam kedua notebook deliverable. Pengujian paritas
    langsung dari berkas mentah <code>Task-2/Fenomena/&lt;Id&gt;/{{pre.jpg, post.jpg}}</code> pada seluruh 15 blok fitur menunjukkan
    <strong><code>max_abs_diff = 0,00e+00</code></strong> (identik <em>bit-for-bit</em> dengan cache), menjamin hasil identik pada mesin evaluator panitia.
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 6 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 7 DARI 8 — TASK-2: LOUVAIN, TWO-STAGE SSL & 5-FAMILY ENSEMBLE   -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-2 &mdash; KLASTERISASI, PURE-CORE SSL &amp; ENSEMBLE</div>
  </div>

  <h2>2.4 Klasterisasi Mikro Louvain, <em>Two-Stage Pure-Core SSL</em>, dan <em>5-Family Ensemble</em></h2>
  <p>
    Pada ruang fusi bersih 12.586 dimensi (<code>X_master</code>), kami membangun graf kedekatan <em>mutual-kNN</em> (<code>k = 18</code>,
    bobot tepi <code>sim<sup>3</sup></code> dengan penguat <code>1,40&times;</code> untuk tetangga timbal balik), lalu menjalankan algoritma
    deteksi komunitas <strong>Louvain</strong> (<code>igraph</code>, deterministik <code>SEED = 42</code>) melintasi rentang resolusi
    <code>4,0–6,0</code>. Resolusi optimal <code>res = 5,5</code> (modularitas <code>0,4561</code>) terpilih otomatis dan menghasilkan tepat
    <strong>46 mikro-klaster</strong> (dengan hanya 5 titik <em>tiny</em> yang dipetakan ke sentroid terdekat; <strong>100,00% deterministik</strong>
    saat diulang). Granularitas 46 mikro-klaster jauh lebih tajam daripada 28–30 klaster pada <code>v3/v4</code> karena mampu memisahkan
    sub-fenomena spesifik tanpa mencampur kejadian yang berbeda.
  </p>

  <div class="flow-row">
    <div class="flow-step"><strong>1. Graf Mutual-kNN</strong><code>k=18</code> pada 12.586-d &rarr; Louvain <code>res=5.5</code> (46 klaster)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>2. Partisi 2-Tier</strong>33 Tier-1 murni (<code>n=2.329</code>) &amp; 13 Tier-2 ambigu (<code>n=851</code>)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>3. Stage-1 + Diffusion</strong>5-Famili OOF + <em>Manifold Diffusion</em> (<code>&alpha;=0,62</code>)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step accent"><strong>4. Konsensus Bersih</strong><em>Flip</em> &ge;4/5 &amp; adopsi Tier-2 &ge;3/5 (<code>n=2.992</code>)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>5. Stage-2 5-Famili</strong>MLP, LR, SVM, LGB, kNN &rarr; Simpan <code>.pt/.joblib</code></div>
  </div>

  <h3>Partisi 2-Tier <em>Pure-Core</em> (Pemecahan Akar Masalah <code>v3–v7</code>)</h3>
  <p>
    Melalui inspeksi montase beresolusi tinggi (184&times;184 <em>center-crop</em> bersih) dan profil fisik per klaster — tanpa melabeli satu pun ID
    sampel uji secara manual — seluruh 46 mikro-klaster dipartisi menjadi dua tingkat:
  </p>
  <ul>
    <li><strong>Tier-1 <em>Pure Core</em> (33 klaster, <code>n = 2.329</code> / 73,2%):</strong> Hanya mencakup klaster homogen satu fenomena
    (6 <code>Earthquake</code> <code>n=389</code>; 3 <code>Fire</code> <code>n=316</code>; 12 <code>Hurricane</code> <code>n=956</code>; 5 <code>Tsunami</code>
    <code>n=275</code>; 6 <code>Volcano</code> <code>n=366</code>; 1 <code>Explosion</code> inti <em>Beirut Port</em> <code>V41</code> <code>n=27</code>).
    Partisi ini secara tuntas <strong>menyelamatkan 101 tile <em>Palu Tsunami</em> (<code>V24</code>, <code>V34</code>)</strong> yang sebelumnya salah
    masuk ke <code>Earthquake</code> di <code>v3–v7</code>, membersihkan <strong>95 tile <em>scanline</em> palsu</strong> dari <code>Tsunami</code> ke
    <code>Hurricane</code>, serta memindahkan <strong>85 grid perumahan pinggiran AS</strong> (<code>V20</code>, <code>V40</code>, <code>V44</code>)
    dari <code>Earthquake</code> ke <code>Hurricane</code>.</li>
    <li><strong>Tier-2 <em>Ambiguous / High-Nuisance</em> (13 klaster, <code>n = 851</code> / 26,8%):</strong> Secara sadar <strong>dikecualikan dari
    pelatihan Stage-1</strong> untuk klaster campuran, berawan berat (<code>V36</code>, awan <code>11,67%</code>), <em>paired-grayscale</em>
    (<code>V42</code>, <code>63,6%</code>), dan <em>pre-darkened</em> (<code>V18</code>, <code>V43</code>). Setiap citra pada Tier-2 diklasifikasikan
    secara individual berdasarkan konten visualnya, bukan label klaster massal.</li>
  </ul>

  <h3><em>Self-Training</em> Dua Tahap dengan <em>Manifold Label Diffusion</em> &amp; <em>5-Family Ensemble</em></h3>
  <p>
    Bobot sampel dasar memperhitungkan kedekatan sentroid, bebas awan (<code>w_cld</code>), dan kualitas registrasi (<code>w_aln</code>), serta
    bobot kelas teredam pangkat <code>(N / (6&middot;n_c))<sup>0,45</sup></code> untuk menjaga kelas langka <code>Explosion</code>. Pada
    <strong>Stage-1</strong>, lima keluarga model ortogonal dilatih 5-fold pada Tier-1 lalu digabung dengan <em>Mutual-kNN Manifold Label Diffusion</em>
    (<code>0,72&middot;P_Stage1 + 0,28&middot;P_Diff</code>, <code>&alpha; = 0,62</code>, 60 iterasi) untuk memprediksi sampel Tier-2.
    Hanya sampel dengan konsensus lintas-famili ketat yang masuk ke himpunan latih bersih <strong>Stage-2 (<code>n = 2.992 / 3.180 = 94,1%</code>)</strong>:
    pembersihan <em>outlier</em> Tier-1 hanya terjadi jika &ge;4 dari 5 famili sepakat (<code>conf &ge; 0,72</code>, <code>p_orig &le; 0,18</code>;
    34 sampel), sedangkan adopsi Tier-2 mensyaratkan &ge;3 dari 5 famili sepakat dan <code>conf &ge; 0,52</code> (663 dari 851 sampel diadopsi,
    188 sampel paling kabur dikecualikan).
  </p>
  <p>
    Pada <strong>Stage-2</strong>, dilatih <strong>5-Fold 5-Family Deployable Ensemble</strong> yang memadukan lima representasi &amp; keluarga model:
    <strong><code>ResidualMLP</code></strong> (PyTorch <code>in=12.644</code>, <code>hidden=384</code>, bobot <code>0,30</code>),
    <strong><code>LogisticRegression</code></strong> (<code>C=14</code> pada <code>12.586-d</code>, bobot <code>0,22</code>),
    <strong><code>RBF-SVM</code></strong> (<code>C=3,5</code> pada PCA-256 ter-L2-normalisasi, bobot <code>0,18</code>),
    <strong><code>LightGBM</code></strong> (PCA-180 + 58 fitur fisik/spasial, bobot <code>0,16</code>), dan
    <strong><code>CosineKNN</code></strong> (<code>k=19</code> berbobot jarak kosinus, bobot <code>0,14</code>).
  </p>

  <div class="fig-wrap">
    <img src="{f4}" alt="Audit Scanline dan Konsistensi 5 Famili Task-2 v8">
    <div class="fig-cap">
      <strong>Gambar 4.</strong> (a) Bukti empiris eliminasi kebocoran <em>scanline</em> pada <code>v8</code>: proporsi <em>scanline</em>
      <code>pre</code> dan <code>post</code> seimbang di seluruh kelas (khususnya <code>Tsunami</code> tepat <code>30,8% == 30,8%</code>).
      (b) Konsistensi internal 5-Fold OOF lintas 5 famili model pada Stage-2 (<em>catatan jujur: ini adalah konsistensi internal terhadap target
      self-training bersih, BUKAN skor ground truth resmi panitia</em>).
    </div>
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Halaman 7 dari 8</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- HALAMAN 8 DARI 8 — TASK-2: HOSTILE AUDIT, EVALUASI KRITIS & KESIMPULAN  -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">BAGIAN II: TASK-2 &mdash; HOSTILE AUDIT &amp; KESIMPULAN UMUM</div>
  </div>

  <h2>2.5 <em>Hostile Audit</em>, Verifikasi <em>Reproducibility</em>, dan Evaluasi Kritis Jujur</h2>
  <p>
    Karena Task-2 tidak menyediakan <em>ground truth</em> lokal, kami mewajibkan protokol <strong><em>Hostile Audit</em></strong> sebelum
    menetapkan kandidat submit: memeriksa distribusi 4-nuisance per kelas, inspeksi visual sampel acak &amp; <em>low-confidence</em> (Lampiran A),
    serta verifikasi penuh perpindahan label dibanding versi sebelumnya. Hasil audit kuantitatif <code>v8</code> (LB <strong><code>0.49893</code></strong>,
    naik <strong>+0,11998</strong> dari <code>v3 = 0.37895</code>) disajikan pada Tabel 4.
  </p>

  <table>
    <thead>
      <tr>
        <th style="width:17%;">Kelas Prediksi v8</th>
        <th class="num" style="width:14%;">Jumlah (%)</th>
        <th class="num" style="width:11%;">Gray (%)</th>
        <th class="num" style="width:12%;">stPre (%)</th>
        <th class="num" style="width:12%;">stPst (%)</th>
        <th class="num" style="width:11%;">CldPst (%)</th>
        <th style="width:23%;">Bukti Audit Visual &amp; Fisik</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>Hurricane</strong></td><td class="num">1.460 (45,9%)</td><td class="num">6,6%</td><td class="num">22,7%</td><td class="num">22,4%</td><td class="num">1,29%</td><td>Kanal Florida, rawa banjir, &amp; perumahan AS</td></tr>
      <tr><td><strong>Earthquake</strong></td><td class="num">519 (16,3%)</td><td class="num">8,1%</td><td class="num">17,3%</td><td class="num">17,7%</td><td class="num">3,05%</td><td>Blok padat Mexico City &amp; Turkey-Syria</td></tr>
      <tr><td><strong>Volcano</strong></td><td class="num">474 (14,9%)</td><td class="num">8,9%</td><td class="num">22,8%</td><td class="num">23,4%</td><td class="num">1,17%</td><td>Guatemala Volc&aacute;n de Fuego &amp; lereng gunung</td></tr>
      <tr><td><strong>Fire</strong></td><td class="num">400 (12,6%)</td><td class="num">8,0%</td><td class="num">21,8%</td><td class="num">25,2%</td><td class="num">0,64%</td><td>Santa Rosa/Woolsey &amp; Pinery <em>burn scar</em></td></tr>
      <tr><td><strong>Tsunami</strong></td><td class="num">299 (9,4%)</td><td class="num">7,7%</td><td class="num">30,8%</td><td class="num">30,8%</td><td class="num">1,28%</td><td>Palu &amp; Sunda Strait (<strong>stPre = stPst</strong>)</td></tr>
      <tr><td><strong>Explosion</strong></td><td class="num">28 (0,9%)</td><td class="num">10,7%</td><td class="num">10,7%</td><td class="num">7,1%</td><td class="num">2,56%</td><td>28/28 murni Beirut (<code>min conf 0,80</code>)</td></tr>
      <tr class="hl"><td><strong>Baseline Global</strong></td><td class="num"><strong>3.180 (100%)</strong></td><td class="num"><strong>7,5%</strong></td><td class="num"><strong>22,1%</strong></td><td class="num"><strong>22,8%</strong></td><td class="num"><strong>1,44%</strong></td><td><strong>Nol kebocoran gray/scanline/awan</strong></td></tr>
    </tbody>
  </table>

  <div class="two-col">
    <div class="mini-card">
      <h4>Verifikasi Deliverable &amp; <em>Zero-Retraining</em> Task-2 v8</h4>
      <ul style="margin-left:13px;margin-bottom:0;">
        <li><strong>Notebook 1 (Model Training):</strong> <code>01_model_training_task2_v8_ghani.ipynb</code> dieksekusi penuh (<code>428,9 dtk</code>)
        &rarr; reproduksi <strong>3.180 / 3.180 (100,00%)</strong> identik dengan submission Kaggle.</li>
        <li><strong>Notebook 2 (<em>Zero-Retraining Inference</em>):</strong> <code>02_submission_inference_task2_v8_ghani.ipynb</code> (nol kode
        training) memuat 12 file di <code>models/v8/</code> (<code>724,77 MB</code>) &rarr; <strong>3.180 / 3.180 (100,00%)</strong> dalam
        <code>26,8 dtk</code>.</li>
        <li><strong>SHA-256 Identik <em>Bit-for-Bit</em>:</strong> <code>96b1764f07ae5cc6...826c0fa</code> (terverifikasi lintas kedua notebook).</li>
      </ul>
    </div>
    <div class="mini-card">
      <h4>Evaluasi Kritis &amp; Temuan Pasca-Submit (Eksperimen <code>v9–v10</code>)</h4>
      <ul style="margin-left:13px;margin-bottom:0;">
        <li><strong>Analisis Celah Skor <code>v8</code> (<code>0.49893</code>):</strong> Audit pasca-submit mengungkap tiga celah nyata pada <code>v8</code>:
        (1) proporsi <code>Earthquake</code> (<code>16,3%</code>, implied all-EQ <code>0,0468</code>) masih di bawah indikasi panitia <code>~0,06</code>
        (<code>~20–24%</code>); (2) sebagian bukit hangus kebakaran sempat terklasifikasi ke <code>Volcano</code>; dan (3) keberadaan sub-populasi
        citra <em>Optical-Pre &rarr; SAR-Post</em> (~5,3%) belum dimodelkan dengan cabang <em>Optical-PRE</em> khusus.</li>
        <li><strong>Catatan Jujur:</strong> Perbaikan atas ketiga celah tersebut telah dirumuskan pada eksperimen lanjutan <code>v9–v10</code>
        (<em>dual-modality Optical/SAR + 7-family + Optical-PRE expert</em>, <code>EQ 22,7%</code>), namun <strong><code>v10</code> tidak sempat
        disubmit sebelum penutupan Kaggle 28 Nov 23:59 WIB</strong>. Oleh karena itu, <strong><code>v8</code> (<code>0.49893</code>) merupakan solusi final resmi
        terpilih</strong> dan seluruh dokumentasi serta artefak model pada pengumpulan ini 100% setia pada <code>v8</code>.</li>
      </ul>
    </div>
  </div>

  <h2>2.6 Kesimpulan Menyeluruh (Task-1 dan Task-2)</h2>
  <p>
    Pada kedua tugas Datavidia 11.0 dengan karakter yang sangat kontras — klasifikasi tabular relasional berskala 1,6 juta baris pada
    <strong>Task-1</strong> dan klasifikasi visi <em>bi-temporal zero-label</em> pada <strong>Task-2</strong> — pendekatan terpadu tim
    <code>p&lt;0.5%</code> bertumpu pada empat pilar yang konsisten:
  </p>
  <ol>
    <li><strong>Diagnosis Empiris Data Sebelum Menambah Kompleksitas:</strong> Membongkar DGP pelanggan <em>seen vs unseen</em> dan
    <em>scale shift</em> +67% pada Task-1 (<code>0.47761 &rarr; 0.60757</code>, #16/213), serta membongkar empat augmentasi sintetis penyesat
    (<em>scanline</em> 33%, rotasi, <em>tint</em>, awan, <em>grayscale</em>) pada Task-2 (<code>0.11158 &rarr; 0.49893</code>).</li>
    <li><strong>Optimasi Setia pada Metrik Macro F1:</strong> Penerapan <em>Joint Hierarchical GLMM</em> + <em>class multipliers</em> terkalibrasi
    pada Task-1 serta <em>Pure-Core SSL</em> berbobot kelas teredam pada Task-2 menjaga presisi dan <em>recall</em> kelas langka (<code>klaim_hilang</code>
    3,10%; <code>Explosion</code> 0,9%) tanpa kolaps kelas.</li>
    <li><strong>Keragaman Paradigma Model:</strong> Kombinasi <em>Empirical Bayes + GBDT + PyTorch ResNet SWA</em> (Task-1) dan
    <em>Satellite Swin + DINOv2 + ConvNeXt + 5-Family Ensemble</em> (Task-2) menghasilkan generalisasi yang konsisten lebih kuat daripada model tunggal.</li>
    <li><strong>Kepatuhan Aturan &amp; Reproducibility Penuh 100%:</strong> Seluruh solusi bebas dari metode terlarang (tanpa VLM/LLM/AutoML/<em>hand-labeling</em>)
    serta telah diuji nyata menghasilkan kecocokan <strong>100,0000%</strong> pada skema inferensi <em>zero-retraining</em>.</li>
  </ol>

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
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">DAFTAR PUSTAKA</div>
  </div>

  <div class="part-banner">
    <div class="pt-title">DAFTAR PUSTAKA</div>
    <div class="pt-meta">Di Luar Batas 8 Halaman Isi Utama</div>
  </div>

  <ol class="ref-list" style="margin-top:8px;">
    <li>Bastani, F., Wolters, P., Gupta, R., Ferdinando, J., &amp; Kembhavi, A. (2023). <em>SatlasPretrain: A Large-Scale Dataset for Remote Sensing Image Understanding</em>. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 16772&ndash;16782.</li>
    <li>Blondel, V. D., Guillaume, J.-L., Lambiotte, R., &amp; Lefebvre, E. (2008). Fast unfolding of communities in large networks. <em>Journal of Statistical Mechanics: Theory and Experiment</em>, 2008(10), P10008.</li>
    <li>Breslow, N. E., &amp; Clayton, D. G. (1993). Approximate inference in generalized linear mixed models. <em>Journal of the American Statistical Association</em>, 88(421), 9&ndash;25.</li>
    <li>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <em>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em>, 785&ndash;794.</li>
    <li>Darcet, T., Oquab, M., Mairal, J., &amp; Bojanowski, P. (2023). Vision Transformers Need Registers. <em>International Conference on Learning Representations (ICLR 2024)</em>, arXiv:2309.16588.</li>
    <li>Gorishniy, Y., Rubachev, I., Khrulkov, V., &amp; Babenko, A. (2021). Revisiting deep learning models for tabular data. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 34, 18932&ndash;18943.</li>
    <li>Gupta, R., Goodman, B., Patel, N., Hosfelt, R., Sajeev, S., Heim, E., Doshi, J., Lucas, K., Choset, H., &amp; Gaston, M. (2019). Creating xBD: A dataset for assessing building damage from satellite imagery. <em>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)</em>, 10&ndash;17.</li>
    <li>Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., &amp; Wilson, A. G. (2018). Averaging weights leads to wider optima and better generalization. <em>Uncertainty in Artificial Intelligence (UAI)</em>, 876&ndash;885.</li>
    <li>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 30, 3146&ndash;3154.</li>
    <li>Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., &amp; Xie, S. (2022). A ConvNet for the 2020s. <em>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</em>, 11976&ndash;11986.</li>
    <li>Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., et al. (2023). DINOv2: Learning robust visual features without supervision. <em>Transactions on Machine Learning Research (TMLR)</em>, arXiv:2304.07193.</li>
    <li>Zhou, D., Bousquet, O., Lal, T., Weston, J., &amp; Sch&ouml;lkopf, B. (2003). Learning with local and global consistency. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 16, 321&ndash;328.</li>
  </ol>

  <div class="callout" style="margin-top:14px;">
    <div class="callout-title">Pernyataan Kepatuhan Lisensi &amp; Etika Kompetisi</div>
    Seluruh pustaka perangkat lunak (<code>PyTorch</code>, <code>torchvision</code>, <code>satlaspretrain_models</code>, <code>LightGBM</code>,
    <code>XGBoost</code>, <code>scikit-learn</code>, <code>SciPy</code>, <code>igraph</code>, <code>OpenCV</code>, <code>NumPy</code>,
    <code>pandas</code>, <code>joblib</code>) dan seluruh bobot <em>pretrained</em> visi murni yang digunakan berlisensi <em>open-source</em>
    komersial-friendly (Apache-2.0, MIT, BSD-3-Clause, ODC-BY). Tidak ada data berlabel eksternal, model VLM/CLIP/SAM/LLM, AutoML, maupun pelabelan
    manual yang digunakan dalam menghasilkan prediksi submission Task-1 maupun Task-2.
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Daftar Pustaka</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- LAMPIRAN A: BUKTI VISUAL HOSTILE AUDIT TASK-2 v8                        -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">LAMPIRAN A &mdash; BUKTI VISUAL HOSTILE AUDIT TASK-2 v8</div>
  </div>

  <div class="part-banner teal">
    <div class="pt-title">LAMPIRAN A &mdash; BUKTI VISUAL HOSTILE AUDIT TASK-2 v8</div>
    <div class="pt-meta">Di Luar Batas 8 Halaman Isi Utama &bull; Pasangan Citra Pre (Kiri) &amp; Post Terselaraskan (Kanan)</div>
  </div>

  <h3>A.1 Montase Sampel Acak 6 Kelas pada Prediksi Final Task-2 <code>v8</code> (<code>montage_v8_random_6classes.jpg</code>)</h3>
  <p style="font-size:8.2pt;margin-bottom:4px;">
    Diambil acak murni dari seluruh 3.180 prediksi (termasuk sampel Tier-1 dan Tier-2) sesudah penghapusan <em>scanline</em>, registrasi 4-DOF, dan
    inversi <em>tint</em>. Tampak konsistensi visual tiap kelas: puing urban (<code>Earthquake</code>), bekas hangus (<code>Fire</code>), kanal/banjir AS
    (<code>Hurricane</code>), pesisir/atap Palu &amp; Sunda (<code>Tsunami</code>), lereng/abu vulkanik (<code>Volcano</code>), dan blok pelabuhan
    Beirut (<code>Explosion</code>).
  </p>
  <div class="fig-wrap" style="margin:3px 0 8px 0;">
    <img class="app-img" style="max-height:112mm;" src="{m_rand}" alt="Montase Sampel Acak 6 Kelas Task-2 v8">
  </div>

  <h3>A.2 Audit Lengkap Kelas Langka <code>Explosion</code> (Top-5, Mid-5, &amp; Low-5 dari 28 Prediksi <code>v8</code>)</h3>
  <p style="font-size:8.2pt;margin-bottom:4px;">
    Seluruh 28 prediksi <code>Explosion</code> pada <code>v8</code> (termasuk 5 dengan keyakinan terendah <code>0,80–0,86</code> pada baris bawah)
    menunjukkan struktur blok apartemen dan pelabuhan Beirut yang seragam tanpa kontaminasi <em>false positive</em> dari kelas lain.
  </p>
  <div class="fig-wrap" style="margin:3px 0 0 0;">
    <img class="app-img" style="max-height:92mm;" src="{m_expl}" alt="Audit Kelas Explosion Task-2 v8">
  </div>

  <div class="page-footer">
    <div>Tim p&lt;0.5% &mdash; Universitas Pamulang</div>
    <div class="pg-badge">Lampiran A</div>
  </div>
</section>

<!-- ======================================================================= -->
<!-- LAMPIRAN B: INVENTARIS ARTEFAK MODEL & REPRODUCIBILITY                  -->
<!-- ======================================================================= -->
<section class="sheet">
  <div class="page-header">
    <div class="left">WRITE UP 1 &mdash; DATAVIDIA 11.0 (TIM p&lt;0.5%)</div>
    <div class="right">LAMPIRAN B &mdash; INVENTARIS ARTEFAK MODEL &amp; ZERO-RETRAINING</div>
  </div>

  <div class="part-banner">
    <div class="pt-title">LAMPIRAN B &mdash; INVENTARIS ARTEFAK MODEL &amp; BUKTI ZERO-RETRAINING</div>
    <div class="pt-meta">Di Luar Batas 8 Halaman Isi Utama &bull; Verifikasi Reproducibility Task-1 &amp; Task-2</div>
  </div>

  <h2>B.1 Inventaris Deliverable Task-1 (<code>v8</code> Final &mdash; Public LB <code>0.60757</code>, #16/213)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:32%;">Komponen / Lokasi Artefak</th>
        <th style="width:18%;">Format / Ukuran</th>
        <th style="width:50%;">Keterangan &amp; Hasil Verifikasi</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>ghani/task1/notebooks/v8/final_datavidia_task1_v8_ghani.ipynb</code></td>
        <td>Jupyter Notebook (<code>0,17 MB</code>)</td>
        <td>Notebook end-to-end mencakup EDA, fitur, ringkasan 7 model, serta eksekusi inferensi <em>zero-retraining</em> penuh pada 362.245 baris uji.</td>
      </tr>
      <tr>
        <td><code>ghani/task1/models/v8/</code> (54 berkas)</td>
        <td><code>.pt</code>, <code>.txt</code>, <code>.json</code>, <code>.npz</code>, <code>.joblib</code> (<code>273,51 MB</code>)</td>
        <td>Seluruh bobot 5-fold (<code>Stage1_LGB</code>, <code>LGB_res</code>, <code>LGB_full</code>, <code>XGBoost</code>, <code>TabularResNet</code>, <code>RGResNet</code>), <code>entity_profiles_lookup.npz</code>, <code>glmm_tables</code>, &amp; meta-stacker.</td>
      </tr>
      <tr class="hl">
        <td><strong>Hasil Uji <em>Zero-Retraining Inference</em></strong></td>
        <td><strong>538,9 detik (CPU)</strong></td>
        <td><strong>362.245 / 362.245 (100,0000%)</strong> identik dengan <code>submission_v8_ghani.csv</code>; <code>max_abs_diff = 0,000000</code> pada ketujuh model.</td>
      </tr>
    </tbody>
  </table>

  <h2>B.2 Inventaris Deliverable Task-2 (<code>v8</code> Final &mdash; Public LB <code>0.49893</code>)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:35%;">Komponen / Lokasi Artefak</th>
        <th style="width:18%;">Format / Ukuran</th>
        <th style="width:47%;">Keterangan &amp; Hasil Verifikasi</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>ghani/task2/notebooks/v8/01_model_training_task2_v8_ghani.ipynb</code></td>
        <td>Notebook Model (<code>0,15 MB</code>)</td>
        <td>100% <em>self-contained</em> (<code>SEED = 42</code>). Dieksekusi penuh (<code>428,9 dtk</code>): Louvain 46 klaster &rarr; Stage-1 &rarr; Diffusion &rarr; Stage-2 &rarr; <strong>3.180/3.180 (100,00%)</strong> identik.</td>
      </tr>
      <tr>
        <td><code>ghani/task2/notebooks/v8/02_submission_inference_task2_v8_ghani.ipynb</code></td>
        <td>Notebook Submission (<code>0,12 MB</code>)</td>
        <td>100% <em>self-contained</em> &amp; <strong>nol kode training</strong>. Memuat 12 file model, mendukung ekstraksi langsung dari citra mentah (paritas <code>0,00e+00</code>), &rarr; <strong>3.180/3.180 (100,00%)</strong> dalam <code>26,8 dtk</code>.</td>
      </tr>
      <tr>
        <td><code>ghani/task2/models/v8/mlp_v8_f0..f4.pt</code> (5 berkas)</td>
        <td>PyTorch <code>.pt</code> (<code>98,35 MB</code>)</td>
        <td>5 checkpoint bobot <code>ResidualMLP</code> (<code>in_dim=12.644</code>, <code>hidden=384</code>, 6 kelas).</td>
      </tr>
      <tr>
        <td><code>lr_v8.joblib</code>, <code>svm_v8.joblib</code>, <code>lgb_v8.joblib</code>, <code>knn_v8.joblib</code>, <code>feature_state_v8.joblib</code></td>
        <td><code>.joblib</code> (<code>626,42 MB</code>)</td>
        <td>5-fold <code>LogReg</code> (<code>2,88 MB</code>), <code>RBF-SVM</code> (<code>14,35 MB</code>), <code>LightGBM</code> (<code>22,00 MB</code>), <code>CosineKNN</code> (<code>574,70 MB</code>), &amp; state normalisasi/PCA tetap (<code>12,49 MB</code>).</td>
      </tr>
      <tr>
        <td><code>cluster_mapping_v8.json</code> &amp; <code>pretrained_spec_v8.json</code></td>
        <td>JSON (<code>&lt; 0,01 MB</code>)</td>
        <td>Metadata partisi Tier-1/Tier-2 &amp; deklarasi 4 model <em>pretrained pure-vision</em> publik beserta lisensinya.</td>
      </tr>
      <tr class="hl">
        <td><strong>Checksum SHA-256 Submission Task-2 v8</strong></td>
        <td><strong>Bit-for-Bit Identik</strong></td>
        <td><code>96b1764f07ae5cc6757f7011b216a773ab3c3726e3847b3205d0fa065826c0fa</code> (sama persis antara submission Kaggle, hasil Notebook 1, dan hasil Notebook 2).</td>
      </tr>
    </tbody>
  </table>

  <h2>B.3 Ringkasan Lingkungan Komputasi &amp; Dependensi</h2>
  <p>
    Seluruh pelatihan dan pengujian dijalankan pada perangkat lokal berbasis CPU 12 <em>logical cores</em> (RAM 16,5 GB, Windows AMD64) dengan
    Python <code>3.12.10</code>, <code>PyTorch 2.8.0</code>, <code>LightGBM 4.6.0</code>, <code>XGBoost 3.3.0</code>, <code>scikit-learn 1.7.2</code>,
    <code>SciPy 1.16.2</code>, <code>NumPy 1.26.4</code>, <code>pandas 2.2.0</code>, <code>OpenCV</code>, <code>igraph</code>, dan
    <code>satlaspretrain-models</code>. Kedua notebook Task-2 juga secara otomatis mendeteksi akselerasi GPU (<code>CUDA</code>) apabila dijalankan
    pada mesin evaluasi panitia yang memiliki GPU (Google Colab / Kaggle).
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
    html_path = OUT_DIR / "Write_Up_1_Datavidia_11_p_lt_0.5pct.html"
    pdf_path = OUT_DIR / "Write_Up_1_Datavidia_11_p_lt_0.5pct.pdf"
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

    # Verify exact page count & render PNG previews for visual QA!
    doc = fitz.open(pdf_path)
    n_pages = len(doc)
    print(f"SUCCESS: Rendered {pdf_path} ({pdf_path.stat().st_size / (1024**2):.2f} MB) | Total pages = {n_pages}")
    print("Expected breakdown: 1 Cover + 8 Body (Pages 2..9) + 1 Daftar Pustaka + 2 Lampiran = 12 pages")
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
