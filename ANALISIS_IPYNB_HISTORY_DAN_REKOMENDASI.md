# Analisis Seluruh File `.ipynb` di Folder `history/` & Saran Penyusunan Notebook untuk Proyek PACD 2026

Dokumen ini menganalisis seluruh **24 file `.ipynb`** (`22` unik + `2` duplikat identik) milik angkatan tahun sebelumnya di folder `history/`, membedah pola penyusunan *notebook*, jumlah serta variasi model, alur pemrosesan/pelatihan/evaluasi, dan hasil eksperimennya. Pada bagian paling bawah, disusun **rekomendasi struktur `.ipynb` yang dirancang khusus untuk kasus proyek Mangrove Anda** (`Buah`, `Daun`/`Daun_Original`, `Kematangan` × `DINOv3-ConvNeXt`, `ConvNeXt From Scratch`, `Next-ViT-Small`) agar seluruh grafik, tabel, dan bukti evaluasi yang dibutuhkan di laporan dapat dihasilkan otomatis dari satu sumber kebenaran (*single source of truth*).

---

## 1. Inventaris & Deduplikasi File `.ipynb` (`history/`)

Dataset benchmark yang digunakan pada hampir seluruh proyek `history/` terdiri atas **3 kelas citra nyamuk** (*Aedes aegypti*, *Aedes albopictus*, *Culex quinquefasciatus*) dengan folder terpisah `train` (**1.248** citra, 416/kelas) dan `test` (**312** citra, 104/kelas; total 1.560 citra), kecuali dua kasus khusus pada split data (*Mahabharata* 1.267 train / 313 test; *SAIA KECE MobileNetV3-Large* 1.248 train / 62 val / 250 test).

Dari **24 file `.ipynb`** di `history/`, terdapat **2 pasang duplikat identik (MD5 sama persis)** sehingga hanya ada **22 notebook unik**:

| Status | File 1 | File 2 (Identik MD5) | MD5 (8-char) |
| :--- | :--- | :--- | :---: |
| **Duplikat 1** | `AJA_Ensemble_TTA_VGG16_ResNet50_EfficientNetB7_PACD_Mosquito_Classification.ipynb` | `AJA_Ensemble_TTA_VGG16_ResNet50_EfficientNetB7_PACD_Mosquito_Classification (1).ipynb` | `2f798039` |
| **Duplikat 2** | `Project_PACD_Kelompok_CEFAR_VGG16_+_EfficientNet_+_ENEB_+_MResBlock.ipynb` | `Project_PACD_Kelompok_CEFAR_VGG16_+_EfficientNet_+_ENEB_+_MResBlock (1).ipynb` | `df8e602e` |

Sementara itu, ada **2 pasang versi berlanjut (MD5 berbeda)**:
1. **Kelompok AJA**: base `AJA_Ensemble...ipynb` (`54` cell, `2` PNG) → `(with_plot)AJA_Ensemble...ipynb` (`58` cell, `4` PNG; menambah grafik gabungan antar-model & histori ensemble).
2. **Kelompok 9**: `mosquito_ensemble.ipynb` (`56` cell, `0` PNG tersimpan) → `mosquito_ensemble_with_graphics.ipynb` (`65` cell, `5` PNG; menambah ekspor CSV & gambar `Gambar 3.1`–`3.5`).

---

## 2. Matriks Perbandingan Seluruh Notebook Unik (22 File)

| Kelompok / File | Sel (MD / Code) | PNG Out | Framework | Jml & Nama Model | Resolusi & Split | Strategi Training & Loss / Optimizer | Teknik Kunci & Ekspor | Hasil Val / Test |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kelompok AJA** (Base)<br>`AJA_Ensemble_...ipynb` | `54` (`31` / `23`) | `2` | TF / Keras | **3 model terpisah → Weighted Ensemble**: `VGG16`, `ResNet50`, `EfficientNetB7` | `380×380`, `B=8`<br>80:20 train/val (`999/249`), test `312` | 2-stage: `10 ep` head (`Adam 1e-3`) + `30 ep` FT last 100 layers (`AdamW CosineDecay lr=1e-5, wd=1e-6`) | Augmentasi on-the-fly (`Sequential`), Weighted Avg berdasar val acc + **TTA 10×**, save `ensemble_model.h5` | Val: VGG16 `97.59%`, ResNet50 `93.98%`, EffNetB7 `94.78%`<br>**Test Ensemble+TTA: `98.40%`** (Macro F1 `0.98`) |
| **Kelompok AJA** (Plot)<br>`(with_plot)AJA_...ipynb` | `58` (`32` / `26`) | `4` | TF / Keras | **3 model → Ensemble**: `VGG16`, `ResNet50`, `EfficientNetB7` | `380×380`, `B=8`<br>80:20 (`999/249`), test `312` | Sama (2-stage) | Tambahan `plot_all_models_together`, `plot_ensemble_history_with_numbers`, model Drive `397.52 MB` | Val: VGG16 `97.19%`, ResNet50 `93.98%`, EffNetB7 `94.78%`<br>**Test: `97.76%`** |
| **KATA KIFA BISMILLAH A**<br>`1.ResNet+VGG+MobileNet_0.97.ipynb` | `25` (`10` / `15`) | `8` | TF / Keras | **3 model → Soft Voting**: `ResNet50V2`, `VGG19`, `MobileNetV3Large` | `224×224`, `B=32`<br>80:20 (`999/249`), test `312` | 2-stage: `20 ep` head (`1e-4`) + `10 ep` FT top 40% (`BN frozen`, `1e-5`) | Equal Soft Voting, viewer citra salah klasifikasi | Ind. Test: `92.95%` / `95.51%` / `95.83%`<br>**Ensemble Test: `97.44%` (`304/312`)** |
| **KATA KIFA BISMILLAH A**<br>`2.EfficientNet_Acc_0.98.ipynb` | `30` (`13` / `17`) | `6` | TF / Keras (Kaggle) | **1 model**: `EfficientNetB3` | `300×300`, `B=16`<br>80:20 (`999/249`), test `312` | 2-stage: `20 ep` head (`1e-4`) + `25 ep` FT last 50 layers (`BN frozen`, `1e-5`), `LabelSmoothing=0.1` | **6× TTA**, ekspor `submission_nyamuk_FIX.csv` + percobaan ekspor TFJS (gagal konflik `pip`) | Val `98%`<br>**Test: `98%`** (Macro F1 `0.98`) |
| **Kelompok 7 SAIA KECE**<br>`Akurasi 92 - ... MobileNetV3 Large.ipynb` | `24` (`14` / `10`) | `2` | PyTorch (`torchvision`) | **1 model**: `MobileNetV3-Large` | `224×224`<br>Split non-standar: `1248` train / `62` val / `250` test | 2-stage: `6 ep` head (`1e-3`) + `12 ep` FT (`1e-4`), `StepLR` | Pipeline PyTorch ringkas, tanpa ekspor artefak terstruktur | Val `96.77%`<br>**Test (`n=250`): `92.00%`** (F1 `0.9227`) |
| **Kelompok 7 SAIA KECE**<br>`Akurasi 96 - ... ResNet152v2.ipynb` | `42` (`20` / `22`) | `3` | TF / Keras | **1 model**: `ResNet152V2` | `384×384`, `B=24`<br>80:20, test `312` | 2-stage: `10 ep` head (`AdamW 2e-4`) + `20 ep` FT last 60 layers (`1e-5`), `clipnorm=1.0` | Resolusi tinggi `384×384`, gradient clipping | **Test: `96.15%`** (Macro F1 `0.96`) |
| **Kelompok 7 SAIA KECE**<br>`Akurasi 96,47 - ... ResNet50.ipynb` | `51` (`25` / `26`) | `1` | TF / Keras | **1 model**: `ResNet50` | `224×224`, `B=32`<br>80:20, test `312` | 2-stage: `10 ep` head (`1e-3`, `L2=1e-4`) + `12 ep` FT last 20 layers (`5e-5`) | L2 regularization pada head | **Test: `96.47%`** (loss `0.1825`) |
| **Kelompok 7 SAIA KECE**<br>`Akurasi 98 - ... VGG19.ipynb` | `63` (`39` / `24`) | `4` | TF / Keras | **1 model** (utama laporan): `VGG19` | `224×224`, `B=16`<br>80:20, test `312` | 2-stage: `10 ep` head (`Adam`) + `10 ep` FT `unfreeze [15:]` (`1e-5`) | Markdown dokumentasi terstruktur sangat rapi (`39` sel markdown) | **Test: `97.76%` (`305/312`, dibulatkan `98%`)**, F1 `0.98` |
| **SKOM bulan 5**<br>`CoAtNet_Kelompok_SKOM_bulan_5.ipynb` | `12` (`0` / `12`) | `2` | PyTorch (`timm 0.9.2`) | **1 model** (CNN-Attention hybrid): `coatnet_1_rw_224` (`40.95M` param) | `224×224`, `B=16`, `SEED=123`<br>80:20 (`999/249`), test `312` | 2-stage: `10 ep` head (`1e-4`) + `10 ep` FT last ~200 params (`BN frozen`, `AdamW 3e-6`, `LS=0.1`) | **3-view TTA** (orig, HFlip, VFlip), simpan contoh prediksi benar & salah | Val: `86.35%` → `95.98%`<br>**Test: `96.15%`** (F1 `0.96`) |
| **Kelompok Mahabharata**<br>`ConvNextTiny_Kelompok Mahabharata.ipynb` | `29` (`14` / `15`) | `4` | TF / Keras | **1 model**: `ConvNeXtTiny` | `384×384`, `B=16`<br>`1014` train / `253` val / `313` test | 2-stage: `15 ep` head (`AdamW 1e-3, LS=0.1`) + `50 ep` FT `[50:]` (`CosineDecay 1e-5`) | Resolusi `384×384` + garis vertikal transisi FT di grafik | Val terbaik `95.26%`<br>**Test (`n=313`): `94.57%`** (F1 `0.95`) |
| **Kelompok RUBY**<br>`DenseNet121_mosquito.ipynb` | `16` (`0` / `16`) | `4` | PyTorch (`torchvision`) | **1 model**: `DenseNet121` | `224×224`, `B=32`<br>80:20, test `312` | End-to-end **Differential LR**: backbone `1e-4`, head `1e-3`, maks `25 ep` (stop ep `16`) | Plot kurva LR + tabel TP/TN/FP/FN per kelas (ada error `FileNotFoundError` tak terpakai di sel 3) | Val `96.80%`<br>**Test: `93.59%`** (Macro F1 `0.9360`) |
| **Garuda P. Purba**<br>`Garuda_EfficientNEtB0.ipynb` | `64` (`0` / `64`) | `10` | TF / Keras (CPU lokal) | **1 model custom**: `EfficientNetB0` + `spatial_attention_module` | `224×224`, `B=16` (CPU `1328.6s`)<br>80:20, test `312` | Custom `focal_loss(gamma=2.0, alpha=0.25)` + custom `OneCycleScheduler(1e-5→8e-4→1e-6)`, partial unfreeze (`block6/7/top_conv`), stop ep `9` (best ep `5`) | **6 Grad-CAM overlays**, diagnostik Generalization Gap (`GOOD FIT`), statistik piksel raw vs preprocessed | **Test: `92.31%`** (Macro F1 `0.9227`) |
| **GRANTLICIOUS dan kita amcoy**<br>`PACD_Competition.ipynb` | `20` (`1` / `19`) | `5` | TF / Keras | **1 model**: `EfficientNetB3` | `300×300`, `B=32`<br>80:20, test `312` | **4-Phase manual** dalam 1 notebook: Phase 1a (`5 ep`) → 1b (`5 ep`) → Phase 2 (`10 ep` top 50%, `1e-5`) → Phase 3 (`20 ep`, `1e-6` → `93%`) → Phase 4 aug moderat (`25 ep`, `5e-6`) | Fungsi `delete_desktop_ini`, analisis resolusi min/max/avg per kelas | **Test: `97%`** (`96.79%`, `302/312`) |
| **Kelompok NaRaNiy**<br>`Percobaan VGG + MobileNet(Lebih Rapi).ipynb` | `30` (`11` / `19`) | `2` | TF / Keras | **1 model Hybrid Dual-Backbone**: Concat(`VGG16 [15:]` + frozen `MobileNetV2`) | `224×224`<br>**90:10** train/val (`1124/124`), test `312` | Fine-tuning langsung `15 ep` (`Adam 5e-5`) | Penggabungan fitur 2 arsitektur dalam 1 graf model (bukan voting) | **Test: `98.72%`** (Macro F1 `0.9872`, loss `0.0386`) |
| **Kelompok 6 CEFAR**<br>`Project_PACD_Kelompok_CEFAR...ipynb` | `45` (`25` / `20`) | `5` | TF / Keras | **1 model Hybrid Kustom**: `EfficientNetB0` + `VGG16` + `dual_eneb_block` + `2× mres_block` | `224×224`<br>80:20, test `312` | 2-stage: `30 ep` head (`1e-3`) + `30 ep` FT top 40% (`5e-5`, best val ep `48`) | Blok residual multi-skala kustom (`3×3` + `5×5`), widget uji `files.upload()` eksternal | Val `97.59%`<br>**Test: `98.72%` (`308/312`, F1 `0.99`)** |
| **Kelompok 11**<br>`Source Code Kelompok 11.ipynb` | `58` (`17` / `41`) | `6` | PyTorch (`timm`) | **1 model**: `efficientnet_b3` | `299×299`, `B=16`<br>**85:15** stratified (`1060/188`), test `312` | `Albumentations` + `CoarseDropout`, `LabelSmoothing=0.15`, `CosineAnnealingWarmRestarts`, `5 freeze + 25 FT` (`lr=1e-5` pasca ep 5) | **Paling lengkap artefaknya (10 file)**: `.pth`, `training_history.csv`, `per_class_metrics.csv`, `results_summary.txt`, `roc_curves.png`, CM count+norm, sample & pred grids | Val `96.81%`<br>**Test: `97.12%`** (Macro F1 `0.9711`) |
| **Kelompok Incar A**<br>`ensemble_training incar A.ipynb` | `26` (`12` / `14`) | `2` | PyTorch | **3 model Joint-Loss Ensemble**: `Swin-T` + `EfficientNetV2-S` + `ConvNeXt-T` | `224×224`<br>80:20 (`999/249`), test `312` | **Simultaneous Joint Training**: output digabung bobot `0.35 / 0.35 / 0.30` sebelum `CrossEntropyLoss`, `Adam 5e-4`, `50 ep` | **5× TTA**, ekspor `ensemble_results.json`, campuran CNN modern + Transformer | Val `99.20%` (ep `47`)<br>**Test: `97.12%`** (Macro F1 `0.9711`) |
| **Kelompok Persentase AKG**<br>`final_mobilenetv2 (1).ipynb` | `21` (`1` / `20`) | `12` | TF / Keras | **1 model**: `MobileNetV2` | `256×256`<br>80:20, test `312` | `class_weight` + `sparse_focal_loss` pada Stage 2 (unfreeze top 15%, `BN frozen`) | Ablasi eksplisit **No-TTA (`90.71%`) vs 24× TTA (`97.76%`)** + cek overfitting gap (`GOOD FIT`) | **No-TTA: `90.71%` → 24× TTA: `97.76%`** (F1 `0.98`) |
| **Kelompok ELDIVO** (Single)<br>`klasifikasi_efficientnet_b2.ipynb` | `46` (`22` / `24`) | `3` | TF / Keras | **1 model**: `EfficientNetB2` | `260×260`<br>80:20 (`999/249`), test `312` | **Head-only (backbone frozen total)**, `20 ep` (early stop ep `14`) | Tanpa fine-tuning backbone; struktur MD bersih (`46` sel) | **Test: `94.23%`** |
| **Kelompok ELDIVO** (Ensemble)<br>`klasifikasi_ensemble_learning.ipynb` | `28` (`13` / `15`) | `2` | TF / Keras | **2 model → Soft Voting**: `EfficientNetB0` + `DenseNet121` | Default TF<br>80:20, test `312` | **Head-only frozen**, masing-masing `10 ep` | Ekspor probabilitas prediksi ke CSV | Ind. Test: `94.87%` & `92.95%`<br>**Ensemble Test: `95.19%`** |
| **Kelompok 9** (Base)<br>`mosquito_ensemble.ipynb` | `56` (`1` / `55`) | `0` | TF / Keras (CPU) | **3 model → Hard/Soft Voting**: `MobileNetV2`, `MobileNetV3Small`, `DenseNet121` | `224×224`<br>80:20, test `312` | **Head-only frozen**, `30 ep`, `Adam 1e-3` | Bandingkan Hard Voting vs Soft Voting vs **Soft + 5× TTA** | Val: `85.54% / 66.27% / 92.37%`<br>Test: Hard `90.38%` → Soft `93.59%` → **Soft+TTA `95.19%`** |
| **Kelompok 9** (Grafik)<br>`mosquito_ensemble_with_graphics.ipynb` | `65` (`3` / `62`) | `5` | TF / Keras (CPU) | Sama (`MobileNetV2`, `MobileNetV3Small`, `DenseNet121`) | `224×224`<br>80:20, test `312` | Sama, namun run ulang di mana `MobileNetV3Small` sempat kolaps (`33.33%`) | Ekspor CSV + `.png` berlabel `Gambar 3.1`–`3.5` langsung siap masuk laporan | Test: Soft `92.31%` → **Soft+TTA `92.95%`** |

---

## 3. Analisis Pola Penyusunan `.ipynb` di Angkatan Sebelumnya

Dari 22 notebook unik di atas, terlihat **4 pola penyusunan struktur notebook** yang sangat kontras:

### A. Pola 1: Monolitik Terstruktur dengan Markdown Navigator (Paling Layak Baca)
Contoh: `Source Code Kelompok 11.ipynb` (`17 md / 41 code`), `Akurasi 98 - Kelompok SAIA KECE - CNN + VGG19.ipynb` (`39 md / 24 code`), `AJA_Ensemble...ipynb` (`31 md / 23 code`), `Project_PACD_Kelompok_CEFAR...ipynb` (`25 md / 20 code`).
- **Struktur khas**: Sel 1–2 Setup/Mount Drive → Bagian Dataset & Split → EDA & Sample Visualisasi → Definisi Augmentasi & DataLoader → Arsitektur Model → Training Stage 1 (Head) → Training Stage 2 (Fine-Tuning) → Plotting Kurva Loss/Acc → Evaluasi Test Set (CM, Classification Report) → Prediksi/Ekspor Artefak.
- **Kelebihan**: Mudah dinavigasi melalui *Table of Contents* Colab/Jupyter dan sangat jelas saat ditinjau dosen.
- **Kekurangan pada mayoritas kelompok**: Ketika punya 3 model berbeda dalam 1 notebook (mis. `AJA`, `1.ResNet+VGG+MobileNet`), blok kode *build-train-evaluate* sering disalin berulang (*copy-paste*) antar-model sehingga rawan inkonsistensi kecil.

### B. Pola 2: *Script-Style* tanpa Markdown (`0 md` atau `1 md`)
Contoh: `Garuda_EfficientNEtB0.ipynb` (`0 md / 64 code`), `DenseNet121_mosquito.ipynb` (`0 md / 16 code`), `CoAtNet_Kelompok_SKOM_bulan_5.ipynb` (`0 md / 12 code`), `final_mobilenetv2 (1).ipynb` (`1 md / 20 code`).
- **Kelebihan**: Ringkas atau terpecah menjadi sel-sel kecil siap eksekusi (`Garuda` memecah 64 sel untuk setiap plot diagnostik, termasuk 6 Grad-CAM dan pengecekan `GOOD FIT`).
- **Kekurangan**: Tanpa header Markdown, alur eksperimen sulit dipahami pembacanya bila hanya membuka file `.ipynb`. Pada `DenseNet121_mosquito.ipynb`, bahkan sel error (`FileNotFoundError` di sel 3) tertinggal tanpa dibersihkan.

### C. Pola 3: Multi-Notebook (1 Model = 1 File `.ipynb`)
Contoh: **Kelompok 7 SAIA KECE** (4 notebook terpisah: `MobileNetV3 Large`, `ResNet152v2`, `ResNet50`, `VGG19`), **Kelompok ELDIVO** (2 notebook), **KATA KIFA BISMILLAH A** (2 notebook).
- **Kelebihan**: Masing-masing file relatif ringan dijalankan di limit sesi GPU Colab gratis.
- **Kekurangan**: **Berisiko besar pada sinkronisasi hasil dan konsistensi preprocessing**. Di SAIA KECE misalnya, `MobileNetV3 Large` memakai PyTorch dan split `1248/62/250`, sedangkan 3 model lainnya memakai TF/Keras dengan split `80:20` dan `test 312`, serta resolusi berbeda (`224` vs `384`)—membuat perbandingan di laporan menjadi tidak sepenuhnya *apple-to-apple*.

### D. Pola 4: Eksperimen Iteratif Bertahap dalam 1 Notebook
Contoh: `PACD_Competition.ipynb` (4 fase *training* dijalankan berurutan secara manual dengan mengubah hyperparameter/augmentasi saat akurasi baru mencapai `93%` hingga akhirnya `97%`), dan `mosquito_ensemble_with_graphics.ipynb` (memperpanjang notebook asli dengan sel penghasil grafik bernama `Gambar 3.1`–`3.5`).
- **Pelajaran penting**: Menyimpan `history` dan output secara konsisten dalam satu kali jalan jauh lebih aman dibanding *re-run* terpisah di bagian akhir. Pada Kelompok 9 (`mosquito_ensemble_with_graphics.ipynb`), *re-run* justru menghasilkan akurasi lebih rendah (`92.95%`) dibanding run pertama (`95.19%`) karena kolaps pada `MobileNetV3Small`.

---

## 4. Analisis Model, Proses, dan Hasil Eksperimen 2025

### 4.1 Distribusi Pilihan Model & Arsitektur
Dari `22` notebook unik:
- **Dominasi Framework**: **17 notebook TensorFlow/Keras** vs **5 notebook PyTorch** (`SAIA KECE MobileNetV3`, `SKOM CoAtNet`, `RUBY DenseNet121`, `Kelompok 11 EfficientNetB3`, `Incar A Ensemble`). Perlu dicatat bahwa di tahun 2026 (`tubes-pacd`), pengguna sudah memakai **PyTorch + `timm`** yang mendukung model modern seperti `convnext_tiny.dinov3_lvd1689m` dan `nextvit_small`.
- **Single-Model vs Hybrid vs Multi-Model Ensemble**:
  - **Single Backbone (13 notebook)**: `EfficientNetB0/B2/B3`, `ConvNeXtTiny`, `CoAtNet`, `DenseNet121`, `VGG19`, `ResNet50`, `ResNet152V2`, `MobileNetV2`, `MobileNetV3Large`.
  - **Hybrid Feature-Fusion (2 notebook — pemenang akurasi 2025)**: `NaRaNiy` menggabungkan feature extractor `VGG16 + MobileNetV2` (**`98.72%`**), dan `CEFAR` menggabungkan `EfficientNetB0 + VGG16 + dual_eneb_block + mres_block` (**`98.72%`**).
  - **Multi-Model Ensemble (7 notebook varian)**: Soft/Weighted Voting (`AJA` 3 model **`98.40%`**, `KATA KIFA` 3 model **`97.44%`**, `ELDIVO` 2 model **`95.19%`**, `Kelompok 9` 3 model **`95.19%`**) dan Joint-Loss Training (`Incar A` 3 model **`97.12%`**).

### 4.2 Pola Proses (Preprocessing, Training, Evaluasi) & Dampaknya ke Hasil
1. **Dampak Fine-Tuning vs Backbone Frozen**:
   - Kelompok yang hanya melatih *classification head* dengan backbone dibekukan penuh tertahan di rentang **`94.23%–95.19%`** (`ELDIVO` `94.23%`, `ELDIVO Ensemble` `95.19%`, `Kelompok 9` `95.19%` dengan TTA).
   - Kelompok yang menerapkan **2-Stage Transfer Learning** (Head + Partial/Full Fine-Tuning dengan LR kecil `1e-5`–`5e-5`) atau **Hybrid Fine-Tuning** konsisten menembus **`96.15%–98.72%`**.
2. **Dampak Test-Time Augmentation (TTA)**:
   - Bukti paling tajam ada pada `final_mobilenetv2 (1).ipynb` (**`90.71%`** tanpa TTA → **`97.76%`** dengan `24× TTA`). Rata-rata peningkatan TTA berada di kisaran `1%–7%`, terutama membantu pada batas kelas mirip (*Aedes aegypti* vs *Aedes albopictus*).
3. **Kualitas Evaluasi & Artefak untuk Laporan (Benchmark Terbaik vs Celah Umum)**:
   - **Benchmark Terbaik untuk Replikasi Laporan**:
     1. **`Source Code Kelompok 11.ipynb`**: Paling disiplin dari sisi *reproducibility* & *reporting*—mengekspor **10 artefak terstruktur** (`training_history.csv`, `per_class_metrics.csv`, `results_summary.txt`, ROC curves, Confusion Matrix count + `%`, grafik per-kelas, grid sampel & prediksi).
     2. **`Garuda_EfficientNEtB0.ipynb`**: Terbaik di sisi **Explainable AI (Grad-CAM)** dan **Overfitting Diagnostics** (`Generalization Gap`, raw vs preprocessed stats).
     3. **`AJA_Ensemble` & `DenseNet121_mosquito.ipynb`**: Kuat di **perbandingan kurva multi-model** dan **tabel TP/TN/FP/FN per kelas** serta **kurva Learning Rate**.
   - **Celah Umum yang Sering Terjadi di 2025**:
     - *Random split* tanpa stratifikasi atau memakai split yang berbeda-beda antar-model (menyebabkan distribusi validasi miring seperti `79/94/76`).
     - Tidak menyimpan `history` ke CSV atau `classification_report` ke JSON/CSV sehingga penulis harus *screenshot* terminal hitam secara manual atau mengetik ulang angka (berujung typo di laporan).
     - Kurangnya grid **Analisis Kesalahan (*Misclassified Samples*)** dan **XAI** di sebagian besar kelompok, padahal sangat bernilai saat menjelaskan mengapa kelas visual tertentu tertukar.

---

## 5. Saran Penyusunan `.ipynb` untuk Kasus Anda (PACD 2026: Mangrove Multi-Dataset & Multi-Model)

### 5.1 Konteks Khusus Proyek Anda (Berdasarkan `PACD_Unified_Run.ipynb`, `PACD.ipynb`, & `Notebooks/Buah`)
Jika angkatan 2025 hanya menghadapi **1 dataset (Nyamuk, 3 kelas)**, proyek Anda jauh lebih kaya karena pada [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb) Anda sudah mengeksekusi **matriks penuh 3×3 (9 eksperimen)** melintasi 3 dataset Mangrove dan 3 paradigma arsitektur:
1. **3 Dataset Mangrove dengan Karakteristik Berbeda**:
   - **`Dataset/Buah`** (`2` kelas tidak seimbang: `Mucronata` 245 train / 43 val / 72 uji vs `Stylosa` 679 train / 121 val / 200 uji — total `1.360`; rasio aspek pipih ekstrem `~8.5:1`).
   - **`Dataset/Daun_Original`** (`4` kelas seimbang: `Bruguiera gymnorhiza`, `Lumnitzera racemosa`, `Rhizopora apiculata`, `Rhizopora mucronata`; total `560` train / `99` val / `166` uji = `825` citra, sekaligus menghindari kebocoran data dari folder `Dataset/Daun` yang sudah di-augmentasi di disk).
   - **`Dataset/Kematangan`** (`2` kelas aktif pada pipeline: `1 Mentah` 544 train / 96 val / 160 test vs `2 Setengah Matang` 444 train / 79 val / 160 test — total `988` train / `175` val / `320` test = `1.483` citra, mengabaikan `3 Mendekati Matang`, dengan **`stratify_by_prefix=True`**; *catatan*: folder `Data Latih` lokal juga menyimpan file augmentasi disk jika tidak disaring).
2. **Matriks Lengkap 3×3 Model (`timm` PyTorch) & Hasil Terukur pada [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb)**:

| Dataset | `DINOv3-ConvNeXt` (`convnext_tiny.dinov3_lvd1689m`) | `ConvNeXt From Scratch` (`convnext_tiny`) | `Next-ViT-Small` (`nextvit_small.bd_in1k_384`) |
| :--- | :--- | :--- | :--- |
| **`Buah`** (`272` uji) | `256×256` \| Ep 6/14 \| **`99.63%`** (F1 `0.9953`, `1/272` salah) | `384×384` \| Ep 92/112 \| **`98.53%`** (F1 `0.9813`, `4/272` salah) | `384×384` \| Ep 35/35 \| **`100.00%`** (F1 `1.0000`, `0/272` salah) |
| **`Daun` / `Daun_Original`** (`166` uji) | `256×256` \| Ep 9/17 \| **`100.00%`** (F1 `1.0000`, `0/166` salah) | `256×256` \| Ep 200/200 \| **`96.39%`** (F1 `0.9637`, `6/166` salah) | `384×384` \| Ep 35/35 \| **`100.00%`** (F1 `1.0000`, `0/166` salah) |
| **`Kematangan`** (`320` uji) | `384×384` \| Ep 13/21 \| **`99.69%`** (F1 `0.9969`, `1/320` salah) | `384×384` \| Ep 83/108 \| **`99.38%`** (F1 `0.9938`, `2/320` salah) | `384×384` \| Ep 13/21 \| **`99.06%`** (F1 `0.9906`, `3/320` salah) |

- Ditambah temuan studi *ablation* pada [Notebooks/Buah/README.md](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/Notebooks/Buah/README.md) mengenai penanganan *mode collapse* (`LR 5e-4` → `1.5e-4`), peningkatan resolusi (`256` → `384`), regularisasi V1 → V2 → V3, serta konteks benchmark kompetitif pada [LEADERBOARD_ANALYSIS.md](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/LEADERBOARD_ANALYSIS.md).

### 5.2 Audit `PACD_Unified.ipynb` & `PACD_Unified_Run.ipynb` vs Kebutuhan Laporan
Membandingkan [PACD_Unified.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified.ipynb) (`17` sel, belum dieksekusi) dan [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb) (`20` sel, sudah dieksekusi penuh di Colab dengan `52` output) memperlihatkan keunggulan desain `ExperimentConfig` + `run_experiment`, **sekaligus menyingkap 4 bug operasional nyata saat eksekusi Colab** dan **7 celah artefak untuk laporan**:

#### A. Empat Celah Operasional yang Terbukti Terjadi di `PACD_Unified_Run.ipynb`
| Masalah Nyata di `PACD_Unified_Run.ipynb` | Bukti Langsung di Notebook | Dampak & Perbaikan Wajib |
| :--- | :--- | :--- |
| 1. **Rekap `RESULTS` hilang saat sesi Colab restart** | Sel 7–17 mengeksekusi **9 eksperimen**, tetapi tabel rekap Sel 19 (`summary_df`) hanya memuat **3 baris** dari sesi sebelumnya (`buah_dinov3` `100.00%`, bukan `99.63%` hasil Sel 7 terbaru!) | Jangan hanya simpan `RESULTS = []` di RAM. Wajib *upsert* hasil tiap run langsung ke **`results_summary.csv` di Google Drive** agar tabel akhir selalu lengkap (`9` baris) dan sinkron dengan sel di atasnya. |
| 2. **Checkpoint hanya di `/content/` & disalin manual 1 file** | Sel 3 menjalankan `!cp /content/best_buah_dinov3.pt /content/drive/MyDrive/A\ Bobot`, sehingga 8 checkpoint lain rawan hilang saat runtime Colab terputus | Tetapkan **`ARTIFACT_ROOT = "/content/drive/MyDrive/PACD_2026_Outputs"`** di Cell 2 sehingga seluruh `.pt`, `.csv`, dan `.png` otomatis tersimpan persisten per `exp_id`. |
| 3. **Inkonsistensi penamaan `dataset_name` & `data_root` akibat nested zip** | Sel 7–8 pakai `"Buah/Buah"`, Sel 11 pakai `dataset_name="Daun"` + `data_root="Daun"`, Sel 12 pakai `dataset_name="Daun"` + `data_root="Daun_Original/Daun_Original"`, Sel 13 pakai `dataset_name="Daun_Original"` | Tambahkan helper `resolve_data_root()` untuk mendeteksi folder bertingkat otomatis, dan seragamkan `dataset_name="Daun_Original"` agar pengelompokan tabel rekap tidak pecah menjadi `Daun` vs `Daun_Original`. |
| 4. **Early Stopping tidak berhenti saat `Val F1` sudah `1.0000`** | `buah_nextvit` (Sel 9) & `daun_nextvit` (Sel 13) berjalan penuh `35/35` epoch padahal `Val F1` sudah `1.0000` sejak awal, karena penurunan `val_loss` sekecil `>1e-4` terus me-reset `patience=8` | Perketat kriteria `improved` (mis. `min_delta_loss=1e-3`, atau hentikan jika `Val F1 == 1.0000` & `Train F1 >= 0.999` bertahan `patience` epoch) agar hemat waktu GPU. |

#### B. Tujuh Celah Artefak untuk Laporan (pada `Core Framework`)

| Celah pada `Core Framework` Saat Ini | Mengapa Dibutuhkan untuk Laporan |
| :--- | :--- |
| 1. Belum ada **EDA & Statistik Split otomatis** per dataset (grafik bar distribusi kelas Train/Val/Test + *sample grid* asli + info folder yang diabaikan) | Wajib ada di **BAB II Dataset & Data Splitting** (menggantikan tabel manual rawan salah ketik seperti di `ELDIVO`/`Mahabharata`) |
| 2. Belum ada **Visualisasi Preprocessing & Augmentasi (Before vs After)** (`LetterboxPad` black vs edge fill, `RandomRotateEdgeFill 180°`, `ApplyCLAHE`, `Affine`) | Menjadi **bukti visual paling kuat** untuk menjelaskan mengapa `Buah`, `Daun_Original`, dan `Kematangan` memakai perlakuan berbeda |
| 3. `history` training belum diekspor ke `.csv` & **Generalization Gap** (`Acc_train - Acc_val`) + **kurva LR** belum direkap | Dibutuhkan untuk tabel epoch ringkas (Best Epoch, Final Train vs Val, status `GOOD FIT`) dan analisis *convergence speed* DINOv3 vs Next-ViT vs Scratch |
| 4. Evaluasi uji baru menghasilkan CM angka absolut + bar P/R/F1 (`eval_{exp_id}.png`); belum menyimpan **CM persentase (`%`)**, **tabel TP/TN/FP/FN**, **ROC/AUC**, serta **probabilities (`y_prob`)** | Memungkinkan penyajian metrik setara laporan terbaik 2025 (`Kelompok 11`, `Incar A`, `RUBY`) dalam format angka siap tabel (`.csv`) tanpa *screenshot* terminal |
| 5. Belum ada **Grid Prediksi Benar vs Salah (*Error Analysis*)** | Dibutuhkan di **BAB III Analisis Kesalahan** — sangat konkret untuk memeriksa **1** gambar salah `buah_dinov3`, **4** di `buah_scratch`, **6** di `daun_scratch`, serta **1/2/3** gambar salah di `Kematangan` (Anda sebelumnya sempat membuat loop manual di sel 11 [PACD.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD.ipynb)!) |
| 6. Belum ada **XAI / Grad-CAM** (aktivasi fitur spasial model) | Nilai plus sangat besar (seperti `Garuda P. Purba`) untuk membuktikan `DINOv3`, `Scratch`, dan `Next-ViT` benar-benar fokus pada objek mangrove (bukan background) |
| 7. Belum mencatat **Parameter (Total/Trainable), Waktu Training per Epoch & Total, Throughput Inferensi (`ms/img`), dan Spesifikasi Hardware/Versi Library** ke JSON/CSV | Dibutuhkan untuk **Tabel Spesifikasi Hardware & Komparasi Efisiensi Komputasi** (`27.82M` ConvNeXt vs `30.74M` Next-ViT-Small) |

### 5.3 Blueprint Struktur `.ipynb` Final yang Direkomendasikan

Pertahankan desain terpusat (`ExperimentConfig` + `run_experiment`) dan matriks 3×3 yang sudah Anda buktikan berhasil di [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb), lalu perbaiki 4 celah operasional & 7 celah artefak di atas ke dalam **9 Bagian Berurutan (~22 Sel)** dengan `ARTIFACT_ROOT` langsung mengarah ke Google Drive:

```text
PACD_Final_Pipeline.ipynb
├── BAGIAN 0: Judul, Identitas Tim, Peta Eksperimen 3×3 & Daftar Isi (Markdown)
├── BAGIAN 1: Environment, Persistence Drive & Hardware Logger (Code)
│   └── Login HF (opsional), mount Drive, set `ARTIFACT_ROOT` di Drive, auto-extract zip, `env_specs.json`
├── BAGIAN 2: Core Framework Pipeline (Dipecah menjadi 4 sel logis, BUKAN 1 sel 572 baris)
│   ├── Sel 2.1: `ExperimentConfig` + Seeding + `resolve_data_root()` (atasi nested folder `Buah/Buah`)
│   ├── Sel 2.2: Modul Preprocessing & Augmentasi (`ApplyCLAHE`, `LetterboxPad`, `RandomRotateEdgeFill`, `build_transforms`)
│   ├── Sel 2.3: Dataset/Split Engine (`FlexibleImageFolder`, stratified/prefix split, balanced weights)
│   └── Sel 2.4: Model Builder, Loss (`CE`/`FocalLoss`), EarlyStop Delta + `run_experiment()` (auto-upsert CSV ke Drive)
├── BAGIAN 3: Audit Dataset, Visualisasi EDA & Before-After Preprocessing (Code)
│   ├── Plot `eda_distribution_all_datasets.png` + `eda_dataset_summary.csv` (Train/Val/Test per kelas)
│   └── Plot `preprocess_preview_{dataset}.png` (Original vs Letterbox Black/Edge vs Augmen)
├── BAGIAN 4: Eksperimen Dataset 1 — BUAH (`Mucronata` vs `Stylosa`)
│   ├── Sel 4A: `buah_dinov3` (`convnext_tiny.dinov3_lvd1689m`, `256` atau `384`)
│   ├── Sel 4B: `buah_scratch` (`convnext_tiny`, `384`, V3)
│   └── Sel 4C: `buah_nextvit` (`nextvit_small.bd_in1k_384`, `384`)
├── BAGIAN 5: Eksperimen Dataset 2 — DAUN ORIGINAL (`4` Spesies Mangrove)
│   ├── Sel 5A: `daun_dinov3` (`dataset_name="Daun_Original"`, `256×256` / uji `384×384`)
│   ├── Sel 5B: `daun_scratch` (`dataset_name="Daun_Original"`, `256×256`)
│   └── Sel 5C: `daun_nextvit` (`dataset_name="Daun_Original"`, `384×384`)
├── BAGIAN 6: Eksperimen Dataset 3 — KEMATANGAN (`1 Mentah` vs `2 Setengah Matang`)
│   ├── Sel 6A: `kematangan_dinov3` (`384×384`, `focal`, `stratify_by_prefix=True`)
│   ├── Sel 6B: `kematangan_scratch` (`384×384`, `ce`, `stratify_by_prefix=True`)
│   └── Sel 6C: `kematangan_nextvit` (`384×384`, `focal`, `stratify_by_prefix=True`)
├── BAGIAN 7: Ablation Study Terdokumentasi (Merujuk `Notebooks/Buah/README.md`)
│   └── Sel ringkas / ekspor `ablation_summary.csv` (Dampak *Mode Collapse* LR `5e-4`→`1.5e-4`, resolusi `256`→`384`, & V1→V2→V3)
├── BAGIAN 8: Analisis Kesalahan & Explainability (Grad-CAM + Error Grid) (Code)
│   ├── Muat checkpoint `.pt` dari Drive tanpa training ulang → plot `error_grid_{exp_id}.png`
│   └── Plot `gradcam_{dataset}_comparison.png` (fokus spasial `DINOv3` vs `Scratch` vs `Next-ViT`)
└── BAGIAN 9: Rekap Global dari File Persisten Drive (Code)
    ├── Baca ulang `ARTIFACT_ROOT/results_summary.csv` (seluruh 9 run lengkap, tidak ter-reset saat Colab restart!)
    └── Plot `global_comparison_chart.png` (Grouped Bar Test Acc & Macro F1 + Konvergensi Epoch & Runtime)
```

### 5.4 Checklist Artefak Otomatis yang Wajib Dihasilkan `run_experiment()` untuk Laporan

Agar proses penulisan laporan bebas *copy-paste* manual, pastikan setiap pemanggilan `run_experiment(cfg)` mengekspor folder `outputs_report/{exp_id}/` berisi file berikut:

1. **`config_{exp_id}.json`**: Seluruh parameter `ExperimentConfig` + total/trainable params + waktu training (detik) + waktu inferensi test (`ms/gambar`) + spesifikasi GPU.
2. **`history_{exp_id}.csv`**: Nilai per epoch (`epoch`, `lr_backbone`, `lr_head`, `train_loss`, `val_loss`, `train_acc`, `val_acc`, `train_prec`, `val_prec`, `train_f1`, `val_f1`, `acc_gap`).
3. **`curves_{exp_id}.png`**: Grafik 2×2 (`Loss`, `Accuracy`, `Macro Precision`, `Macro F1`) lengkap dengan garis vertikal `Best Epoch`.
4. **`eval_cm_{exp_id}.png`**: Heatmap Confusion Matrix 2-panel berdampingan (**Jumlah Sampel / Count** dan **Persentase per Baris / Normalized `%`** seperti di *Kelompok 11* & *Incar A*).
5. **`per_class_metrics_{exp_id}.csv`**: Tabel siap salin ke Word/LaTeX berisi `Class`, `TP`, `TN`, `FP`, `FN`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `Support`.
6. **`roc_{exp_id}.png`** *(terutama untuk multiclass `Daun` dan binary `Buah`/`Kematangan`)*: Kurva ROC & skor AUC.
7. **`predictions_{exp_id}.csv` & `error_grid_{exp_id}.png`**: Daftar seluruh prediksi data uji (`filepath`, `true_label`, `pred_label`, `confidence`, `is_correct`) + grid visual untuk gambar yang salah tebak (dan sampel benar paling yakin/ragu).
8. **`gradcam_{exp_id}.png`**: Overlay Grad-CAM (pada lapisan konvolusi akhir `convnext_tiny` atau `nextvit_small`) untuk 2–4 sampel representatif tiap kelas.

> **Tips Eksekusi & Kerapian di Colab/GitHub**:
> - Pisahkan **Cell 4 (`Core Framework`)** di `PACD_Unified.ipynb` yang saat ini 560+ baris menjadi **3–4 sel logis** (Config, Transforms/Dataset, Training Loop, Visualization/Export) dan berikan **Markdown heading** di atas tiap bagian agar dosen bisa memeriksa arsitektur kode tanpa *scrolling* satu sel raksasa.
> - Gunakan flag `RUN_TRAINING = True` atau mekanisme *skip if checkpoint exists* (`EVAL_ONLY_IF_CKPT_EXISTS`), sehingga ketika Anda butuh memperbaiki tampilan grafik laporan tanpa melatih ulang `200 epoch` ConvNeXt From Scratch, notebook dapat memuat `best_{exp_id}.pt` dan langsung meregenerasi semua grafik dan tabel evaluasi secara deterministik.
