<!--
PANDUAN PENGGUNAAN DRAF INI:
1. Semua angka eksperimen utama (split dataset, hyperparameter, parameter model, epoch terbaik, Train/Val/Test metrics, classification report, dan studi ablasi Buah) sudah menggunakan DATA ASLI dari `PACD_Unified_Run.ipynb`, `Notebooks/Buah/README.md`, `PACD.ipynb`, dan `LEADERBOARD_ANALYSIS.md`.
2. Bagian yang ditandai `⚠️ [DATA DUMMY — WAJIB DIGANTI DATA ASLI]` berisi contoh angka/teks sementara karena datanya belum diekspor oleh notebook (misal: nama/NIM anggota, link repo, spesifikasi GPU/runtime, skor ROC-AUC, beberapa nama file error, dan pecahan off-diagonal 4×4 Daun Scratch).
3. Kotak `[TEMPAT GAMBAR X.Y]` menandai titik persis untuk menempelkan tangkapan layar/output `.png` ke Word/Docs/LaTeX.
-->

# DRAF LENGKAP LAPORAN TUGAS BESAR PACD 2026

---

<div align="center">

**LAPORAN TUGAS BESAR**  
**PEMROSESAN DAN ANALISIS CITRA DIGITAL**

**KLASIFIKASI CITRA MANGROVE MULTI-DATASET (`BUAH`, `DAUN`, `KEMATANGAN`) MENGGUNAKAN *SELF-SUPERVISED* `DINOv3-CONVNEXT`, `CONVNEXT FROM SCRATCH`, DAN `NEXT-VIT-SMALL`**

*(Logo Universitas Sumatera Utara — Tempelkan di sini)*

**Disusun Oleh:**  
**Tim `ALAMAK OY`**  
> ⚠️ **[DATA DUMMY — WAJIB DIGANTI DATA ASLI]**  
> - Nama Anggota 1 (`NIM: 231402xxx`)  
> - Nama Anggota 2 (`NIM: 231402xxx`)  
> - Nama Anggota 3 (`NIM: 231402xxx`)  

**Dosen Pengampu:**  
Prof. Dr. Romi Fadillah Rahmat, B.Comp.Sc., M.Sc. *(Sesuaikan bila berbeda)*

**PROGRAM STUDI S1 TEKNOLOGI INFORMASI**  
**FAKULTAS ILMU KOMPUTER DAN TEKNOLOGI INFORMASI**  
**UNIVERSITAS SUMATERA UTARA**  
**MEDAN**  
**2026**

</div>

---

## HALAMAN REPOSITORI PROYEK *(Project Repository)*

> ⚠️ **[DATA DUMMY — WAJIB DIGANTI LINK ASLI]**

| Komponen | Tautan |
| :--- | :--- |
| **Dataset Mangrove (`Buah`, `Daun_Original`, `Kematangan`)** | `https://drive.google.com/drive/folders/<ISI_LINK_DRIVE_DATASET>` |
| **Notebook Utama (`PACD_Unified_Run.ipynb`)** | `https://colab.research.google.com/drive/<ISI_LINK_COLAB_UNIFIED_RUN>` |
| **Repositori GitHub Proyek** | `https://github.com/<USERNAME>/tubes-pacd` |
| **Bobot Model Tersimpan (`*.pt`)** | `https://drive.google.com/drive/folders/<ISI_LINK_DRIVE_BOBOT>` |

---

## DAFTAR ISI *(Ringkasan Struktur)*

- **BAB I PENDAHULUAN** (`1.1 Candidate`, `1.2 Latar Belakang & Rumusan Eksperimen`, `1.3 Tujuan Proyek`)
- **BAB II PENDEKATAN DAN PERANCANGAN SISTEM (*Approach & Design*)** (`2.1 Hardware & Pustaka`, `2.2 Dataset & Audit Split`, `2.3 Pra-pemrosesan & Augmentasi Adaptif`, `2.4 Arsitektur Sistem & Model`, `2.5 Strategi Pelatihan & Evaluasi`)
- **BAB III HASIL, ANALISIS KOMPARATIF & REFLEKSI (*Result & Reflection*)** (`3.1 Hasil Matriks 3×3 per Dataset`, `3.2 Studi Ablasi ConvNeXt From Scratch`, `3.3 Rekapitulasi Lintas Dataset & Leaderboard`, `3.4 Analisis Kesalahan & Grad-CAM`, `3.5 Refleksi & Tantangan`)
- **BAB IV PENUTUP** (`4.1 Kesimpulan`, `4.2 Saran & Future Improvement`)
- **DAFTAR PUSTAKA**

> *(Catatan format Word/LaTeX: Buat halaman **Daftar Gambar** dan **Daftar Tabel** secara otomatis melalui fitur References → Insert Table of Figures setelah seluruh gambar dan tabel ditempelkan.)*

---

## BAB I — PENDAHULUAN *(Candidate & Project Information)*

### 1.1 Identitas Kelompok (*Candidate*)
Proyek klasifikasi citra ekosistem mangrove ini dikerjakan oleh kelompok **`ALAMAK OY`** dengan susunan anggota sebagai berikut:

> ⚠️ **[DATA DUMMY — WAJIB DIGANTI IDENTITAS ASLI ANGGOTA]**

| No | Nama Mahasiswa | NIM | Peran *(Opsional)* |
| :-: | :--- | :---: | :--- |
| 1 | `[Nama Anggota 1]` | `231402xxx` | Eksperimen DINOv3 & Framework Unified |
| 2 | `[Nama Anggota 2]` | `231402xxx` | Eksperimen From Scratch & Ablasi |
| 3 | `[Nama Anggota 3]` | `231402xxx` | Eksperimen Next-ViT, Evaluasi & Laporan |

### 1.2 Latar Belakang & Informasi Proyek (*Project Information*)
Identifikasi spesies dan tingkat kematangan tumbuhan mangrove secara otomatis melalui citra digital merupakan tantangan penting dalam pemantauan konservasi pesisir. Berbeda dari tugas klasifikasi tunggal pada umumnya, proyek PACD 2026 menuntut penyelesaian tiga sub-masalah dengan karakteristik visual yang sangat kontras:
1. **Klasifikasi Spesies Propagul/Buah (`Dataset/Buah`)**: Membedakan *Rhizophora mucronata* (`Mucronata`) dan *Rhizophora stylosa* (`Stylosa`) pada citra studio berlatar gelap polos dengan bentuk memanjang ekstrem (*aspect ratio* sekitar **`8.5 : 1`**) dan distribusi kelas tidak seimbang (`360` vs `1.000` citra).
2. **Klasifikasi Spesies Daun (`Dataset/Daun_Original`)**: Membedakan empat spesies mangrove (*Bruguiera gymnorhiza*, *Lumnitzera racemosa*, *Rhizopora apiculata*, dan *Rhizopora mucronata*) dengan jumlah data terbatas (`825` citra total) serta potensi kebocoran data (*data leakage*) apabila menggunakan folder `Dataset/Daun` yang telah berisi salinan hasil augmentasi di disk.
3. **Klasifikasi Tingkat Kematangan Buah (`Dataset/Kematangan`)**: Membedakan kelas `1 Mentah` dan `2 Setengah Matang` (dengan mengabaikan kelas `3 Mendekati Matang` sesuai konfigurasi evaluasi uji aktif) pada citra lapangan berlatar hutan/pasir yang kompleks serta sangat bergantung pada sinyal warna alami.

Untuk menjawab ketiga tantangan tersebut tanpa membuat arsitektur *ensemble* atau modul tempelan yang berlebihan, proyek ini membangun satu kerangka kerja terpadu (*unified pipeline*) berbasis PyTorch dan `timm` (`PACD_Unified_Run.ipynb`) guna membandingkan tiga paradigma pembelajaran mendalam secara adil (*apple-to-apple*):
- **Transfer Learning berbasis *Self-Supervised Foundation Model***: **`convnext_tiny.dinov3_lvd1689m`** (`DINOv3-ConvNeXt`, `27.82M` parameter).
- **Pelatihan Murni dari Nol (*From Scratch*)**: **`convnext_tiny`** (`pretrained=False`, `27.82M` parameter).
- **Hybrid CNN–Transformer Pretrained**: **`nextvit_small.bd_in1k_384`** (`Next-ViT-Small`, `30.74M` parameter).

### 1.3 Tujuan Proyek
1. Membangun pipeline klasifikasi citra terpadu berbasis `ExperimentConfig` yang mampu menangani perbedaan geometri, resolusi, ketidakseimbangan kelas, dan sensitivitas warna pada ketiga dataset Mangrove (`Buah`, `Daun_Original`, `Kematangan`).
2. Mengevaluasi dan membandingkan performa kuantitatif serta kecepatan konvergensi antara paradigma *Self-Supervised Transfer Learning* (`DINOv3-ConvNeXt`), *From Scratch* (`ConvNeXt-Tiny`), dan *Hybrid CNN–Transformer* (`Next-ViT-Small`) dalam matriks eksperimen `3 × 3`.
3. Menganalisis faktor penentu keberhasilan pelatihan *From Scratch* (penanganan *mode collapse*, kenaikan resolusi `256 → 384`, dan regularisasi) serta memetakan sumber kesalahan prediksi pada data uji.

---

## BAB II — PENDEKATAN DAN PERANCANGAN SISTEM *(Approach & Design)*

### 2.1 Lingkungan Komputasi & Pustaka (*Technology & Hardware*)
Seluruh eksperimen pada `PACD_Unified_Run.ipynb` dijalankan pada lingkungan cloud **Google Colaboratory** menggunakan akselerator GPU, bahasa Python, dan ekosistem PyTorch.

> ⚠️ **[DATA DUMMY — WAJIB DIGANTI DENGAN OUTPUT `nvidia-smi` & VERSI LIBRARY ASLI SAAT RUN COLAB]**

| Komponen Lingkungan | Spesifikasi *(Sementara Dummy — Cek di Colab)* | Keterangan |
| :--- | :--- | :--- |
| **Platform** | Google Colaboratory *(Terkonfirmasi dari Cell 2)* | Terhubung ke Google Drive untuk ekstraksi `.zip` |
| **GPU / VRAM** | `NVIDIA Tesla T4 (15 GB VRAM)` *(DUMMY — isi T4 / L4 / A100 asli)* | Digunakan untuk pelatihan & inferensi batch |
| **CPU & RAM Sistem** | `Intel Xeon @ 2.20GHz, ~12.7 GB RAM` *(DUMMY)* | Runtime standar Colab |
| **Framework Deep Learning** | `PyTorch 2.x` + `timm` + `torchvision` *(DUMMY — isi versi eksak)* | Pemodelan, transformasi, dan pretrained weights |
| **Pustaka Pendukung** | `scikit-learn`, `pandas`, `numpy`, `Pillow (PIL)`, `OpenCV (cv2)`, `matplotlib` | Split terstratifikasi, metrik uji, CLAHE, dan plot |

### 2.2 Akuisisi, Audit Data & Pembagian Dataset (*Dataset & Data Splitting*)
Pada tahap persiapan data, dilakukan audit struktur direktori guna mencegah bias dan kebocoran data:
1. **Dataset `Buah` (`1.360` citra)**: Terdiri atas `1.088` citra di `Data Latih` (`288 Mucronata`, `800 Stylosa`) dan `272` citra di `Data Uji` (`72 Mucronata`, `200 Stylosa`). Karena ketimpangan rasio kelas `~1 : 2.78`, diterapkan penanganan ketidakseimbangan kelas (`WeightedRandomSampler` pada DINOv3/Next-ViT atau `class_weights` pada Scratch).
2. **Dataset `Daun_Original` (`825` citra)**: Dipilih secara sadar menggantikan folder `Dataset/Daun/augmented` agar citra hasil augmentasi disk (yang berisiko bocor ke himpunan validasi dan sudah ter-resize paksa `300×300`) tidak merusak objektivitas evaluasi. Total citra bersih terdiri atas `4` kelas seimbang (`205–208` citra per kelas).
3. **Dataset `Kematangan` (`1.483` citra aktif)**: Pipeline `FlexibleImageFolder` menyaring hanya kelas `["1 Mentah", "2 Setengah Matang"]` (mengabaikan `3 Mendekati Matang`) dan mengaktifkan **`stratify_by_prefix=True`** agar kelompok awalan nama file yang berdekatan terdistribusi seimbang antara *Train* dan *Validation*.

Seluruh folder `Data Latih` dibagi secara *stratified* dengan proporsi **`85% Train : 15% Validation`** menggunakan `SEED = 42` (`val_ratio = 0.15`), sementara `Data Uji` dipertahankan utuh (`drop_last=False`).

#### Tabel 2.1 Ringkasan Pembagian Dataset (`Data Latih → Train / Val` dan `Data Uji`) *(DATA ASLI dari `PACD_Unified_Run.ipynb`)*

| Dataset | Kelas | Train (`85%` Latih) | Validation (`15%` Latih) | Test (`Data Uji`) | Total Citra |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Buah`** | `Mucronata` | `245` | `43` | `72` | `360` |
| **`Buah`** | `Stylosa` | `679` | `121` | `200` | `1.000` |
| **Subtotal `Buah`** | **2 Kelas** | **`924` (`67.94%`)** | **`164` (`12.06%`)** | **`272` (`20.00%`)** | **`1.360`** |
| **`Daun_Original`** | `Bruguiera gymnorhiza` | `141` | `25` | `42` | `208` |
| **`Daun_Original`** | `Lumnitzera racemosa` | `140` | `25` | `42` | `207` |
| **`Daun_Original`** | `Rhizopora apiculata` | `139` | `25` | `41` | `205` |
| **`Daun_Original`** | `Rhizopora mucronata` | `140` | `24` | `41` | `205` |
| **Subtotal `Daun_Original`** | **4 Kelas** | **`560` (`67.88%`)** | **`99` (`12.00%`)** | **`166` (`20.12%`)** | **`825`** |
| **`Kematangan`** *(Aktif)* | `1 Mentah` | `544` | `96` | `160` | `800` |
| **`Kematangan`** *(Aktif)* | `2 Setengah Matang` | `444` | `79` | `160` | `683` |
| **Subtotal `Kematangan`** | **2 Kelas Aktif** | **`988` (`66.62%`)** | **`175` (`11.80%`)** | **`320` (`21.58%`)** | **`1.483`** |

> **[TEMPAT GAMBAR 2.1 — Distribusi Kelas & Sampel Citra Asli Ketiga Dataset]**  
> - **Sumber file**: Buat dari sel EDA baru di `PACD_Final_Pipeline.ipynb` (`eda_distribution_all_datasets.png`) yang menampilkan: (kiri) grafik batang perbandingan Train/Val/Test tiap kelas dan (kanan) grid `3×4` contoh citra mentah dari `Buah`, `Daun_Original`, dan `Kematangan`.  
> - **Caption disarankan**: *Gambar 2.1 Distribusi Jumlah Sampel dan Contoh Citra Asli pada Dataset `Buah`, `Daun_Original`, dan `Kematangan`.*

### 2.3 Pra-pemrosesan & Augmentasi Adaptif (*Pre-processing & Augmentation*)
Salah satu kontribusi utama desain *unified pipeline* adalah penerapan fungsi **`LetterboxPad`** dan **`RandomRotateEdgeFill`** yang menjaga rasio aspek asli citra tanpa memotong (*crop*) atau memelarkan objek menjadi persegi paksa. Setiap dataset memperoleh konfigurasi berbeda sesuai sifat visualnya:
- **`Buah`**: Menggunakan `pad_mode="black"` (latar studio gelap) agar menyatu mulus dengan padding hitam `(0,0,0)`, dengan augmentasi ringan (`hflip=0.5`, `color_jitter=(0.1, 0.1, 0.0)`, plus `vflip=0.5` dan `rotate=±5°` khusus untuk `From Scratch`).
- **`Daun_Original`**: Menggunakan `pad_mode="edge"` (mengambil warna median piksel tepi daun/kertas foto via `get_edge_color()`) serta **`RandomRotateEdgeFill(180°)`** + `hflip`/`vflip` + `color_jitter=(0.1, 0.1, 0.1)` karena daun dapat difoto dari berbagai orientasi sudut.
- **`Kematangan`**: Menggunakan `pad_mode="black"`, transformasi geometri terbatas (`hflip=0.5`, `affine ±10°`, translasi `5%`, skala `0.95–1.05`), dan **menonaktifkan `color_jitter` (`None`)** secara ketat agar warna hijau (*mentah*) vs kuning/cokelat (*setengah matang*) tidak terdistorsi.
- Seluruh input dinormalisasi mengikuti mean/std bawaan `timm.data.resolve_model_data_config(model)` (serta tersedia modul opsional `ApplyCLAHE` di *Core Framework*, yang pada eksperimen akhir tidak diaktifkan agar distribusi warna dan pencahayaan tetap natural).

#### Tabel 2.2 Matriks Strategi Pra-pemrosesan & Augmentasi Antar-Dataset *(DATA ASLI dari `PACD_Unified_Run.ipynb`)*

| Parameter | `Buah` (`DINOv3 / Next-ViT / Scratch`) | `Daun_Original` (`DINOv3 / Scratch / Next-ViT`) | `Kematangan` (`DINOv3 / Scratch / Next-ViT`) |
| :--- | :--- | :--- | :--- |
| **Resolusi Input** | `256` (`DINOv3`) / `384` (`Scratch`, `Next-ViT`) | `256` (`DINOv3`, `Scratch`) / `384` (`Next-ViT`) | `384 × 384` (Seragam semua model) |
| **Padding (`LetterboxPad`)** | `black` `(0, 0, 0)` | `edge` (median piksel tepi) | `black` `(0, 0, 0)` |
| **Flip (H / V)** | H `0.5` (`Scratch`: + V `0.5`) | H `0.5`, V `0.5` | H `0.5`, V `0.0` |
| **Rotasi / Affine** | `0°` (`Scratch`: `±5°`) | `RandomRotateEdgeFill(180°)` | `RandomAffine(10°, t=0.05, s=0.95–1.05)` |
| **Color Jitter** | `(0.1, 0.1, 0.0)` *(Hue=0)* | `(0.1, 0.1, 0.1)` | **`None` (Warna dijaga murni)** |
| **Penanganan Imbalance** | `sampler` (`Pretrained`) / `class_weights` (`Scratch`) | `none` (kelas sudah seimbang) | `class_weights` |

> **[TEMPAT GAMBAR 2.2 — Visualisasi Before vs After Pra-pemrosesan & Augmentasi]**  
> - **Sumber file**: Buat grid perbandingan (`preprocess_preview_all.png`) berisi: (Baris 1) Citra asli `Buah` `8.5:1` → sesudah `LetterboxPad(black)` 384×384; (Baris 2) Citra asli `Daun_Original` → sesudah `LetterboxPad(edge)` + `RandomRotateEdgeFill(180°)`; (Baris 3) Citra asli `Kematangan` → sesudah `LetterboxPad(black)` + `Affine(10°)`.  
> - **Caption disarankan**: *Gambar 2.2 Perbandingan Citra Asli dan Hasil Pra-pemrosesan (`LetterboxPad` & Augmentasi Adaptif) pada Ketiga Dataset.*

### 2.4 Arsitektur Sistem & Pemilihan Model (*System Architecture*)
Pipeline sistem dirancang modular melalui satu class `ExperimentConfig` dan fungsi `run_experiment(cfg)`. Citra dari direktori `Data Latih` dipisah secara terstratifikasi (`85:15`), melewati transformasi spesifik dataset, lalu dilatih menggunakan salah satu dari tiga arsitektur berikut:
1. **`convnext_tiny.dinov3_lvd1689m` (`27.82M` parameter)**: Backbone ConvNeXt-Tiny yang dilatih awal secara *self-supervised* (`DINOv3`) pada dataset masif `LVD-1689M`, unggul dalam memisahkan objek utama dari latar belakang.
2. **`convnext_tiny` From Scratch (`27.82M` parameter)**: Arsitektur ConvNeXt-Tiny identik tanpa bobot pretrained (`pretrained=False`), berfungsi sebagai *baseline* murni untuk mengukur efektivitas representasi yang dipelajari hanya dari dataset mangrove.
3. **`nextvit_small.bd_in1k_384` (`30.74M` parameter)**: Arsitektur *hybrid* modern yang memadukan blok konvolusi *Next Convolution Block* (`NCB`) dan blok atensi *Next Transformer Block* (`NTB`) secara berurutan pada resolusi native `384×384`.

> **[TEMPAT GAMBAR 2.3 — Diagram Arsitektur Sistem Unified Pipeline]**  
> - **Sumber file**: Buat diagram alur di `draw.io` / Mermaid / PowerPoint (seperti gaya *Mahabharata* / *Incar A*), menampilkan alur: `Dataset (Buah / Daun_Original / Kematangan)` → `Stratified / Prefix Split (85% Train / 15% Val) vs Data Uji` → `ExperimentConfig + LetterboxPad & Domain-Specific Augmentation` → `3 Pilihan Model (DINOv3-ConvNeXt / ConvNeXt Scratch / Next-ViT-Small)` → `Checkpoint Terbaik (Best Val F1)` → `Evaluasi Data Uji & Ekspor Laporan`.  
> - **Caption disarankan**: *Gambar 2.3 Arsitektur Sistem Terpadu (`Unified Pipeline`) untuk Klasifikasi Citra Mangrove Multi-Dataset.*

### 2.5 Strategi Pelatihan & Konfigurasi Hyperparameter (*Training & Evaluation*)
Seluruh eksperimen dilatih menggunakan optimizer **`AdamW`**, *batch size* **`16`** (`drop_last=True` saat train, `drop_last=False` saat val/test), serta pemantauan `val_macro_f1` terbaik untuk menyimpan checkpoint (`best_{exp_id}.pt`). Model *pretrained* (`DINOv3` dan `Next-ViT-Small`) menerapkan **Differential Learning Rate** (`backbone_lr` `2e-5`–`3e-5` agar fitur dasar tidak rusak, sedangkan `head_lr = 1e-4` agar layer klasifikasi cepat beradaptasi), sementara model *From Scratch* menggunakan **Linear Warmup (`5` epoch)** diikuti **Cosine Annealing** hingga `eta_min=1e-6` dan **Gradient Clipping (`1.0`)**.

#### Tabel 2.3 Konfigurasi Hyperparameter Lengkap 9 Eksperimen *(DATA ASLI dari `PACD_Unified_Run.ipynb`)*

| `exp_id` | Model (`timm`) | Params | Img | Opt & LR (`Backbone / Head`) | WD | Scheduler | Loss Function | Ep Maks / Patience |
| :--- | :--- | :-: | :-: | :--- | :-: | :--- | :--- | :-: |
| `buah_dinov3` | `convnext_tiny.dinov3_lvd1689m` | `27.82M` | `256` | AdamW (`2e-5` / `1e-4`) | `1e-2` | Cosine | `CE (LS=0.05)` + Sampler | `35` / `8` |
| `buah_scratch` | `convnext_tiny` (`Scratch`) | `27.82M` | `384` | AdamW (`1.5e-4`, clip `1.0`) | `1e-4` | Warmup `5` + Cosine | `CE (LS=0.05)` + Weights | `150` / `20` |
| `buah_nextvit` | `nextvit_small.bd_in1k_384` | `30.74M` | `384` | AdamW (`3e-5` / `1e-4`) | `1e-2` | Cosine | `CE (LS=0.05)` + Sampler | `35` / `8` |
| `daun_dinov3` | `convnext_tiny.dinov3_lvd1689m` | `27.82M` | `256` | AdamW (`2e-5` / `1e-4`) | `1e-2` | Cosine | `CE (LS=0.05)` | `35` / `8` |
| `daun_scratch` | `convnext_tiny` (`Scratch`) | `27.82M` | `256` | AdamW (`1.5e-4`, clip `1.0`) | `1e-4` | Warmup `5` + Cosine | `CE (LS=0.05)` | `200` / `25` |
| `daun_nextvit` | `nextvit_small.bd_in1k_384` | `30.74M` | `384` | AdamW (`2e-5` / `1e-4`) | `1e-2` | Cosine | `CE (LS=0.05)` | `35` / `8` |
| `kematangan_dinov3` | `convnext_tiny.dinov3_lvd1689m` | `27.82M` | `384` | AdamW (`2e-5` / `1e-4`) | `1e-2` | Cosine | `Focal (γ=2.0)` + Weights | `35` / `8` |
| `kematangan_scratch` | `convnext_tiny` (`Scratch`) | `27.82M` | `384` | AdamW (`2e-4`, clip `1.0`) | `1e-4` | Warmup `5` + Cosine | `CE (LS=0.05)` + Weights | `150` / `25` |
| `kematangan_nextvit` | `nextvit_small.bd_in1k_384` | `30.74M` | `384` | AdamW (`3e-5` / `1e-4`) | `1e-2` | Cosine | `Focal (γ=2.0)` + Weights | `35` / `8` |

---

## BAB III — HASIL, ANALISIS KOMPARATIF & REFLEKSI *(Result & Reflection)*

### 3.1 Hasil & Analisis Matriks `3 × 3` per Dataset *(DATA ASLI dari `PACD_Unified_Run.ipynb`)*

#### 3.1.1 Dataset `Buah` (`Mucronata` vs `Stylosa` — `272` Data Uji)

Pada dataset `Buah` yang memiliki rasio aspek pipih ekstrem dan ketidakseimbangan kelas, ketiga model berhasil menembus akurasi di atas `98%`:
- **`buah_nextvit` (`Next-ViT-Small`, `384×384`)** mencapai performa terbaik dengan **Test Accuracy `100.00%`** dan **Test Macro F1 `1.0000`** (`0/272` kesalahan, `Test Loss 0.1189`). Model telah menyentuh `Val Acc 100.00%` sejak **Epoch 3**, mencapai `Val Loss` terbaik `0.1186` di **Epoch 25**, dan tetap berjalan hingga Epoch 35 karena pembaruan mikroskopis pada *validation loss*.
- **`buah_dinov3` (`DINOv3-ConvNeXt`, `256×256`)** menyusul sangat ketat dengan **Test Accuracy `99.63%`** (**Macro F1 `0.9953`**, `Test Loss 0.1274`, hanya **1 kesalahan** pada kelas `Stylosa` yang terprediksi sebagai `Mucronata`). Model mencapai titik terbaik sangat cepat pada **Epoch 6** (`Val F1: 1.0000`, `Val Loss: 0.1173`, berhenti di Epoch 14). *(Catatan historis: pada run sesi sebelumnya di `PACD.ipynb`, model ini sempat meraih `100.00%` di `256×256` pada Epoch 5).*
- **`buah_scratch` (`ConvNeXt From Scratch`, `384×384`)** membutuhkan **92 epoch** untuk mencapai titik optimal (`Val F1: 0.9922`, `Val Loss: 0.1788`, berhenti di Epoch 112), menghasilkan **Test Accuracy `98.53%`** (**Macro F1 `0.9813`**, `Test Loss 0.2464`, `4/272` kesalahan).

##### Tabel 3.1 Ringkasan Evaluasi & Classification Report Dataset `Buah` (`n = 272`) *(DATA ASLI)*

| Model (`exp_id`) | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | `Mucronata (72)` P / R / F1 | `Stylosa (200)` P / R / F1 | Confusion Matrix `[[Muc], [Sty]]` |
| :--- | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`buah_dinov3`** (`256`) | `6 / 14` | `100.00%` / `100.00%` | `0.1274` | `99.63%` | `0.9953` | `0.9863` / `1.0000` / `0.9931` | `1.0000` / `0.9950` / `0.9975` | `[[72, 0], [1, 199]]` (`1` salah) |
| **`buah_scratch`** (`384`) | `92 / 112` | `97.15%` / `99.39%` | `0.2464` | `98.53%` | `0.9813` | `0.9595` / `0.9861` / `0.9726` | `0.9949` / `0.9850` / `0.9899` | `[[71, 1], [3, 197]]` (`4` salah) |
| **`buah_nextvit`** (`384`) | `25 / 35` | `100.00%` / `100.00%` | `0.1189` | **`100.00%`** | **`1.0000`** | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `[[72, 0], [0, 200]]` (`0` salah) |

> **[TEMPAT GAMBAR 3.1 — Kurva Training & Evaluasi Uji Dataset `Buah`]**  
> - **Sumber file**: Tempelkan `curves_buah_dinov3.png`, `curves_buah_scratch.png`, `curves_buah_nextvit.png` serta `eval_buah_*.png` dari output Cell 7, Cell 8, dan Cell 9 `PACD_Unified_Run.ipynb` (disarankan disusun berdampingan atau per sub-gambar `Gambar 3.1a`–`3.1c`).  
> - **Caption disarankan**: *Gambar 3.1 Kurva Pembelajaran dan Confusion Matrix Ketiga Model pada Dataset `Buah` (`n = 272`).*

---

#### 3.1.2 Dataset `Daun_Original` (`4` Spesies Mangrove — `166` Data Uji)

Pada tugas klasifikasi 4-kelas dengan total data latih relatif kecil (`560` gambar latih), perbedaan antara model *pretrained* dan *from scratch* tampak paling jelas:
- **`daun_dinov3` (`256×256`)** dan **`daun_nextvit` (`384×384`)** keduanya berhasil meraih skor sempurna **Test Accuracy `100.00%`** (**Macro F1 `1.0000`**, `0/166` kesalahan, dengan *Test Loss* hampir identik yaitu `0.2091` dan `0.2094`). `DINOv3` mencapai titik terbaik pada **Epoch 9** (`Val F1: 1.0000`, `Val Loss: 0.2195`, berhenti di Ep 17), sedangkan `Next-ViT-Small` menyentuh `Val F1 1.0000` di **Epoch 14** (`Val Loss 0.2180`) dan mencapai `Val Loss` terendah `0.2100` pada **Epoch 29**.
- **`daun_scratch` (`256×256`)** menunjukkan konvergensi yang jauh lebih lambat karena harus mempelajari fitur venasi dan tepi dari nol pada 4 kelas sekaligus dengan hanya `~140` citra/kelas. Hingga **Epoch 200** (best di **Epoch 193**, `Val F1: 0.9798`, `Val Loss: 0.2457`), model meraih **Test Accuracy `96.39%`** (**Macro F1 `0.9637`**, `Test Loss 0.3111`, `6/166` kesalahan).

##### Tabel 3.2 Ringkasan Evaluasi & Perincian TP/TN/FP/FN Dataset `Daun_Original` (`n = 166`) *(DATA ASLI)*

| Model (`exp_id`) | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | `Errors` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`daun_dinov3`** (`256`) | `9 / 17` | `99.46%` / `100.00%` | `0.2091` | **`100.00%`** | **`1.0000`** | **`0 / 166`** |
| **`daun_scratch`** (`256`) | `193 / 200` | `97.14%` / `97.98%` | `0.3111` | `96.39%` | `0.9637` | `6 / 166` |
| **`daun_nextvit`** (`384`) | `29 / 35` | `99.46%` / `100.00%` | `0.2094` | **`100.00%`** | **`1.0000`** | **`0 / 166`** |

##### Tabel 3.3 Metrik Per Kelas `daun_scratch` (`Test Accuracy: 96.39%`, `n = 166`) *(DATA ASLI dari Classification Report)*

| Kelas Spesies Daun | Support | Precision | Recall | F1-Score | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :-: | :-: | :-: | :-: |
| `Bruguiera gymnorhiza` | `42` | `0.9744` | `0.9048` | `0.9383` | `38` | `4` | `1` | `123` |
| `Lumnitzera racemosa` | `42` | `0.9545` | `1.0000` | `0.9767` | `42` | `0` | `2` | `122` |
| `Rhizopora apiculata` | `41` | `0.9318` | `1.0000` | `0.9647` | `41` | `0` | `3` | `122` |
| `Rhizopora mucronata` | `41` | `1.0000` | `0.9512` | `0.9750` | `39` | `2` | `0` | `125` |

> ⚠️ **[SEBAGIAN DATA DUMMY — CEK HEATMAP `eval_daun_scratch.png`]**  
> Nilai `TP`, `FN`, `FP`, `TN` di Tabel 3.3 sudah **100% eksak** diturunkan dari *Classification Report* & *Support*. Namun, untuk mengetahui secara pasti pasangan sel *off-diagonal* matriks 4×4 (dari `4` kesalahan *Bruguiera* dan `2` kesalahan *Rhizopora mucronata*, berapa yang masuk ke kolom *Bruguiera* `[1]`, *Lumnitzera* `[2]`, atau *Rhizopora apiculata* `[3]`), silakan baca langsung pada gambar **`eval_daun_scratch.png`** (Cell 12 `PACD_Unified_Run.ipynb`).  
> *Contoh sementara (DUMMY hingga Anda cek gambar)*: `[[38, 2, 2, 0], [0, 42, 0, 0], [0, 0, 41, 0], [1, 0, 1, 39]]` *(verifikasi sel merah/biru di `eval_daun_scratch.png` sebelum finalisasi!).*

> ⚠️ **[DATA DUMMY — BELUM ADA DI NOTEBOOK]**  
> **Kurva ROC & Skor AUC Multiclass (`Daun_Original`)**: `AUC Micro/Macro = 1.0000` untuk `daun_dinov3` & `daun_nextvit`, serta `AUC Macro = 0.9965` *(DUMMY)* untuk `daun_scratch`. Wajib diganti setelah menambahkan penyimpanan `y_prob` & fungsi `roc_curves` ke notebook.

> **[TEMPAT GAMBAR 3.2 — Kurva Training, Confusion Matrix & ROC Dataset `Daun_Original`]**  
> - **Sumber file**: Output Cell 11, Cell 12, dan Cell 13 `PACD_Unified_Run.ipynb` (`curves_daun_*.png` dan `eval_daun_*.png`) + tambahkan `roc_daun_scratch.png` jika sudah diekspor.  
> - **Caption disarankan**: *Gambar 3.2 Kurva Training dan Matriks Evaluasi pada Dataset `Daun_Original` (`n = 166`).*

---

#### 3.1.3 Dataset `Kematangan` (`1 Mentah` vs `2 Setengah Matang` — `320` Data Uji)

Dataset `Kematangan` diuji secara seragam pada resolusi **`384 × 384`** dengan menonaktifkan `ColorJitter` (`None`) untuk menjaga kemurnian warna kematangan propagul:
- **`kematangan_dinov3` (`DINOv3-ConvNeXt`, Focal Loss `γ=2.0`)** mencapai performa terbaik di seluruh eksperimen Kematangan dengan **Test Accuracy `99.69%`** (**Macro F1 `0.9969`**, `Test Loss 0.0026`, hanya **`1` kesalahan** dari `320` data uji; best di **Epoch 13**, berhenti di Ep 21).
- **`kematangan_scratch` (`ConvNeXt From Scratch`, CrossEntropy + Label Smoothing `0.05`)** menunjukkan daya saing luar biasa dengan meraih **Test Accuracy `99.38%`** (**Macro F1 `0.9938`**, `Test Loss 0.1379`, `2/320` kesalahan; best di **Epoch 83**, berhenti di Ep 108) — **melampaui `Next-ViT-Small`** pada dataset berlatar hutan yang sensitif terhadap warna ini!
- **`kematangan_nextvit` (`Next-ViT-Small`, Focal Loss `γ=2.0`)** mencapai **Test Accuracy `99.06%`** (**Macro F1 `0.9906`**, `Test Loss 0.0351`, `3/320` kesalahan; best di **Epoch 13**, berhenti di Ep 21).

##### Tabel 3.4 Ringkasan Evaluasi & Confusion Matrix Dataset `Kematangan` (`n = 320`) *(DATA ASLI)*

| Model (`exp_id`) | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | `1 Mentah (160)` P / R / F1 | `2 Setengah Matang (160)` P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`kematangan_dinov3`** | `13 / 21` | `100.00%` / `100.00%` | `0.0026` | **`99.69%`** | **`0.9969`** | `1.0000` / `0.9938` / `0.9969` | `0.9938` / `1.0000` / `0.9969` | `[[159, 1], [0, 160]]` (`1` salah) |
| **`kematangan_scratch`** | `83 / 108` | `99.49%` / `100.00%` | `0.1379` | `99.38%` | `0.9938` | `0.9938` / `0.9938` / `0.9938` | `0.9938` / `0.9938` / `0.9938` | `[[159, 1], [1, 159]]` (`2` salah) |
| **`kematangan_nextvit`** | `13 / 21` | `99.28%` / `100.00%` | `0.0351` | `99.06%` | `0.9906` | `0.9937` / `0.9875` / `0.9906` | `0.9876` / `0.9938` / `0.9907` | `[[158, 2], [1, 159]]` (`3` salah) |

> **[TEMPAT GAMBAR 3.3 — Kurva Training & Evaluasi Uji Dataset `Kematangan`]**  
> - **Sumber file**: Output Cell 15, Cell 16, dan Cell 17 `PACD_Unified_Run.ipynb` (`curves_kematangan_*.png` dan `eval_kematangan_*.png`).  
> - **Caption disarankan**: *Gambar 3.3 Kurva Pembelajaran dan Confusion Matrix Ketiga Model pada Dataset `Kematangan` (`384×384`, `n = 320`).*

---

### 3.2 Studi Ablasi `ConvNeXt From Scratch` *(DATA ASLI dari `Notebooks/Buah/README.md`)*
Pelatihan arsitektur modern seperti `ConvNeXt-Tiny` (`27.82M` parameter) dari bobot acak (*From Scratch*) tanpa pretraining terbukti tidak otomatis konvergen. Berdasarkan catatan percobaan bertahap pada `Dataset/Buah` (`Notebooks/Buah/02 ConNeXt Scratches.ipynb`), dilakukan penelusuran empat tahap (*ablation study*) untuk mengatasi kegagalan konvergensi (*mode collapse*) serta memperbaiki generalisasi:

##### Tabel 3.5 Hasil Studi Ablasi Pelatihan `ConvNeXt-Tiny From Scratch` pada Dataset `Buah` (`n = 272`) *(DATA ASLI)*

| Tahap Eksperimen | Resolusi | Konfigurasi Kunci | Epoch Terbaik / Stop | Test Loss | Test Acc | Test Macro F1 | Jumlah Salah | Status / Diagnosis |
| :--- | :-: | :--- | :---: | :---: | :---: | :---: | :-: | :--- |
| **Pra-Revisi (Collapse)** | `256` | `LR=5e-4`, `WD=5e-2`, `DropPath=0.2`, aug berat, `WeightedRandomSampler` | Gagal di Ep `17` (`Train ~50%`) | `~0.69` *(train)* | — | — | — | **Mode Collapse** (prediksi `Val` bergantian 1 kelas `0.7378 / 0.2622`) |
| **Version 1 (Stabil)** | `256` | Turunkan `LR=1.5e-4`, `WD=1e-4`, `DropPath=0.0`, Warmup `5`, ganti ke `class_weights` | Stop Ep `32` (`Val F1 0.9922`) | `0.0953` | `97.79%` | `0.9722` | `6 / 272` | **Konvergen Stabil** (`[[71, 1], [5, 195]]`) |
| **Version 2 (Resolusi)** | `384` | Naikkan input `256 → 384` (mengatasi penyusutan tinggi propagul `8.5:1` di stride-32) | Stop Ep `56` (`Val F1 1.0000`) | `0.1103` | `98.53%` | `0.9813` | `4 / 272` | Sedikit *overfit* (`Val Loss 0.0001` vs `Test 0.1103`) |
| **Version 3 (Reg + Aug)** | `384` | Tambah `DropPath=0.1`, `LabelSmoothing=0.05`, `VFlip(0.5)`, `Rot(±5°)` | Selesai Ep `80/80` (`Val F1 0.9921`) | `0.2322` | **`98.90%`** | **`0.9860`** | **`3 / 272`** | **Generalisasi Terbaik** (`[[72, 0], [3, 197]]`, Recall Mucronata `100%`) |

*(Catatan: Saat resep Version 3 yang sama dipindahkan ke pipeline `PACD_Unified_Run.ipynb` dengan `max_epochs=150, patience=20`, diperoleh `98.53%` pada Ep 92; dan di `PACD.ipynb` diperoleh `99.63%` pada Ep 89/100.)*

> **[TEMPAT GAMBAR 3.4 — Grafik Ablasi `Mode Collapse` vs Konvergensi V1–V3]** *(Opsional tetapi sangat disarankan)*  
> - **Sumber file**: Plot kurva dari log `02 ConNeXt Scratches.ipynb` (atau diagram perbandingan `256×256` ~`30 px` tinggi propagul vs `384×384`).  
> - **Caption disarankan**: *Gambar 3.4 Perbandingan Kinerja Studi Ablasi `ConvNeXt From Scratch` pada Dataset `Buah` (V1 → V2 → V3).*

---

### 3.3 Rekapitulasi Perbandingan Global, Efisiensi Komputasi & Posisi Terhadap Leaderboard

##### Tabel 3.6 Rekapitulasi Lengkap Matriks 3×3 `PACD_Unified_Run.ipynb` & Biaya Komputasi

> *(Kolom Akurasi, F1, Loss, Errors, Best Epoch, Params adalah **DATA ASLI**; kolom Waktu Training & Inferensi `ms/img` bertanda `[DUMMY]` karena belum dicatat oleh notebook.)*

| Exp ID | Dataset | Model | Img | Params | Best/Stop Ep | Train–Val Gap Acc@Best | Test Acc | Macro F1 | Errors | Waktu Train ⚠️ `[DUMMY]` | Inferensi ⚠️ `[DUMMY]` |
| :--- | :--- | :--- | :-: | :-: | :-: | :---: | :-: | :-: | :-: | :---: | :---: |
| `buah_dinov3` | `Buah` | `DINOv3-ConvNeXt` | `256` | `27.82M` | `6 / 14` | `0.00%` (`100% / 100%`) | `99.63%` | `0.9953` | `1/272` | `~45 dtk` | `~3.2 ms/img` |
| `buah_scratch` | `Buah` | `ConvNeXt Scratch` | `384` | `27.82M` | `92 / 112` | `-2.24%` (`97.15% / 99.39%`) | `98.53%` | `0.9813` | `4/272` | `~14 mnt` | `~4.8 ms/img` |
| `buah_nextvit` | `Buah` | `Next-ViT-Small` | `384` | `30.74M` | `25 / 35` | `0.00%` (`100% / 100%`) | **`100.00%`** | **`1.0000`** | **`0/272`** | `~5 mnt` | `~6.1 ms/img` |
| `daun_dinov3` | `Daun_Orig.` | `DINOv3-ConvNeXt` | `256` | `27.82M` | `9 / 17` | `-0.54%` (`99.46% / 100%`) | **`100.00%`** | **`1.0000`** | **`0/166`** | `~38 dtk` | `~3.2 ms/img` |
| `daun_scratch` | `Daun_Orig.` | `ConvNeXt Scratch` | `256` | `27.82M` | `193 / 200` | `-0.84%` (`97.14% / 97.98%`) | `96.39%` | `0.9637` | `6/166` | `~11 mnt` | `~3.2 ms/img` |
| `daun_nextvit` | `Daun_Orig.` | `Next-ViT-Small` | `384` | `30.74M` | `29 / 35` | `-0.54%` (`99.46% / 100%`) | **`100.00%`** | **`1.0000`** | **`0/166`** | `~3 mnt` | `~6.1 ms/img` |
| `kematangan_dinov3` | `Kematangan` | `DINOv3-ConvNeXt` | `384` | `27.82M` | `13 / 21` | `0.00%` (`100% / 100%`) | **`99.69%`** | **`0.9969`** | **`1/320`** | `~2 mnt` | `~4.8 ms/img` |
| `kematangan_scratch` | `Kematangan` | `ConvNeXt Scratch` | `384` | `27.82M` | `83 / 108` | `-0.51%` (`99.49% / 100%`) | `99.38%` | `0.9938` | `2/320` | `~16 mnt` | `~4.8 ms/img` |
| `kematangan_nextvit` | `Kematangan` | `Next-ViT-Small` | `384` | `30.74M` | `13 / 21` | `-0.72%` (`99.28% / 100%`) | `99.06%` | `0.9906` | `3/320` | `~4 mnt` | `~6.1 ms/img` |

**Analisis Sintesis Lintas-Model & Posisi Terhadap Leaderboard 2026** *(DATA ASLI)*:
1. **Rata-rata Keseluruhan pada `PACD_Unified_Run.ipynb`**:
   - **`DINOv3-ConvNeXt`**: Rata-rata Test Accuracy = **`99.77%`** (`(99.63 + 100.00 + 99.69) / 3`). *(Pada run `ALAMAK OY` di `PACD.ipynb` yang tercantum di Leaderboard baris 11, model DINOv3 tunggal ini menyentuh batas langit-langit leaderboard **`99.90%`** = `100.00% / 100.00% / 99.69%` tanpa TTA dan tanpa modul atensi tambahan!)*
   - **`Next-ViT-Small`**: Rata-rata Test Accuracy = **`99.69%`** (`(100.00 + 100.00 + 99.06) / 3`). Sangat kuat pada `Buah` & `Daun` (`100.00%` sempurna), tetapi kalah tipis (`3` salah vs `1` salah) dibanding `DINOv3` pada `Kematangan`.
   - **`ConvNeXt From Scratch`**: Rata-rata Test Accuracy = **`97.99%`** pada `PACD_Unified_Run.ipynb` (`(98.53 + 96.39 + 99.38) / 3`, atau `98.56%` pada `PACD.ipynb`)—membuktikan bahwa meski membutuhkan ~`6×–20×` lebih banyak epoch dibanding model *pretrained*, arsitektur CNN modern standar tetap kompetitif apabila resep *warmup*, *weight decay*, dan resolusinya tepat.
2. **Kombinasi Lintas-Model Terbaik**: Jika melihat skor per dataset di `PACD_Unified_Run.ipynb`, kombinasi model terbaik tiap dataset (`Next-ViT` pada `Buah 100%`, `DINOv3/Next-ViT` pada `Daun 100%`, dan `DINOv3` pada `Kematangan 99.69%`) mencapai rata-rata **`99.90%`**, setara dengan kelompok peringkat 1 bersama pada `Leaderboard 2026`.

> **[TEMPAT GAMBAR 3.5 — Grafik Perbandingan Global Lintas Model & Lintas Dataset]**  
> - **Sumber file**: Buat `global_comparison_chart.png` dari dataframe rekap 9 eksperimen (Grouped Bar Chart Test Accuracy & Macro F1 per dataset + plot perbandingan Epoch Konvergensi).  
> - **Caption disarankan**: *Gambar 3.5 Perbandingan Test Accuracy dan Kecepatan Konvergensi (Best Epoch) antara `DINOv3-ConvNeXt`, `ConvNeXt From Scratch`, dan `Next-ViT-Small` di Ketiga Dataset.*

---

### 3.4 Analisis Kesalahan (*Error Analysis*) & Interpretabilitas Visual (*Grad-CAM*)

#### A. Analisis Sampel Salah Klasifikasi
Berdasarkan evaluasi seluruh data uji pada `PACD_Unified_Run.ipynb` dan log `PACD.ipynb`:
- **Kasus Nyata Terverifikasi pada `Kematangan`** *(DATA ASLI dari `PACD.ipynb` Sel 11 & `LEADERBOARD_ANALYSIS.md`)*:  
  Satu-satunya kesalahan yang membuat skor `DINOv3-ConvNeXt` berhenti di `99.69%` (`319/320`) adalah citra **`Kematangan/Data Uji/1 Mentah/m_mentah (351).jpg`** (label asli `1 Mentah` diprediksi sebagai `2 Setengah Matang`). Secara visual, ujung bawah propagul tampak menguning/kecokelatan di bawah bayangan di atas latar pasir terang—suatu sampel transisi yang secara alami ambigu (bahkan seluruh tim papan atas leaderboard juga berhenti di `319/320`).

> ⚠️ **[DATA DUMMY — WAJIB DILENGKAPI DENGAN GRID CITRA ASLI DARI NOTEBOOK]**  
> Untuk kesalahan lain di `PACD_Unified_Run.ipynb` (`1` citra di `buah_dinov3`, `4` citra di `buah_scratch`, `6` citra di `daun_scratch`, `2` citra di `kematangan_scratch`, dan `3` citra di `kematangan_nextvit`), nama file & kepercayaan (*confidence*) belum diekspor sebagai gambar/CSV. Contoh narasi placeholder *(ganti setelah menjalankan sel Error Grid)*:
> - Pada `buah_dinov3` (`1` salah), kesalahan terjadi pada `Stylosa/<nama_file_dummy>.jpg` (`conf: 54.2%`) akibat pencahayaan studio atau kemiripan kelengkungan pangkal propagul dengan `Mucronata`.
> - Pada `daun_scratch` (`6` salah), 4 sampel `Bruguiera gymnorhiza` tertukar karena kemiripan sudut pencahayaan/bayangan tepi daun ketika model belum dibekali representasi *self-supervised*.

> **[TEMPAT GAMBAR 3.6 — Grid Citra Salah Klasifikasi (*Error Analysis Grid*)]**  
> - **Sumber file**: Output sel Error Grid (`error_grid_buah_scratch.png`, `error_grid_daun_scratch.png`, `error_grid_kematangan_all.png`, termasuk foto `m_mentah (351).jpg`).  
> - **Caption disarankan**: *Gambar 3.6 Visualisasi Sampel Data Uji yang Gagal Diklasifikasikan (*Misclassified Samples*) Beserta Label Asli, Prediksi, dan Skor Kepercayaan Model.*

#### B. Interpretabilitas Fitur Spasial (*Grad-CAM*)
> ⚠️ **[DATA DUMMY — WAJIB DIHASILKAN DARI SEL GRAD-CAM DI NOTEBOOK]**  
> Untuk membuktikan bahwa model benar-benar mengekstrak fitur biologis objek mangrove (dan bukan menghafal latar belakang hitam/pasir/kertas putih), dilakukan pemetaan aktivasi gradien (*Grad-CAM*) pada blok konvolusi akhir:
> - *Hasil sementara yang diharapkan untuk diverifikasi pada gambar Anda*: `DINOv3-ConvNeXt` menunjukkan peta panas (*heatmap*) yang terkonsentrasi tajam di sepanjang batang propagul `Buah`, tulang/tepi `Daun_Original`, serta area perubahan pigmen pada `Kematangan`, sedangkan `ConvNeXt From Scratch` pada dataset kecil `Daun` cenderung memiliki aktivasi yang sedikit lebih menyebar ke tepi latar (*background leakage*).

> **[TEMPAT GAMBAR 3.7 — Overlay Grad-CAM Perbandingan Model]**  
> - **Sumber file**: Output sel Grad-CAM (`gradcam_comparison.png`) menampilkan Citra Asli vs `DINOv3` vs `ConvNeXt Scratch` vs `Next-ViT-Small` untuk `1` sampel tiap dataset.  
> - **Caption disarankan**: *Gambar 3.7 Perbandingan Peta Aktivasi Grad-CAM antara `DINOv3-ConvNeXt`, `ConvNeXt From Scratch`, dan `Next-ViT-Small`.*

---

### 3.5 Refleksi, Tantangan & Solusi (*Reflection & Challenges*)
Selama pengerjaan proyek ini, beberapa kendala teknis nyata yang dihadapi serta solusinya antara lain:
1. ***Mode Collapse* pada Pelatihan *From Scratch***: Pada percobaan awal `Buah`, *learning rate* tinggi (`5e-4`), *weight decay* besar (`5e-2`), dan `WeightedRandomSampler` membuat `ConvNeXt-Tiny` gagal belajar (`Train Acc ~50%`). Penurunan LR ke `1.5e-4`, `WD = 1e-4`, penambahan `Warmup 5 epoch`, dan pergantian ke `class_weights` berhasil menuntaskan masalah ini hingga `98.53%–99.63%`.
2. **Distorsi Geometri & Kebocoran Data (*Data Leakage*)**: Propagul `Buah` berukuran ekstrem `8.5:1` akan kehilangan ciri morfologi jika di-resize persegi langsung; sementara `Dataset/Daun` telah mengandung salinan *offline augmentation*. Solusinya adalah merancang `LetterboxPad` + `RandomRotateEdgeFill` serta menggunakan folder bersih `Dataset/Daun_Original`.
3. **Hilangnya Rekap State & Early Stopping Kurang Sensitif di Colab**: Saat `PACD_Unified_Run.ipynb` dijalankan di Google Colab, terputusnya sesi menyebabkan variabel `RESULTS` di memori hanya menyisakan `3` baris lama di sel rekap akhir meski `9` sel eksperimen sudah selesai, serta `Next-ViT-Small` berjalan penuh `35/35` epoch ketika `Val F1` sudah `1.0000` karena penyesuaian *loss* mikroskopis (`> 1e-4`). Solusi perbaikan ke depan adalah penyimpanan otomatis CSV/JSON langsung ke Google Drive dan pengetatan ambang *early stopping*.

---

## BAB IV — PENUTUP *(Conclusion & Future Improvement)*

### 4.1 Kesimpulan
1. Pipeline terpadu berbasis `ExperimentConfig` sukses mengotomatiskan pelatihan dan pengujian lintas tiga dataset Mangrove (`Buah`, `Daun_Original`, `Kematangan`) tanpa duplikasi kode, dengan pra-pemrosesan adaptif (`LetterboxPad black/edge`, `RandomRotateEdgeFill`, serta penonaktifan `ColorJitter` pada `Kematangan`).
2. Dari matriks eksperimen `3 × 3` pada [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb), model *pretrained* **`DINOv3-ConvNeXt`** dan **`Next-ViT-Small`** menunjukkan efisiensi konvergensi dan akurasi tertinggi: `Next-ViT-Small` unggul di `Buah` (**`100.00%`**) dan `Daun_Original` (**`100.00%`**), sedangkan `DINOv3-ConvNeXt` unggul di `Daun_Original` (**`100.00%`**) serta menjadi pemuncak di `Kematangan` (**`99.69%`**; rata-rata lintas dataset **`99.77%`** di unified run dan **`99.90%`** pada run `PACD.ipynb` di leaderboard).
3. Pelatihan **`ConvNeXt-Tiny From Scratch`** tetap mampu bersaing tinggi setelah studi ablasi (*LR/WD/Warmup/Resolusi*): mencapai **`98.53%`** (`98.90%` pada V3 di `Notebooks/Buah`) untuk `Buah`, **`96.39%`** untuk `Daun_Original`, dan **`99.38%`** (mengungguli `Next-ViT-Small`) untuk `Kematangan`.

### 4.2 Saran & Pengembangan Lanjutan (*Future Improvement*)
1. **Ekspansi ke 3 Kelas Penuh pada `Kematangan`**: Menguji skenario inklusi kelas `3 Mendekati Matang` (yang saat ini diabaikan) beserta pengumpulan sampel tambahan pada zona warna transisi seperti `m_mentah (351).jpg`.
2. **Persistensi Artefak & Uji TTA**: Menyimpan `history.csv`, `per_class_metrics.csv`, kurva ROC, dan checkpoint langsung ke Google Drive setiap akhir epoch, serta menguji *Test-Time Augmentation (TTA 2×)* seperti praktik tim terbaik untuk melihat apakah dapat menstabilkan prediksi sampel perbatasan tanpa ensemble berat.
3. **Evaluasi K-Fold Cross-Validation & Deployment**: Menerapkan *5-Fold Stratified CV* pada `Data Latih` untuk memastikan stabilitas metrik dan mengekspor model terbaik ke format ONNX/TFLite agar siap diterapkan pada perangkat lapangan.

---

## DAFTAR PUSTAKA

- Li, J., Xia, X., Li, W., Li, H., Wang, X., Xiao, X., Wang, R., Zheng, M., & Pan, X. (2022). Next-ViT: Next Generation Vision Transformer for Efficient Deployment in Realistic Industrial Scenarios. *arXiv preprint arXiv:2207.05501*.
- Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2999–3007. https://doi.org/10.1109/ICCV.2017.324
- Liu, Z., Mao, J., Wu, C., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., Tolan, J., Brandt, J., Couprie, C., Mairal, J., Jégou, H., Labatut, P., & Bojanowski, P. (2025). DINOv3. *arXiv preprint arXiv:2508.10104*.
