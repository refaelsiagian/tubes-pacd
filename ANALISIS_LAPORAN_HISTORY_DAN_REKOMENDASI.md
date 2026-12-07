# Analisis Seluruh Laporan `.pdf` di Folder `history/` & Saran Struktur Laporan untuk Proyek PACD 2026

Dokumen ini menganalisis seluruh **17 file `.pdf`** di folder `history/` (`16` laporan tugas besar PACD 2025 + `1` file non-PACD yang ikut terunggah), membedah mazhab struktur laporan yang digunakan angkatan tahun lalu, kelengkapan komponen visual/metrik, hingga kesalahan dokumentasi yang sering terjadi. Pada bagian paling bawah, disusun **rancangan struktur laporan lengkap untuk kasus proyek Mangrove Anda** (`Buah`, `Daun_Original`, `Kematangan` × `DINOv3-ConvNeXt`, `ConvNeXt From Scratch`, `Next-ViT-Small`) yang **terhubung langsung 1:1 dengan output artefak dari `.ipynb`** pada [ANALISIS_IPYNB_HISTORY_DAN_REKOMENDASI.md](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/ANALISIS_IPYNB_HISTORY_DAN_REKOMENDASI.md).

---

## 1. Inventaris & Pemetaan Seluruh File `.pdf` (`history/`)

Dari pemeriksaan MD5 dan pembacaan halaman seluruh 17 file `.pdf`, tidak ada duplikat biner identik, namun terdapat **1 file non-PACD**, **1 pasangan revisi**, dan **1 file salah nama kelompok**:

| No | Nama File PDF | Hal | Kelompok / Penulis | Padanan `.ipynb` | Mazhab Struktur | Catatan Penting & Kesesuaian Isi |
| :-: | :--- | :-: | :--- | :--- | :--- | :--- |
| 1 | `FinalProject_PerilakuOrganisasi_Kelompok1.pdf (1).pdf` | `22` | Kelompok 1 (Perilaku Org.) | *Tidak ada* | Studi Kasus Non-IT | **Outlier Non-PACD**: Laporan mata kuliah Perilaku Organisasi T.A. 2026/2027 (PT SNP Relabel Biskuit). Diabaikan dari analisis template PACD. |
| 2 | `Kelompok Persentase AKG - PACD.pdf` | `18` | Kelompok Persentase AKG | `final_mobilenetv2 (1).ipynb` | **BAB I–III** (tanpa BAB IV) | `MobileNetV2` (`90.71%` → `97.76%` TTA 24×); menonjolkan perbandingan No-TTA vs TTA & cek overfitting gap. |
| 3 | `LAPORAN PACD KELOMPOK 11.pdf` | `14` | Kelompok 11 | `Source Code Kelompok 11.ipynb` | **Template A** (`BAB I–IV`) | `EfficientNetB3` PyTorch (`97.12%`); sangat rapi memanfaatkan 10 gambar/tabel hasil ekspor notebook (termasuk ROC & CM count+`%`). |
| 4 | `LAPORAN PACD KELOMPOK ELDIVO.pdf` | `17` | Kelompok ELDIVO (Draft) | `klasifikasi_efficientnet_b2.ipynb` & `klasifikasi_ensemble_learning.ipynb` | **Template B** (Bagian `1–5`) | Versi lebih awal: CM menunjukkan `88/92/103` (`90.7%`). |
| 5 | `LAPORAN PACD KELOMPOK ELDIVO UPDATE.pdf` | `17` | Kelompok ELDIVO (Update) | Sama | **Template B** (Bagian `1–5`) | Memperbarui CM ke `91/100/103` (`94.23%`), namun teks narasi masih menyebut `93,59%` dan tabel 3B memakai support validation (`77/78/94`). |
| 6 | `LAPORAN PROJECT PACD REVISI.pdf` | `25` | KATA KIFA BISMILLAH A | `2.EfficientNet_Acc_0.98.ipynb` | **Template A** (`BAB I–IV`) | `EfficientNetB3` (`98%`); salah satu laporan paling panjang & lengkap (25 hal.) dengan alur dataset, training 2-stage, dan evaluasi lengkap. |
| 7 | `Laporan Akhir_Kelompok KATA KIFA BISMILLAH A.pdf` | `23` | **Kelompok NaRaNiy** *(filename tertukar)* | `Percobaan VGG + MobileNet(Lebih Rapi).ipynb` | **Template A** (`BAB I–IV`) | Judul file menyebut KATA KIFA, isi sebenarnya **NaRaNiy** (`VGG16` `95.51%` + Hybrid `VGG16+MobileNetV2` `98.72%`) + subbab **`3.4 Percobaan kecil lainnya`** (tabel ablasi). |
| 8 | `Laporan PACD kelompok 9 (umar ga jadi join karena gagal dapat slot 4).pdf` | `19` | Kelompok 9 | `mosquito_ensemble.ipynb` / `_with_graphics.ipynb` | **Template A** (`BAB I–IV`) | Ensemble `MobileNetV2 + MobileNetV3-Small + DenseNet121` + Hard/Soft Voting + TTA (`95.19%` / run ke-2 `92.95%`). |
| 9 | `Laporan PACD-RUBY.pdf` | `17` | Kelompok RUBY | `DenseNet121_mosquito.ipynb` | **Hybrid A/B** (`BAB I–II`) | `DenseNet121` PyTorch (`93.59%`), memadukan header `BAB I Approach & Design` & `BAB II Result & Reflection`. Terdapat *mismatch* antara screenshot CM (`89/102/103 = 94.23%`) dan tabel (`99/102/91 = 93.59%`). |
| 10 | `Laporan PACD.pdf` | `23` | Garuda P. Purba | `Garuda_EfficientNEtB0.ipynb` | **Template B varian** (`1–7` tanpa BAB) | `EfficientNetB0 + Spatial Attention + Focal Loss + OneCycleLR` (`92.31%`); paling menonjol karena menyertakan **6 Grad-CAM overlays**, gap diagnostik (`GOOD FIT`), dan statistik raw vs preprocessed. |
| 11 | `Laporan Project - Kelompok 6 - CEFAR.pdf` | `26` | Kelompok 6 CEFAR | `Project_PACD_Kelompok_CEFAR...ipynb` | **Template A** (`BAB I–IV`) | Laporan terpanjang (26 hal.): Hybrid `VGG16 + EfficientNetB0 + Dual ENEB + MResBlock` (`98.72%`), lengkap sampai uji gambar unggahan eksternal. |
| 12 | `Laporan Proyek - Kelompok 7 SAIA KECE.pdf` | `15` | Kelompok 7 SAIA KECE | `Akurasi 92/96/96,47/98 - SAIA KECE...ipynb` (4 file) | **Template A** (`BAB I–IV`) | Model utama `CNN + VGG19` (`98%`) + **tabel komparasi 4 model** (`MobileNetV3-Large 92%`, `ResNet152V2 96%`, `ResNet50 96.47%`). Ada sedikit inkonsistensi angka abstrak vs tabel 3.3. |
| 13 | `Laporan SKBL Tubes PACD.pdf` | `8` | Sintong, Farhan, Wahyu | *Tidak ada di `history/`* | **Template B** (`1–4` tanpa BAB) | `EfficientNetB4` (`380×380`, `97.12%`). Paling ringkas (8 hal.), tabel bersih tanpa screenshot terminal, namun nomor gambar terduplikasi (`Gambar 1` muncul dua kali). |
| 14 | `Mahabharata_Laporan Akhir_PACD.pdf` | `19` | Kelompok Mahabharata | `ConvNextTiny_Kelompok Mahabharata.ipynb` | **Hybrid A/B** (`BAB I–II`) | Front matter lengkap (`Project Repository`, `Daftar Isi/Gambar/Tabel`) + `BAB I Approach & Design` + `BAB II Result & Reflection` + `Referensi`. **Cacat sinkronisasi**: teks menyebut `384×384` dan salah ketik "Anopheles", sementara screenshot hasil menunjukkan `(224, 224)` dan `92.31%` (berbeda dengan `.ipynb` `94.57%`). |
| 15 | `PACD-Kelompok Incar A.pdf` | `14` | Kelompok Incar A | `ensemble_training incar A.ipynb` | **Template A** (`BAB I–IV`) | Ensemble `Swin-T + EfficientNetV2-S + ConvNeXt-T + 5× TTA` (`97.12%`). Struktur ringkas dan sangat rapi: **Dual CM (Count + `%`)**, tabel `TP/TN/FP/FN`, `Metrics Summary`, dan Daftar Pustaka ber-DOI. |
| 16 | `PACD-KelompokAJA.pdf` | `17` | Kelompok AJA | `AJA_Ensemble...ipynb` & `(with_plot)AJA...ipynb` | **Template B** (`1–3` tanpa BAB) | `VGG16 + ResNet50 + EfficientNetB7` Weighted Ensemble + TTA (`98.40%`). Mencantumkan diagram arsitektur, tabel metrik per-epoch tiap model, kurva gabungan, dan grid visualisasi prediksi warna hijau/merah. |
| 17 | `Tugas Besar PACD - kata sem nama tim nya GRANTLICIOUS dan kita amcoy.pdf` | `17` | GRANTLICIOUS dan kita amcoy | `PACD_Competition.ipynb` | **Template A** (`BAB 1–4`) | `EfficientNetB3` 4-Phase Training (`97%`). Menunjukkan proses iteratif **Phase 1–3 → Phase 4 optimasi**. Terdapat kekeliruan kecil penulisan "Anopheles" (2.2.3) dan `224×224` (2.2.4) yang tidak selaras dengan `EfficientNetB3`/`300×300`. |

---

## 2. Analisis Pola Struktur Laporan di Angkatan 2025

Dari seluruh `16` laporan PACD di atas, struktur penulisan terbagi menjadi **2 mazhab utama** (ditambah varian hibrida):

### 2.1 Mazhab A: Format Akademik Klasik (`BAB I – BAB IV`) — *8 Kelompok*
Dipakai oleh `Kelompok 11`, `KATA KIFA (Revisi)`, `NaRaNiy`, `Kelompok 9`, `Kelompok 6 CEFAR`, `Kelompok 7 SAIA KECE`, `Incar A`, dan `GRANTLICIOUS` (panjang **14–26 halaman**).

Pola kerangkanya konsisten mengikuti alur berikut:
1. **Front Matter**: Halaman Judul / Cover berlogo USU (nama dosen pengampu, anggota + NIM, prodi/tahun) → *(opsional)* Abstrak → Kata Pengantar → Daftar Isi, Daftar Gambar, Daftar Tabel.
2. **BAB I PENDAHULUAN / *Candidate & Project Information***:
   - Identitas Kelompok (nama + NIM).
   - Informasi Proyek & Latar Belakang Domain (urgensi masalah nyamuk / citra medis).
   - **Repository Project** (tabel tautan Dataset Google Drive & Google Colab / Kaggle / GitHub + cara menjalankan).
   - Tujuan Proyek.
3. **BAB II PEMBAHASAN / *Approach & Design***:
   - Library, Tools & Hardware (Colab T4 / CPU lokal / spesifikasi laptop).
   - Deskripsi Dataset, Struktur Folder & **Tabel Data Splitting** (`Train / Val / Test` per kelas) + Sampel Gambar Asli.
   - Preprocessing & Data Augmentation (penjelasan operasi + contoh visual atau potongan kode).
   - Arsitektur Model & **Diagram Arsitektur / Flowchart Sistem End-to-End**.
   - Strategi Training & Tabel Hyperparameter (2-stage Head + Fine-Tuning, Loss, Optimizer, Scheduler, EarlyStopping).
4. **BAB III HASIL & PEMBAHASAN / *Result & Reflection***:
   - Kurva *Training vs Validation Loss & Accuracy* (beberapa menyertakan tabel per-epoch atau analisis *Generalization Gap*).
   - Evaluasi *Test Set*: **Confusion Matrix**, **Classification Report** (`Precision`, `Recall`, `F1-Score`, `Support`), serta analisis kelas mana yang paling sering tertukar.
   - Komparasi Eksperimen / Ablasi (`SAIA KECE`, `NaRaNiy`) & Visualisasi Prediksi / Uji Eksternal / Grad-CAM (`CEFAR`, `Garuda`, `Kelompok 11`).
   - Refleksi, Tantangan/Kendala & *Future Improvement*.
5. **BAB IV PENUTUP** (`Kesimpulan` & `Saran`) + **Daftar Pustaka / Referensi**.

### 2.2 Mazhab B: Format Rubrik Proyek Langsung (`1. Candidate & Project Info → 2. Approach & Design → 3. Result & Reflection`) — *8 Kelompok (termasuk Varian BAB I–II / I–III)*
Dipakai oleh `SKBL` (8 hal.), `AJA` (17 hal.), `ELDIVO` (17 hal.), `Garuda` (numbered `1–7`, 23 hal.), `AKG` (`BAB I–III`, 18 hal.), serta varian **Hybrid BAB I–II** pada `RUBY` (17 hal.) dan `Mahabharata` (19 hal.).

Ciri khas Mazhab B:
- Langsung mengikuti **butir-butir rubrik tugas besar** dari dosen:
  1. `Candidate and Project Information` (Nama proyek, anggota, link repo).
  2. `Approach & Design`: `Pre-processing` (dataset, split, augmentasi) → `Training` (pemilihan model, ukuran input, konfigurasi, TTA/ensemble) → `Testing` → `Technology / Hardware` → `System Architecture`.
  3. `Result & Reflection`: Hasil grafik/CM/metrik, analisis kesalahan, kendala teknis (OOM Colab, limit sesi GPU, kelas mirip), dan `Future Improvement`.
- **Kelebihan**: Padat, langsung menjawab poin penilaian dosen tanpa basa-basi (mis. `SKBL` hanya 8 halaman tapi lengkap).
- **Kekurangan pada beberapa implementasi 2025**: Sebagian tidak memakai Daftar Isi/Gambar/Tabel maupun Daftar Pustaka ilmiah (`AJA`, `ELDIVO`, `SKBL`), sehingga tampak kurang formal dibanding Mazhab A (`Incar A`, `Mahabharata`, `Kelompok 11`, `CEFAR`).

### 2.3 Elemen Terbaik yang Terbukti Menaikkan Kualitas Laporan di 2025
1. **Diagram Arsitektur Sistem yang Jelas** (`Incar A`, `Mahabharata`, `AJA`, `SKBL`, `GRANTLICIOUS`) — memisahkan jalur *Train* (augmentasi + split val), *Val*, dan *Test* (bersih + TTA) secara visual dengan kode warna panah.
2. **Penanda Transisi & Analisis Konvergensi pada Kurva** (`Mahabharata` garis vertikal *Start Fine-Tuning*; `Incar A` log epoch terbaik; `Garuda` & `AKG` metrik eksplisit `Overfitting Gap` / `GOOD FIT`).
3. **Evaluasi Multi-Sudut** (`Incar A` & `Kelompok 11` menggabungkan **CM Count + CM `%`**, tabel **TP/TN/FP/FN per kelas**, serta tabel metrik bersih tanpa *screenshot* terminal gelap yang terpotong).
4. **Tabel Perbandingan / Ablasi** (`NaRaNiy` subbab `3.4 Percobaan kecil lainnya`; `SAIA KECE` tabel komparasi 4 model; `AKG` No-TTA vs TTA 24×; `Kelompok 9` Hard vs Soft vs Soft+TTA).
5. **Visualisasi Sampel Salah / Prediksi & XAI** (`AJA` kotak prediksi warna hijau/merah + confidence; `Garuda` **6 Grad-CAM overlays**; `CEFAR` uji gambar unggahan eksternal).

### 2.4 Enam Kesalahan Dokumentasi di Laporan 2025 yang Wajib Dihindari
1. **Inkonsistensi antara Teks Metode, Screenshot, dan Notebook**:
   - *Mahabharata*: teks menulis input `384×384` dan mengutip akurasi `.ipynb` tidak masuk ke laporan, sementara screenshot di Bab II jelas tercetak `pada resolusi (224, 224)` dan `92.31%` (di `.ipynb` tercatat `384×384`, `94.57%`).
   - *ELDIVO UPDATE*: sudah memperbarui gambar CM ke `91/100/103` (`94.23%`), tetapi paragraf teks masih tertulis `93,59%`.
   - *SAIA KECE*: angka di Abstrak (`94%` / `96.79%`) berbeda dengan tabel isi Section 3.3 (`96.15%` / `96.47%`).
2. **Tertukar Matriks Validasi vs Matriks Testing**: *ELDIVO* 3B menampilkan support `77/78/94` (= `249` data validasi) pada bagian evaluasi uji akhir.
3. **Sisa *Copy-Paste* Nama Kelas Salah**: Baik *Mahabharata* maupun *GRANTLICIOUS* sempat menuliskan nama spesies `"Anopheles"` di bab metode padahal dataset hanya berisi `Aedes aegypti`, `Aedes albopictus`, dan `Culex quinquefasciatus`.
4. **Penomoran Gambar & Tabel Kacau**: *SKBL* memberi label `Gambar 1` dua kali (halaman 2 dan halaman 4), sementara *AJA* melompat kembali ke `Tabel 1` di halaman 17.
5. **Ketergantungan Berlebihan pada *Screenshot* Terminal**: Teks output Colab yang terpotong margin halaman (`Incar A` hal. 10–11 punya celah spasi lebar) terlihat jauh lebih kurang rapi dibanding mengekspor CSV ke tabel Word/LaTeX.
6. **Salah Penamaan File Saat Pengumpulan**: Kasus `Laporan Akhir_Kelompok KATA KIFA BISMILLAH A.pdf` yang isinya Kelompok NaRaNiy dan terselipnya PDF mata kuliah lain (`Perilaku Organisasi`).

---

## 3. Saran Penyusunan Laporan untuk Kasus Anda (PACD 2026: Mangrove Multi-Dataset & Multi-Model)

### 3.1 Mengapa Struktur Laporan Anda Tidak Boleh Sama Persis dengan 2025?
Angkatan 2025 hanya mengerjakan **1 dataset (Nyamuk, 3 kelas)**. Jika Anda memaksakan pola mereka satu-per-satu tanpa penyesuaian, pembaca (dan dosen) akan kebingungan karena Anda memiliki **3 dataset dengan problem berbeda**:
1. **`Buah` (2 kelas imbalance, propagul pipih `~8.5:1`)** — isu utama: *aspect-ratio preservation* (`LetterboxPad` hitam), ketidakseimbangan kelas (`288` vs `800` latih), serta pembelajaran krusial dari *mode collapse* saat *From Scratch* sebelum disetel ke V3 (`Notebooks/Buah/README.md`).
2. **`Daun_Original` (4 kelas spesies mangrove seimbang)** — isu utama: pencegahan *data leakage* (memakai `Daun_Original` bukan folder `Daun/augmented` yang sudah digandakan di disk), `edge` padding + rotasi penuh `180°`, dan klasifikasi multi-kelas yang sangat menonjolkan keunggulan *Pretrained* (`DINOv3` `100.00%` di `256×256`, `Next-ViT-Small` `100.00%` di `384×384`) dibanding *From Scratch* (`96.39%` pada [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb)).
3. **`Kematangan` (2 kelas aktif: `1 Mentah` vs `2 Setengah Matang`)** — isu utama: mengabaikan kelas `3 Mendekati Matang`, `stratify_by_prefix=True`, menjaga **warna asli murni tanpa `ColorJitter`** (`color_jitter=None`) karena kematangan sangat ditentukan oleh warna, dan evaluasi simetris 3 model di `384×384` (`DINOv3` `99.69%`, `ConvNeXt Scratch` `99.38%`, `Next-ViT-Small` `99.06%`).

Oleh karena itu, dengan hadirnya **matriks eksperimen 3×3 lengkap** pada [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb), pendekatan laporan terbaik adalah **Struktur Hibrida Profesional: Kerangka Formal `BAB I–IV` (ala *Incar A / Kelompok 11 / CEFAR*) yang di dalamnya memenuhi seluruh butir rubrik `Approach & Design` + `Result & Reflection` (ala *Mahabharata / Garuda*), dengan Bab III disusun sebagai Matriks Komparatif Simetris `3 Dataset × 3 Model` + Studi Ablasi**.

---

### 3.2 Blueprint Struktur Laporan yang Direkomendasikan (Lengkap + Sumber Artefak `.ipynb`)

Berikut susunan bab, subbab, beserta **asal file output dari `.ipynb`** yang Anda pakai di setiap bagian:

#### Halaman Awal (Front Matter)
- **Cover Resmi** (Judul: *"Klasifikasi Citra Mangrove Multi-Dataset (`Buah`, `Daun`, `Kematangan`) Berbasis Self-Supervised Transfer Learning (`DINOv3-ConvNeXt`), `ConvNeXt From Scratch`, dan `Next-ViT-Small`"*, Dosen Pengampu, Nama & NIM Anggota, Program Studi, Tahun 2026).
- **Project Repository** *(halaman khusus setelah cover seperti Mahabharata)*: Tabel tautan Google Drive Dataset, Notebook Utama (`PACD_Unified_Run.ipynb` / `PACD_Unified.ipynb`), dan link **Leaderboard 2026** jika relevan.
- **Daftar Isi, Daftar Gambar, Daftar Tabel** *(otomatis dari heading/caption Word atau LaTeX agar nomor `Gambar`/`Tabel` tidak lompat seperti kasus `SKBL`/`AJA`)*.

---

#### BAB I — PENDAHULUAN *(Candidate & Project Information)*
- **1.1 Identitas Kelompok & Informasi Proyek**: Tabel anggota tim + NIM, konteks tugas klasifikasi mangrove (`Buah`, `Daun`, `Kematangan`).
- **1.2 Latar Belakang & Rumusan Eksperimen**: Mengapa klasifikasi organ dan tingkat kematangan mangrove menuntut strategi visual berbeda (bentuk memanjang pada propagul, venasi/tepi daun pada `Daun`, warna murni pada `Kematangan`), serta mengapa proyek ini membandingkan **3 paradigma** (*SSL Pretrained* `DINOv3` vs *From Scratch* `ConvNeXt` vs *Hybrid CNN-Transformer* `Next-ViT-Small`).
- **1.3 Tujuan & Ruang Lingkup Proyek**:
  1. Membandingkan konvergensi, akurasi uji, dan efisiensi antara model *Self-Supervised Pretrained* (`convnext_tiny.dinov3_lvd1689m`), *From Scratch* (`convnext_tiny`), dan *Hybrid* (`nextvit_small.bd_in1k_384`).
  2. Merancang pipeline pra-pemrosesan dan augmentasi yang adaptif terhadap karakteristik geometris dan warna masing-masing dataset (`Buah`, `Daun_Original`, `Kematangan`).
  3. Menganalisis kegagalan pelatihan (*mode collapse*), pengaruh resolusi (`256×256` vs `384×384`), serta interpretabilitas fokus model (Grad-CAM & Error Analysis).

---

#### BAB II — PENDEKATAN DAN PERANCANGAN SISTEM *(Approach & Design)*
- **2.1 Lingkungan Komputasi & Pustaka (*Technology & Hardware*)**
  - Tabel spesifikasi CPU, GPU, VRAM, versi Python, PyTorch, `timm` *(diambil otomatis dari **`env_specs.json`** hasil notebook)*.
- **2.2 Akuisisi, Audit Kebocoran Data & Pembagian Dataset (*Dataset & Data Splitting*)**
  - Penjelasan desain krusial: penggunaan `Daun_Original` (menghindari *data leakage* folder `augmented`), pengecualian `3 Mendekati Matang` pada `Kematangan`, dan mekanisme `stratify_by_prefix=True` + `SEED=42`.
  - **Tabel 2.1 Ringkasan Split Dataset (`Train 85% Data Latih / Val 15% Data Latih / Test Data Uji`)** untuk semua kelas di 3 dataset *(dari **`eda_dataset_summary.csv`**)*.
  - **Gambar 2.1 Distribusi Kelas & Sampel Citra Asli Per Dataset** *(dari **`eda_distribution_all_datasets.png`**)*.
- **2.3 Pra-pemrosesan & Augmentasi Adaptif Per Domain (*Preprocessing & Augmentation*)**
  - **Tabel 2.2 Matriks Strategi Preprocessing & Augmentasi Antar-Dataset** (membandingkan `pad_mode=black` vs `edge`, `rotate_deg=5°` vs `180°`, `color_jitter=None` di Kematangan, `balance_mode=sampler` vs `class_weights` vs `none`, serta catatan peran `ApplyCLAHE` jika diuji dalam eksperimen).
  - **Gambar 2.2 Perbandingan Citra Before vs After Preprocessing (`LetterboxPad` & Augmentasi)** *(dari **`preprocess_preview_*.png`**)* — sangat efektif menunjukkan secara visual bahwa buah tidak terdistorsi menjadi gepeng.
- **2.4 Arsitektur Sistem & Pemilihan Model (*System Architecture & Modeling*)**
  - **Gambar 2.3 Diagram Arsitektur Pipeline Terpadu (`ExperimentConfig` → Transform Adaptif → Backbone/Scratch → Eval + XAI)** *(dibuat ulang rapi dengan kode warna jalur Train/Val/Test seperti `AJA`/`Mahabharata`)*.
  - Uraian singkat tiga model: `DINOv3-ConvNeXt-Tiny` (representasi *self-supervised*), `ConvNeXt-Tiny From Scratch` (inisialisasi acak `27.8M` parameter), dan `Next-ViT-Small` (*hybrid CNN + Transformer*).
- **2.5 Strategi Pelatihan, Loss & Optimasi (*Training & Evaluation Protocol*)**
  - **Tabel 2.3 Konfigurasi Hyperparameter Seluruh Eksperimen** *(dari rekap **`config_{exp_id}.json`**)* — mencakup *Differential Learning Rate* (`backbone_lr=2e-5` vs `head_lr=1e-4`), *Warmup + Cosine Annealing*, `grad_clip=1.0`, `CrossEntropyLoss` (`label_smoothing=0.05`) vs `FocalLoss(gamma=2.0)`, dan protokol evaluasi `drop_last=False` pada `Data Uji`.

---

#### BAB III — HASIL, ANALISIS KOMPARATIF & REFLEKSI *(Result & Reflection)*
*(Bagian ini disusun terstruktur per dataset, lalu ditutup dengan analisis lintas-dataset, ablasi, dan refleksi agar alurnya sangat kuat secara ilmiah)*

- **3.1 Hasil & Analisis Matriks 3×3 per Dataset (Menggunakan `curves_*.png`, `eval_cm_*.png`, `per_class_metrics_*.csv` dari [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb))**:
  - **3.1.1 Dataset `Buah` (`Mucronata` vs `Stylosa` — `272` Uji)**:
    - Perbandingan konvergensi & *Generalization Gap*: **`Next-ViT-Small` (`384×384`)** meraih akurasi uji sempurna **`100.00%`** (`0/272` salah, F1 `1.0000`, menyentuh Val Acc `100%` sejak Ep 3 dan berjalan hingga Ep 35), **`DINOv3-ConvNeXt` (`256×256`)** mencapai **`99.63%`** (best Ep 6, `1/272` salah pada `Stylosa`), dan **`ConvNeXt Scratch` (`384×384`)** mencapai **`98.53%`** (best Ep 92, `4/272` salah).
    - Dual Confusion Matrix (Count + `%`) & Tabel Metrik Per Kelas + TP/TN/FP/FN.
  - **3.1.2 Dataset `Daun_Original` (`4` Spesies Mangrove — `166` Uji)**:
    - Sorotan kontras tajam antara model *Pretrained* (**`DINOv3`** `256×256` best Ep 9 & **`Next-ViT-Small`** `384×384` menyentuh Val Acc `100%` di Ep 14 — keduanya mencapai **`100.00%`**, `0/166` salah) melawan **`ConvNeXt Scratch`** (`256×256`, **`96.39%`**, `6/166` salah: Recall `Bruguiera gymnorhiza` `90.48%` dan `Rhizopora mucronata` `95.12%`) beserta kurva ROC/AUC multiclass (`roc_daun_*.png`).
  - **3.1.3 Dataset `Kematangan` (`1 Mentah` vs `2 Setengah Matang` — `320` Uji)**:
    - Perbandingan *fair* di resolusi seragam `384×384`: **`DINOv3`** unggul tertinggi (**`99.69%`**, `1/320` salah, Test Loss `0.0026`), diikuti **`ConvNeXt Scratch`** (**`99.38%`**, `2/320` salah, best Ep 83), dan **`Next-ViT-Small`** (**`99.06%`**, `3/320` salah) — temuan menarik untuk dibahas mengenai efektivitas `FocalLoss` + `color_jitter=None` serta mengapa `DINOv3` dan bahkan `Scratch` sedikit melampaui `Next-ViT` pada dataset sensitif warna ini.
- **3.2 Studi Ablasi & Penanganan Masalah Pelatihan (*Ablation Studies*)** *(Diadaptasi dari `NaRaNiy` Sec 3.4 + catatan real proyek Anda di `Notebooks/Buah/README.md`)*:
  - **Tabel 3.x & Pembahasan**:
    1. Mengapa *From Scratch* mengalami ***Mode Collapse*** pada percobaan awal (`LR=5e-4`, `WD=5e-2`, `drop_path=0.2`, `WeightedRandomSampler`) → dan bagaimana penurunan `LR=1.5e-4`, `WD=1e-4`, serta pergantian ke `class_weights` menstabilkan model hingga **`97.79%`**.
    2. Dampak **Peningkatan Resolusi (`256×256` → `384×384`)** terhadap rasio aspek `8.5:1` pada propagul `Buah` (kesalahan turun dari `6` menjadi `4` citra; `97.79%` → `98.53%`).
    3. Dampak **Regularisasi & Augmentasi Ringan (V2 → V3)** dalam menekan overfitting (`Test Loss` & kesalahan turun menjadi `3` citra / `98.90%`, lalu berlanjut `99.63%` di `PACD.ipynb`).
- **3.3 Rekapitulasi Perbandingan Global & Posisi Terhadap Benchmark *(Cross-Dataset Synthesis)***:
  - **Tabel 3.y Rekapitulasi Performa & Biaya Komputasi Semua Eksperimen** *(dari **`global_leaderboard_summary.csv`**)*: `Exp ID`, `Dataset`, `Model`, `Resolusi`, `Params (M)`, `Best Epoch`, `Train/Val Acc`, `Test Acc (%)`, `Macro F1`, `Test Loss`, `Wrong/Total`, `Waktu Training`, `Inferensi (ms/img)`.
  - **Gambar 3.z Grafik Perbandingan Global** *(dari **`global_comparison_chart.png`**)* + analisis efisiensi (*trade-off* akurasi vs kecepatan konvergensi `DINOv3` vs `Scratch` vs `Next-ViT` serta konteks *Leaderboard PACD 2026*).
- **3.4 Analisis Kesalahan (*Error Analysis*) & Interpretabilitas Visual (*Grad-CAM*)**:
  - **Gambar Error Grid (`error_grid_*.png`)**: Menampilkan citra-citra spesifik yang gagal diprediksi pada [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb) (`1` kesalahan `buah_dinov3`, `4` kesalahan `buah_scratch`, `6` kesalahan `daun_scratch`, serta `1`/`2`/`3` kesalahan pada `kematangan_dinov3`/`scratch`/`nextvit`) dan menjelaskan penyebab visualnya (pencahayaan, kemiripan warna peralihan, atau latar belakang).
  - **Gambar Grad-CAM (`gradcam_*.png`)**: Membandingkan area perhatian `DINOv3` vs `ConvNeXt Scratch` vs `Next-ViT`.
- **3.5 Refleksi, Tantangan & Solusi (*Reflection & Challenges*)**:
  - Tantangan teknis nyata dari proyek Anda: *mode collapse* saat melatih ConvNeXt dari nol di dataset kecil, risiko *data leakage* pada folder teraugmentasi (`Daun`), keterbatasan tinggi fitur propagul pipih saat di-downscale di stride-32, serta batasan GPU/runtime.

---

#### BAB IV — PENUTUP *(Conclusion & Future Improvement)*
- **4.1 Kesimpulan**: Menjawab langsung tiap poin pada Subbab `1.3 Tujuan` menggunakan angka hasil uji akhir (*Test Accuracy*, *Macro F1*, kecepatan epoch, dan efektivitas pipeline).
- **4.2 Saran & Pengembangan Lanjutan (*Future Improvement*)**: Mengikutsertakan kembali kelas `3 Mendekati Matang` (evaluasi 3-kelas penuh `Kematangan`), validasi silang (*K-Fold CV*), pengujian *TTA* seperti kelompok terbaik 2025, serta *quantization/export* ke ONNX/mobile untuk identifikasi lapangan.

#### DAFTAR PUSTAKA / REFERENSI
- Cantumkan referensi primer arsitektur yang benar-benar dipakai di proyek Anda (format APA konsisten lengkap dengan DOI seperti `Incar A` & `Mahabharata`):
  - **ConvNeXt**: Liu et al. (2022), *A ConvNet for the 2020s* (CVPR).
  - **DINOv3**: Siméoni et al. (2025) / Meta AI *DINOv3* (sesuai model `convnext_tiny.dinov3_lvd1689m`).
  - **Next-ViT**: Li et al. (2022), *Next-ViT: Next Generation Vision Transformer for Efficient Deployment in Realistic Industrial Scenarios*.
  - **Focal Loss**: Lin et al. (2017), *Focal Loss for Dense Object Detection* (ICCV).
  - **Grad-CAM**: Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks* (ICCV) — jika menyertakan XAI Grad-CAM.

---

### 3.3 Matriks Pemetaan 1:1 Output Notebook → Laporan

Gunakan tabel ini sebagai **daftar periksa** saat menyempurnakan `PACD_Unified.ipynb` dan menyusun naskah laporan:

| Artefak Output dari Notebook (`.ipynb`) | Masuk ke Bagian Laporan | Fungsi di Laporan |
| :--- | :--- | :--- |
| `env_specs.json` | Bab II (2.1) & Bab III (3.3) | Menjamin akurasi spesifikasi GPU, RAM, PyTorch, `timm`, dan runtime |
| `eda_dataset_summary.csv` & `eda_distribution_all_datasets.png` | Bab II (2.2) | Tabel jumlah sampel per kelas/split + grafik bar + grid citra asli |
| `preprocess_preview_{dataset}.png` | Bab II (2.3) | Bukti visual *LetterboxPad* (black vs edge), rotasi, dan menjaga warna |
| `config_{exp_id}.json` | Bab II (2.5) | Tabel hyperparameter, *loss*, *lr*, *weight decay*, dan parameter model |
| `history_{exp_id}.csv` & `curves_{exp_id}.png` | Bab III (3.1) | Kurva Loss/Acc/F1, perhitungan `Best Epoch`, dan *Overfitting Gap* |
| `eval_cm_{exp_id}.png` & `per_class_metrics_{exp_id}.csv` | Bab III (3.1) | Dual Confusion Matrix (Count & `%`) + Tabel TP/TN/FP/FN + P/R/F1 |
| `roc_{exp_id}.png` | Bab III (3.1.2 / 3.1) | Analisis diskriminasi kelas via kurva ROC & AUC |
| `ablation_summary.csv` | Bab III (3.2) | Tabel bukti studi ablasi *From Scratch* (*collapse* → V1 → V2 → V3) |
| `global_leaderboard_summary.csv` & `global_comparison_chart.png` | Bab III (3.3) | Tabel & grafik rekap seluruh eksperimen lintas dataset & model |
| `error_grid_{exp_id}.png` & `gradcam_{dataset}_comparison.png` | Bab III (3.4) | Analisis kesalahan prediktif + bukti visual fokus perhatian model (XAI) |

---

### 3.4 Checklist Quality Control (Anti-Kesalahan 2025) Sebelum Export ke PDF
1. **Sinkronisasi Ketat Notebook vs Laporan (Krusial pada `PACD_Unified_Run.ipynb`!)**:
   - Di [PACD_Unified_Run.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD_Unified_Run.ipynb), **Sel 19 (`summary_df`) hanya berisi 3 baris dari sesi lama** (di mana `buah_dinov3` tercatat `100.00%` Ep 14), sedangkan **Sel 7–17 berisi 9 eksperimen lengkap** (di mana `buah_dinov3` terbaru meraih `99.63%` Ep 6). Jangan pernah mencampur angka `summary_df` lama, [PACD.ipynb](file:///c:/Users/ACER/Documents/PACD/tubes-pacd/PACD.ipynb) (`buah_scratch` `99.63%`), atau `Notebooks/Buah` (`98.90%`) ke dalam tabel utama tanpa keterangan eksplisit—pastikan seluruh angka tabel utama bersumber dari **satu sumber final yang konsisten** (disarankan hasil `9` sel `PACD_Unified_Run.ipynb` atau *re-run* bersih setelah *upsert CSV* Drive diterapkan).
2. **Jangan Tertukar Split Validation vs Test**: Selalu cantumkan angka *support* di samping persentase (`Buah` test = `272`, `Daun_Original` test = `166`, `Kematangan` test = `320`) sehingga tidak mungkin tertukar dengan *validation set* (`164`, `99`, `175`).
3. **Verifikasi Nama Kelas & Resolusi**: Pastikan tidak ada salah ketik nama spesies (`Mucronata`/`Stylosa`, 4 spesies `Daun`, `1 Mentah`/`2 Setengah Matang`) serta pastikan `img_size` yang tertulis di teks sama persis dengan yang dijalankan di `ExperimentConfig` (`256×256` vs `384×384`).
4. **Cek Penomoran Otomatis Gambar & Tabel**: Gunakan fitur *Caption & Cross-Reference* pada Word / `\label`–`\ref` pada LaTeX supaya tidak terjadi nomor ganda atau nomor melompat.
5. **Gunakan Tabel Terformat, Bukan Screenshot Terminal**: Salin isi `per_class_metrics_{exp_id}.csv` dan `global_leaderboard_summary.csv` ke dalam tabel dokumen agar rapi, tajam saat di-*zoom*, dan mudah dibaca dosen.
