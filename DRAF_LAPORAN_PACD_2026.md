<!--
CATATAN PENULIS (HAPUS BLOK KOMENTAR INI SAAT MEMINDAHKAN KE WORD / LATEX):
1. Draf ini disusun agar 100% BERDIRI SENDIRI sebagai laporan akademik formal tanpa menyebut nama file internal eksperimen maupun peringkat eksternal.
2. Seluruh angka dataset, hyperparameter, waktu latih, inferensi, ROC-AUC, per-class metrics, confusion matrix (termasuk matriks 4×4 Daun), daftar berkas error, dan analisis Grad-CAM untuk seluruh 9 eksperimen (`3 Dataset × 3 Model`) merupakan DATA ASLI dari hasil ekspor (`PACD_2026_Outputs`) dan log eksekusi final notebook (`Klasifikasi_Mangrove`).
3. Hanya bagian identitas kelompok dan tautan repositori yang masih bertanda `⚠️ [DATA DUMMY]` untuk dilengkapi sesuai sesi Anda.
4. Kotak `[TEMPAT GAMBAR X.Y]` menandai posisi penempelan gambar dari folder `PACD_2026_Outputs` ke dokumen akhir.
-->

<div align="center">

**LAPORAN TUGAS BESAR**  
**PEMROSESAN DAN ANALISIS CITRA DIGITAL**

**STUDI KOMPARATIF ARSITEKTUR *SELF-SUPERVISED* `DINOv3-CONVNEXT`, `CONVNEXT-TINY (FROM SCRATCH)`, DAN *HYBRID* `NEXT-VIT-SMALL` PADA KLASIFIKASI CITRA MANGROVE MULTI-DOMAIN**

*(Tempelkan Logo Universitas Sumatera Utara di sini)*

**Disusun Oleh:**  
> ⚠️ **[DATA DUMMY — WAJIB DIGANTI IDENTITAS ASLI ANGGOTA]**  
> - Nama Anggota 1 (`NIM: 231402xxx`)  
> - Nama Anggota 2 (`NIM: 231402xxx`)  
> - Nama Anggota 3 (`NIM: 231402xxx`)  

**Dosen Pengampu:**  
Prof. Dr. Romi Fadillah Rahmat, B.Comp.Sc., M.Sc. *(Sesuaikan apabila berbeda)*

**PROGRAM STUDI S1 TEKNOLOGI INFORMASI**  
**FAKULTAS ILMU KOMPUTER DAN TEKNOLOGI INFORMASI**  
**UNIVERSITAS SUMATERA UTARA**  
**MEDAN**  
**2026**

</div>

---

## REPOSITORI PROYEK *(Project Repository)*

> ⚠️ **[DATA DUMMY — WAJIB DIGANTI TAUTAN ASLI]**

| Komponen | Tautan |
| :--- | :--- |
| **Repositori Dataset Citra Mangrove** | `https://drive.google.com/drive/folders/<ISI_LINK_DRIVE_DATASET>` |
| **Notebook Eksperimen (Google Colab)** | `https://colab.research.google.com/drive/<ISI_LINK_COLAB>` |
| **Repositori Kode Sumber (GitHub)** | `https://github.com/<USERNAME>/<NAMA_REPO>` |

---

## DAFTAR ISI *(Kerangka Dokumen)*

- **BAB I PENDAHULUAN** (`1.1 Informasi Kelompok`, `1.2 Latar Belakang Proyek`, `1.3 Tujuan Proyek`)
- **BAB II PENDEKATAN DAN PERANCANGAN SISTEM (*Approach & Design*)** (`2.1 Lingkungan Komputasi`, `2.2 Deskripsi & Pembagian Dataset`, `2.3 Pra-pemrosesan & Augmentasi Adaptif`, `2.4 Arsitektur Sistem dan Perbandingan Model`, `2.5 Strategi Pelatihan & Protokol Evaluasi`)
- **BAB III HASIL, ANALISIS KOMPARATIF & REFLEKSI (*Result & Reflection*)** (`3.1 Hasil & Evaluasi Matriks 3×3`, `3.2 Studi Ablasi Pelatihan From Scratch`, `3.3 Rekapitulasi Lintas Model & Efisiensi Komputasi`, `3.4 Analisis Kesalahan & Interpretabilitas Visual Grad-CAM`, `3.5 Refleksi, Kendala & Solusi`)
- **BAB IV PENUTUP** (`4.1 Kesimpulan`, `4.2 Saran & Pengembangan Lanjutan`)
- **DAFTAR PUSTAKA**

> *(Catatan format: Aktifkan penomoran otomatis Caption & Insert Table of Figures di Word/LaTeX untuk halaman Daftar Gambar dan Daftar Tabel setelah seluruh ilustrasi dimasukkan.)*

---

## BAB I — PENDAHULUAN

### 1.1 Informasi Kelompok (*Candidate*)
Proyek klasifikasi citra tumbuhan mangrove ini disusun untuk memenuhi Tugas Besar mata kuliah Pemrosesan dan Analisis Citra Digital oleh kelompok berikut:

> ⚠️ **[DATA DUMMY — WAJIB DIGANTI DATA ASLI ANGGOTA]**

| No | Nama Mahasiswa | NIM |
| :-: | :--- | :---: |
| 1 | `[Nama Anggota 1]` | `231402xxx` |
| 2 | `[Nama Anggota 2]` | `231402xxx` |
| 3 | `[Nama Anggota 3]` | `231402xxx` |

### 1.2 Latar Belakang Proyek (*Project Information*)
Ekosistem mangrove memiliki peran ekologis strategis dalam menjaga stabilitas pesisir dan keanekaragaman hayati. Identifikasi spesies serta pemantauan tingkat kematangan propagul secara manual di lapangan memerlukan keahlian taksonomi khusus, memakan waktu lama, dan rentan terhadap subjektivitas pengamat. Pemanfaatan *deep learning* berbasis visi komputer (*computer vision*) menawarkan solusi klasifikasi citra otomatis yang cepat dan konsisten.

Namun, penerapan klasifikasi otomatis pada objek mangrove di dunia nyata menghadapi tiga skenario visual yang sangat berbeda satu sama lain:
1. **Klasifikasi Spesies Buah/Propagul (`Buah`)**: Membedakan *Rhizophora mucronata* (`Mucronata`) dan *Rhizophora stylosa* (`Stylosa`) yang memiliki bentuk memanjang horizontal sangat pipih (rasio aspek sekitar **`8.5 : 1`**) di atas latar studio gelap serta memiliki distribusi jumlah sampel kelas yang tidak seimbang (`360` berbanding `1.000` citra).
2. **Klasifikasi Spesies Daun (`Daun`)**: Membedakan empat spesies mangrove—*Bruguiera gymnorhiza*, *Lumnitzera racemosa*, *Rhizopora apiculata*, dan *Rhizopora mucronata*—dari jumlah data yang relatif terbatas (`825` citra murni) dengan kemiripan bentuk serta pertulangan antar-spesies.
3. **Klasifikasi Tingkat Kematangan Buah (`Kematangan`)**: Membedakan kondisi `Mentah` dan `Setengah Matang` pada citra kondisi lapangan yang memiliki latar belakang kompleks (dedaunan hutan, pasir, serta variasi bayangan) dan sangat bergantung pada keakuratan gradasi pigmen warna alami.

Untuk menguji efektivitas berbagai pendekatan modern pada ketiga karakter citra tersebut, proyek ini membandingkan **tiga paradigma arsitektur *deep learning*** secara terukur:
- **Model *Pure CNN* Modern berbasis *Self-Supervised Pretraining***: **`DINOv3-ConvNeXt-Tiny`** (`27.82` juta parameter).
- **Model *Pure CNN* Modern Tanpa *Pretraining***: **`ConvNeXt-Tiny (From Scratch)`** (`27.82` juta parameter).
- **Model *Hybrid CNN–Vision Transformer Pretrained***: **`Next-ViT-Small`** (`30.74` juta parameter).

### 1.3 Tujuan Proyek
1. Merancang sistem pra-pemrosesan dan augmentasi adaptif yang mampu menjaga geometri objek pipih (`8.5:1`), mencegah kebocoran data (*data leakage*), dan mempertahankan keaslian sinyal warna pada tugas kematangan.
2. Mengevaluasi serta membandingkan akurasi, stabilitas konvergensi, efisiensi waktu latih/inferensi, dan kemampuan generalisasi antara pendekatan *Self-Supervised Transfer Learning* (`DINOv3-ConvNeXt-Tiny`), pelatihan dari nol (`ConvNeXt-Tiny From Scratch`), dan arsitektur hibrida (`Next-ViT-Small`) pada ketiga dataset mangrove.
3. Menganalisis dinamika kegagalan konvergensi (*mode collapse*) pada pelatihan *from scratch* melalui studi ablasi serta meninjau pola kesalahan prediksi dan fokus aktivasi visual model menggunakan *Grad-CAM*.

---

## BAB II — PENDEKATAN DAN PERANCANGAN SISTEM *(Approach & Design)*

### 2.1 Lingkungan Komputasi (*Technology & Hardware*)
Seluruh proses pelatihan, validasi, dan pengujian model dilakukan pada platform **Google Colaboratory** (`Linux-6.6.159+-x86_64`, Python `3.13.16`) berbasis akselerasi GPU **`NVIDIA Tesla T4`** menggunakan bahasa pemrograman Python serta kerangka kerja PyTorch dan `timm`.

| Komponen | Spesifikasi *(DATA ASLI)* | Keterangan |
| :--- | :--- | :--- |
| **Platform Komputasi** | Google Colaboratory (`Linux-6.6.159+`, Python `3.13.16`) | Lingkungan eksekusi cloud berbasis GPU |
| **GPU & Memori Video** | **`NVIDIA Tesla T4`** (`14.56 GB` VRAM, CUDA `13.0`) | Akselerator pelatihan & inferensi |
| **CPU & RAM Sistem** | `x86_64`, `12.67 GB` RAM | Pemrosesan I/O dataset |
| **Pustaka Utama** | `torch 2.14.1+cu130`, `timm 1.0.31`, `torchvision 0.29.1+cu130`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.4.6`, `Pillow 13.0.0`, `OpenCV 5.1.0`, `matplotlib 3.10.0` | Pemodelan arsitektur, transformasi citra, dan evaluasi |

### 2.2 Deskripsi dan Pembagian Dataset (*Dataset & Data Splitting*)
Setiap dataset telah dipisahkan ke dalam himpunan latih awal (*Data Latih*) dan himpunan uji independen (*Data Uji*). Sebelum pelatihan dimulai, dilakukan tiga langkah kurasi data guna menjamin validitas ilmiah:
- **Kurasi Data Asli pada Dataset `Daun`**: Pada sumber data mentah terdapat salinan gambar hasil augmentasi terpisah di disk; untuk mencegah kebocoran informasi (*data leakage*) antara data latih dan data validasi, eksperimen secara ketat hanya menggunakan himpunan **citra asli (`825` citra)** tanpa gambar hasil augmentasi statis.
- **Penyaringan & Pembagian Berbasis Prefiks pada Dataset `Kematangan`**: Evaluasi difokuskan pada dua tingkat kematangan aktif (`1 Mentah` dan `2 Setengah Matang`, sedangkan kategori peralihan `3 Mendekati Matang` dikecualikan). Selain itu, proses pemisahan latih–validasi mempertimbangkan prefiks nama berkas agar proporsi varian spesies di dalam tiap kelas tetap seimbang.
- **Skema Pembagian Data**: Seluruh himpunan latih dibagi ulang secara terstratifikasi (*stratified split*, `seed = 42`) menjadi **`85% Training Set`** dan **`15% Validation Set`**, sementara **`Data Uji`** dipertahankan terpisah seluruhnya sebagai *unseen test set* untuk evaluasi akhir.

#### Tabel 2.1 Ringkasan Distribusi Kelas dan Pembagian Dataset *(DATA ASLI)*

| Dataset | Kelas | Training (`85%` Latih) | Validation (`15%` Latih) | Testing (`Unseen`) | Total Citra |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Buah** | *Mucronata* | `245` | `43` | `72` | `360` |
| **Buah** | *Stylosa* | `679` | `121` | `200` | `1.000` |
| **Subtotal Buah** | **2 Kelas** | **`924` (`67.94%`)** | **`164` (`12.06%`)** | **`272` (`20.00%`)** | **`1.360`** |
| **Daun** | *Bruguiera gymnorhiza* | `141` | `25` | `42` | `208` |
| **Daun** | *Lumnitzera racemosa* | `140` | `25` | `42` | `207` |
| **Daun** | *Rhizopora apiculata* | `139` | `25` | `41` | `205` |
| **Daun** | *Rhizopora mucronata* | `140` | `24` | `41` | `205` |
| **Subtotal Daun** | **4 Kelas** | **`560` (`67.88%`)** | **`99` (`12.00%`)** | **`166` (`20.12%`)** | **`825`** |
| **Kematangan** | *1 Mentah* | `544` | `96` | `160` | `800` |
| **Kematangan** | *2 Setengah Matang* | `444` | `79` | `160` | `683` |
| **Subtotal Kematangan** | **2 Kelas** | **`988` (`66.62%`)** | **`175` (`11.80%`)** | **`320` (`21.58%`)** | **`1.483`** |

> **[TEMPAT GAMBAR 2.1]**  
> *Tempelkan grafik distribusi kelas & grid contoh citra asli ketiga dataset (`eda_distribution_all_datasets.png`).*  
> **Caption**: *Gambar 2.1 Distribusi Jumlah Sampel dan Contoh Citra Asli pada Dataset Buah, Daun, dan Kematangan Mangrove.*

### 2.3 Pra-pemrosesan dan Augmentasi Adaptif (*Pre-processing & Augmentation*)
Berbeda dari pengubahan ukuran (*resize*) langsung yang dapat merusak proporsi objek, seluruh citra diproses menggunakan metode **Letterbox Padding**: sisi terpanjang citra diskalakan proporsional ke dimensi target (`256×256` atau `384×384` piksel) menggunakan interpolasi bikubik, lalu sisa bidang tepi diisi padding simetris agar rasio aspek alami objek tetap utuh.

Setiap dataset memperoleh konfigurasi pra-pemrosesan dan augmentasi *on-the-fly* (hanya diterapkan pada *Training Set*) yang disesuaikan dengan domain visualnya:
- **Dataset Buah**: Mengingat latar foto studio berwarna gelap dan propagul sangat pipih (`~720×84` px), seluruh arsitektur menggunakan resolusi seragam **`384×384`** agar tinggi objek tetap terwakili memadai pada peta fitur akhir, padding hitam `(0,0,0)`, serta augmentasi yang diseragamkan meliputi *horizontal flip* (`p=0.5`), *vertical flip* (`p=0.5`), rotasi ringan `±5°`, dan variasi kecerahan/kontras ringan (`0.1, 0.1, 0.0`).
- **Dataset Daun**: Karena daun difoto di atas latar kertas terang dan dapat memiliki berbagai sudut orientasi, digunakan **padding adaptif berbasis warna median tepi gambar** (`pad_mode = edge`) serta rotasi acak penuh **`±180°`** yang sudut kosongnya ikut diisi warna latar tepi, disertai flip horizontal/vertikal (`p=0.5`) dan variasi kecerahan, kontras, serta saturasi ringan (`0.1, 0.1, 0.1`).
- **Dataset Kematangan**: Mengingat warna merupakan indikator biologis utama penentu kematangan, **augmentasi pergeseran warna (*color jitter*) dinonaktifkan sepenuhnya** agar rona hijau dan kuning kecokelatan tetap murni. Transformasi pada resolusi `384×384` hanya mencakup padding hitam, flip horizontal (`p=0.5`), serta transformasi afine ringan (rotasi `±10°`, translasi `5%`, dan skala `0.95–1.05`).

Selanjutnya, seluruh citra dikonversi menjadi tensor dan dinormalisasi menggunakan nilai *mean* dan *standar deviasi* standar yang sesuai dengan konfigurasi *pretraining* masing-masing model (`ImageNet` untuk *From Scratch* dan *Next-ViT-Small*, serta statistik bawaan *DINOv3* untuk `DINOv3-ConvNeXt-Tiny`). Untuk menangani ketidakseimbangan jumlah sampel latih pada dataset `Buah` (`245` vs `679`) dan `Kematangan` (`544` vs `444`), digunakan teknik pembobotan kelas (*Class Weights*) atau *Weighted Random Sampling*.

#### Tabel 2.2 Ringkasan Konfigurasi Pra-pemrosesan & Augmentasi per Dataset *(DATA ASLI)*

| Parameter | Dataset Buah | Dataset Daun | Dataset Kematangan |
| :--- | :--- | :--- | :--- |
| **Resolusi Input** | `384×384` (Seluruh Model) | `256×256` (`DINOv3`, `Scratch`), `384×384` (`Next-ViT`) | `384×384` (Seluruh Model) |
| **Metode Resize** | *Letterbox Padding* (Jaga Rasio Aspek) | *Letterbox Padding* (Jaga Rasio Aspek) | *Letterbox Padding* (Jaga Rasio Aspek) |
| **Warna Padding** | Hitam `(0, 0, 0)` | Warna Median Tepi Citra | Hitam `(0, 0, 0)` |
| **Flip Acak** | Horizontal (`0.5`) & Vertikal (`0.5`) | Horizontal (`0.5`) & Vertikal (`0.5`) | Horizontal (`0.5`) |
| **Rotasi / Afine** | Rotasi `±5°` | Rotasi Penuh `±180°` (Isi Tepi) | Afine (`±10°`, geser `5%`, skala `0.95–1.05`) |
| **Variasi Warna** | Kecerahan & Kontras (`0.1, 0.1, 0.0`) | Kecerahan, Kontras & Saturasi (`0.1, 0.1, 0.1`) | **Dinonaktifkan** *(Warna Murni)* |
| **Penyeimbang Kelas** | *Class Weights* (`DINOv3`, `Scratch`) / *Sampler* (`Next-ViT`) | Tidak diperlukan *(Seimbang)* | *Class Weights* |

> **[TEMPAT GAMBAR 2.2]**  
> *Tempelkan grid perbandingan Before vs After pra-pemrosesan & augmentasi (`preprocess_preview_all.png`).*  
> **Caption**: *Gambar 2.2 Perbandingan Citra Mentah terhadap Hasil Letterbox Padding dan Augmentasi Adaptif pada Ketiga Dataset.*

### 2.4 Arsitektur Sistem dan Perbandingan Model (*System Architecture & Modeling*)

#### A. Alur Kerja Sistem Terpadu
Secara menyeluruh, sistem klasifikasi dibangun dalam alur terstandar mulai dari pemisahan data terstratifikasi, pra-pemrosesan spesifik domain, pelatihan terhadap tiga kandidat arsitektur, pemilihan bobot terbaik berdasarkan *Validation Macro F1-Score*, hingga evaluasi akhir pada *Data Uji* yang belum pernah dilihat model.

> **[TEMPAT GAMBAR 2.3]**  
> *Tempelkan diagram alur arsitektur sistem end-to-end (`system_architecture.png`).*  
> **Caption**: *Gambar 2.3 Diagram Arsitektur Sistem Klasifikasi Citra Mangrove Multi-Domain.*

#### B. Penjelasan Mendalam & Perbedaan Ketiga Arsitektur Model

Proyek ini tidak hanya membandingkan skor akhir, melainkan mengevaluasi tiga mekanisme ekstraksi fitur dan paradigma pembelajaran yang berbeda secara arsitektural:

1. **`ConvNeXt-Tiny` (Fondasi *Modern Pure CNN* — `27.82` Juta Parameter)**  
   Diperkenalkan oleh Liu et al. (2022), `ConvNeXt` memodernisasi jaringan konvolusi klasik (`ResNet`) dengan mengadopsi prinsip desain makro dan mikro dari *Vision Transformer* (khususnya `Swin Transformer`) tanpa menggunakan lapisan *self-attention*:
   - **Struktur Hierarkis 4 Tahap**: Dimulai dari *Patchify Stem* (`konvolusi 4×4, stride 4`) yang langsung memampatkan citra masukan menjadi peta fitur awal, diikuti empat tahap (*stages*) berdimensi kanal **`(96, 192, 384, 768)`** dengan kedalaman blok **`(3, 3, 9, 3)`**.
   - **Konvolusi *Depthwise* Kernel Besar (`7×7`)**: Menggantikan kernel konvolusi kecil `3×3` standar agar setiap blok mampu menangkap konteks spasial jauh lebih luas sambil mempertahankan efisiensi *inductive bias* konvolusi 2D terhadap tepi dan tekstur.
   - **Desain Mikro Modern**: Menggunakan struktur *Inverted Bottleneck* (ekspansi kanal `4×` di dalam blok), normalisasi **`LayerNorm`** menggantikan `BatchNorm`, serta aktivasi **`GELU`** yang lebih halus dibanding `ReLU`.

2. **Perbedaan Paradigma: `DINOv3-ConvNeXt-Tiny` (*Self-Supervised Pretrained*) vs `ConvNeXt-Tiny (From Scratch)`**  
   Meskipun kedua model ini memiliki **topologi jaringan dan jumlah parameter yang 100% identik (`27.821.666` pada 2-kelas dan `27.823.204` pada 4-kelas)**, perilaku belajarnya sangat kontras karena perbedaan titik awal representasi fitur:
   - **`DINOv3-ConvNeXt-Tiny` (*Self-Supervised Foundation Model*)**: Menggunakan bobot hasil pelatihan awal *self-supervised* (`DINOv3`, Siméoni et al., 2025) pada kumpulan citra berskala raksasa (`LVD-1689M`). Karena dilatih tanpa ketergantungan label sempit dengan teknik *Gram anchoring*, fitur spasial padatnya telah memiliki kepekaan alami dalam memisahkan objek utama dari latar belakang (*foreground–background segmentation*). Akibatnya, proses adaptasi (*fine-tuning*) hanya membutuhkan pembaruan bobot kecil (*differential learning rate*) dan mencapai konvergensi sangat cepat hanya dalam `7–9` epoch.
   - **`ConvNeXt-Tiny (From Scratch)`**: Seluruh `27.82 juta` bobot diinisialisasi secara acak dari nol (*random initialization*) tanpa pengetahuan visual sebelumnya. Model harus membangun sendiri detektor tepi dasar, pola pertulangan daun, hingga ciri warna kematangan hanya dari ratusan citra latih mangrove. Oleh karena itu, model ini sangat sensitif terhadap konfigurasi stabilitas (memerlukan *Linear Warmup*, *Gradient Clipping*, *weight decay* rendah, serta resolusi `384×384` untuk objek memanjang/latar ramai agar tidak terjadi *mode collapse*) dan membutuhkan waktu konvergensi jauh lebih panjang (`64–156` epoch terbaik).

3. **`Next-ViT-Small` (*Hybrid CNN–Vision Transformer* — `30.74` Juta Parameter)**  
   Berbeda dari `ConvNeXt` yang sepenuhnya konvolusional, `Next-ViT-Small` (Li et al., 2022; `30.740.418` parameter pada 2-kelas dan `30.742.468` pada 4-kelas) adalah **arsitektur hibrida sejati** yang dirancang untuk menggabungkan kecepatan ekstraksi lokal CNN dengan pemahaman konteks global *Vision Transformer* pada resolusi native `384×384` melalui strategi ***Next Hybrid Strategy (`NHS`)***:
   - ***Next Convolution Block (`NCB`)***: Blok konvolusi bergaya Transformer yang menggabungkan perhatian konvolusional multi-kepala dengan *feed-forward network* yang ramah inferensi, bertugas menangkap **fitur lokal berfrekuensi tinggi** (seperti lekuk tepi daun dan tekstur permukaan propagul).
   - ***Next Transformer Block (`NTB`)***: Blok berbasis ***Efficient Multi-Head Self-Attention (`E-MHSA`)*** yang dipadukan dengan jalur konvolusi sebagai pencampur sinyal frekuensi tinggi–rendah (*high-and-low frequency mixer*), memungkinkan model menautkan **hubungan fitur jarak jauh (*long-range dependencies*)** di seluruh bidang citra.
   - **Keunggulan Komparatif terhadap `ConvNeXt`**: Apabila `ConvNeXt` memperluas jangkauan pandang melalui kernel konvolusi `7×7`, `Next-ViT-Small` secara eksplisit menyelingi lapisan konvolusi (`NCB`) dengan mekanisme atensi diri global (`NTB`), menjadikannya sangat responsif pada objek berstruktur memanjang maupun morfologi global pada resolusi tinggi `384×384`.

#### Tabel 2.3 Perbandingan Konseptual Ketiga Pendekatan Model

| Aspek Pembanding | `DINOv3-ConvNeXt-Tiny` | `ConvNeXt-Tiny (From Scratch)` | `Next-ViT-Small` |
| :--- | :--- | :--- | :--- |
| **Tipe Arsitektur** | *Pure CNN* Modern | *Pure CNN* Modern | **Hybrid CNN + Vision Transformer** |
| **Total Parameter** | `27.82 Juta` | `27.82 Juta` | `30.74 Juta` |
| **Mekanisme Spasial Inti** | *Depthwise Conv* `7×7` | *Depthwise Conv* `7×7` | Kombinasi *NCB* (Konvolusi) + *NTB* (*Self-Attention*) |
| **Pengetahuan Awal (*Pretraining*)** | *Self-Supervised* (`LVD-1689M`) | **Tidak Ada** (Inisialisasi Acak) | *Supervised* (`ImageNet-1K` @ `384px`) |
| **Kebutuhan Epoch Terbaik** | Sangat rendah (`7–9` epoch) | Tinggi (`64–156` epoch) | Rendah–Sedang (`6–29` epoch) |
| **Sensitivitas Hyperparameter** | Rendah (stabil dengan *Diff. LR*) | **Tinggi** (rentan *mode collapse* tanpa *warmup* & *clipping*) | Rendah–Sedang |
| **Karakteristik Dominan** | Pemisahan *foreground–background* terbaik & konvergensi tercepat | Mengukur kapasitas murni fitur dataset lokal | Penangkapan struktur global + detail lokal pada `384×384` |

### 2.5 Strategi Pelatihan, *Transfer Learning*, *Fine-Tuning*, dan Evaluasi (*Training & Evaluation*)
Seluruh eksperimen dilatih menggunakan optimizer **`AdamW`** dengan *batch size* **`16`** (`drop_last=True` selama pelatihan dan `drop_last=False` saat validasi/pengujian). Bobot terbaik dipilih berdasarkan nilai **`Validation Macro F1-Score`** tertinggi (dengan *tie-breaker* `Validation Loss` terendah) yang dipadukan dengan *Early Stopping*.

Secara metodologis, proyek ini membandingkan dua mekanisme pembelajaran parameter yang saling bertolak belakang:

1. **Proses *Transfer Learning* dan *1-Stage Full Fine-Tuning* (`DINOv3-ConvNeXt-Tiny` & `Next-ViT-Small`)**  
   - **Adaptasi Kepala Klasifikasi (*Classification Head Replacement*)**: Saat model diinisialisasi, bobot pada bagian *backbone* dimuat dari hasil pelatihan awal skala besar (`LVD-1689M` pada `DINOv3-ConvNeXt-Tiny` dan `ImageNet-1K` pada `Next-ViT-Small`), sedangkan lapisan klasifikasi asli diganti baru menyesuaikan jumlah kelas target mangrove (`2` atau `4` kelas).
   - ***1-Stage Full Fine-Tuning* dengan *Differential Learning Rate***: Seluruh lapisan diperbarui serentak sejak epoch pertama dengan **dua laju belajar berbeda**:
     - **Laju belajar *backbone* sangat kecil (`2×10⁻⁵`–`3×10⁻⁵`) + `weight decay = 10⁻²`**: menjaga representasi visual awal agar mengalami adaptasi halus tanpa ***catastrophic forgetting*** (rusaknya bobot *pretrained* akibat gradien besar dari *head* baru).
     - **Laju belajar *head* lebih tinggi (`1×10⁻⁴`)**: mempercepat lapisan klasifikasi baru menemukan batas pemisah kelas mangrove hanya dalam `6–29` epoch.
   - Penjadwal *Cosine Annealing* menurunkan laju belajar hingga mendekati nol selama maksimal `35` epoch (*patience* `8`). Khusus dataset `Kematangan`, diterapkan **`Focal Loss` (`γ = 2.0`)** (Lin et al., 2017) untuk memberi bobot penalti lebih tinggi pada sampel transisi yang sulit.

2. **Proses Pelatihan Setara untuk *From Scratch* (`ConvNeXt-Tiny` Tanpa *Transfer Learning*)**  
   - **Inisialisasi Acak Menyeluruh (*End-to-End Random Initialization*)**: Seluruh `27.82` juta parameter—mulai dari *patchify stem*, empat tahap blok konvolusi *depthwise*, hingga kepala klasifikasi—diinisialisasi secara acak tanpa pengetahuan visual eksternal.
   - **Laju Belajar Seragam (*Uniform Learning Rate*) & Stabilisasi Gradien**: *Backbone* dan *head* diperlakukan setara dengan **satu laju belajar seragam (`1.5×10⁻⁴`–`2×10⁻⁴`)** serta **`weight decay` lebih ringan (`10⁻⁴`)** agar filter visual dapat terbentuk dari nol.
   - **Pengaman Anti-*Mode Collapse***: Diterapkan **`Linear Warmup` (`5` epoch)** sebelum *Cosine Annealing*, **`Gradient Clipping (max_norm = 1.0)`**, *Stochastic Depth* (`drop_path_rate = 0.1`), serta `Cross-Entropy Loss` (`Label Smoothing = 0.05`) dengan durasi pelatihan lebih panjang (`150–200` epoch, *patience* `20–25`).

#### Tabel 2.4 Konfigurasi Hyperparameter Seluruh Eksperimen *(DATA ASLI)*

| Dataset | Model | Resolusi | Learning Rate (`Backbone / Head`) | Weight Decay | Scheduler | Fungsi Loss | Maks Ep / Patience |
| :--- | :--- | :-: | :--- | :-: | :--- | :--- | :-: |
| **Buah** | `DINOv3-ConvNeXt-Tiny` | `384` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Buah** | `ConvNeXt-Tiny (Scratch)` | `384` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `100` / `20` |
| **Buah** | `Next-ViT-Small` | `384` | `3e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Daun** | `DINOv3-ConvNeXt-Tiny` | `256` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Daun** | `ConvNeXt-Tiny (Scratch)` | `256` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `200` / `25` |
| **Daun** | `Next-ViT-Small` | `384` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Kematangan** | `DINOv3-ConvNeXt-Tiny` | `384` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Focal Loss (γ=2.0)` | `35` / `8` |
| **Kematangan** | `ConvNeXt-Tiny (Scratch)` | `384` | `2e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `150` / `25` |
| **Kematangan** | `Next-ViT-Small` | `384` | `3e-5` / `1e-4` | `1e-2` | Cosine | `Focal Loss (γ=2.0)` | `35` / `8` |

---

## BAB III — HASIL, ANALISIS KOMPARATIF & REFLEKSI *(Result & Reflection)*

### 3.1 Hasil dan Evaluasi Matriks `3 × 3` *(DATA ASLI)*

#### 3.1.1 Hasil Klasifikasi pada Dataset Buah (`n = 272` Data Uji)
Pada dataset `Buah` yang memiliki ketimpangan kelas (`72 Mucronata` berbanding `200 Stylosa`) serta bentuk memanjang `8.5:1`, ketiga paradigma arsitektur yang diuji pada resolusi seragam **`384×384`** mencatatkan hasil di atas **`99.5%`**:
- **`DINOv3-ConvNeXt-Tiny` (`384×384`)** meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, **AUC Macro `1.0000`**, `Test Loss = 0.1988`, **`0/272` kesalahan**). Peningkatan resolusi ke `384×384` serta penyelarasan augmentasi *vertical flip* (`0.5`) dan rotasi `±5°` mengeliminasi seluruh kesalahan uji dan mencapai bobot optimal sangat cepat hanya pada **Epoch 9** (berhenti Epoch 17, waktu latih `25 menit 1 detik`).
- **`Next-ViT-Small` (`384×384`)** juga meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, **AUC Macro `1.0000`**, `Test Loss = 0.1182`, **`0/272` kesalahan**), mencapai *validation loss* minimum terbaik di **Epoch 29** (berhenti Epoch 35, waktu latih `35 menit 28 detik`).
- **`ConvNeXt-Tiny (From Scratch)` (`384×384`)** mencatatkan peningkatan performa yang sangat tajam hingga **Test Accuracy `99.63%`** (**Macro F1 `0.9953`**, **Precision `0.9932`**, **AUC Macro `1.0000`**, `Test Loss = 0.2130`), dengan hanya **`1/272` kesalahan** (`Recall Mucronata = 100.00%` dan `Recall Stylosa = 99.50%`). Model menyentuh bobot optimal di **Epoch 76** (`Val Acc = 100.00%`) dan dihentikan pada **Epoch 80** (waktu inferensi `13.67 ms/gambar`).

##### Tabel 3.1 Perbandingan Hasil Evaluasi Model pada Dataset Buah (`n = 272`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | AUC Macro | *Mucronata* (`72`) P / R / F1 | *Stylosa* (`200`) P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`DINOv3-ConvNeXt-Tiny`** (`384`) | `9 / 17` | `100.00%` / `100.00%` | `0.1988` | **`100.00%`** | **`1.0000`** | `1.0000` | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `[[72, 0], [0, 200]]` (`0` salah) |
| **`ConvNeXt-Tiny (Scratch)`** (`384`) | `76 / 80` | `98.03%` / `100.00%` | `0.2130` | `99.63%` | `0.9953` | `1.0000` | `0.9863` / `1.0000` / `0.9931` | `1.0000` / `0.9950` / `0.9975` | `[[72, 0], [1, 199]]` (`1` salah) |
| **`Next-ViT-Small`** (`384`) | `29 / 35` | `100.00%` / `100.00%` | `0.1182` | **`100.00%`** | **`1.0000`** | `1.0000` | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `[[72, 0], [0, 200]]` (`0` salah) |

> **[TEMPAT GAMBAR 3.1]**  
> *Tempelkan grafik kurva training (`curves_buah_*.png`), Confusion Matrix (`eval_cm_buah_*.png`), dan Kurva ROC (`roc_buah_*.png`) dari `PACD_2026_Outputs`.*  
> **Caption**: *Gambar 3.1 Kurva Pelatihan, Matriks Evaluasi Uji, dan Kurva ROC pada Dataset Buah Mangrove (`n = 272`).*

---

#### 3.1.2 Hasil Klasifikasi pada Dataset Daun (`n = 166` Data Uji)
Pada tugas klasifikasi empat spesies daun dengan ukuran dataset terbatas (`560` gambar latih), terlihat kesenjangan yang paling kontras antara model dengan pengetahuan awal dan model yang belajar dari nol:
- **`DINOv3-ConvNeXt-Tiny` (`256×256`)** dan **`Next-ViT-Small` (`384×384`)** keduanya berhasil meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, **AUC Macro `1.0000`**, `0/166` kesalahan, dengan *Test Loss* `0.2091` dan `0.2109`). `DINOv3` mencapai titik optimal jauh lebih cepat di **Epoch 9** (berhenti Epoch 17, `5 menit 11 detik`), sedangkan `Next-ViT-Small` mencapai titik terbaik di **Epoch 18** (berhenti Epoch 26, `16 menit 51 detik`).
- **`ConvNeXt-Tiny (From Scratch)` (`256×256`)** melatih fitur pembeda empat spesies daun murni dari `~140` citra per kelas hingga **Epoch 181** (terbaik di **Epoch 156**, `Val Acc = 97.98%`, waktu latih `53 menit 14 detik`), menghasilkan **Test Accuracy `95.18%`** (**Macro F1 `0.9519`**, **AUC Macro `0.9960`**, `Test Loss = 0.3215`, **`8/166` kesalahan**).

##### Tabel 3.2 Perbandingan Hasil Evaluasi Model pada Dataset Daun (`n = 166`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | AUC Macro | Jumlah Salah |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`DINOv3-ConvNeXt-Tiny`** (`256`) | `9 / 17` | `99.46%` / `100.00%` | `0.2091` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0 / 166`** |
| **`ConvNeXt-Tiny (Scratch)`** (`256`) | `156 / 181` | `96.79%` / `97.98%` | `0.3215` | `95.18%` | `0.9519` | `0.9960` | `8 / 166` |
| **`Next-ViT-Small`** (`384`) | `18 / 26` | `99.82%` / `100.00%` | `0.2109` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0 / 166`** |

##### Tabel 3.3 Rincian Metrik & TP/TN/FP/FN per Kelas untuk `ConvNeXt-Tiny (From Scratch)` pada Dataset Daun *(DATA ASLI)*

| Spesies Daun | Support | Precision | Recall | F1-Score | ROC-AUC | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :-: | :-: | :-: | :-: | :-: |
| *Bruguiera gymnorhiza* | `42` | `0.9512` | `0.9286` | `0.9398` | `0.9879` | `39` | `3` | `2` | `122` |
| *Lumnitzera racemosa* | `42` | `0.9302` | `0.9524` | `0.9412` | `0.9977` | `40` | `2` | `3` | `121` |
| *Rhizopora apiculata* | `41` | `0.9524` | `0.9756` | `0.9639` | `0.9994` | `40` | `1` | `2` | `123` |
| *Rhizopora mucronata* | `41` | `0.9750` | `0.9512` | `0.9630` | `0.9988` | `39` | `2` | `1` | `124` |

**Confusion Matrix 4×4 Aktual (`ConvNeXt-Tiny From Scratch` — Dataset Daun)** *(DATA ASLI)*:  
- Baris = Kelas Asli (*Bruguiera*, *Lumnitzera*, *R. apiculata*, *R. mucronata*); Kolom = Prediksi Model:
  `[[39, 2, 1, 0], [0, 40, 1, 1], [1, 0, 40, 0], [1, 1, 0, 39]]`
- Kesalahan terbanyak terjadi pada *Bruguiera gymnorhiza* (`3` sampel meleset: `2` diprediksi sebagai *Lumnitzera racemosa* dan `1` sebagai *Rhizopora apiculata*). Sementara kedua model *pretrained* menghasilkan matriks diagonal sempurna `diag(42, 42, 41, 41)` dengan `AUC Macro = 1.0000`.

> **[TEMPAT GAMBAR 3.2]**  
> *Tempelkan grafik kurva training (`curves_daun_*.png`), Confusion Matrix (`eval_cm_daun_*.png`), dan Kurva ROC (`roc_daun_*.png`) untuk Dataset Daun.*  
> **Caption**: *Gambar 3.2 Kurva Pelatihan, Confusion Matrix, dan Kurva ROC Ketiga Model pada Dataset Daun Mangrove (`n = 166`).*

---

#### 3.1.3 Hasil Klasifikasi pada Dataset Kematangan (`n = 320` Data Uji)
Pada dataset lapangan `Kematangan` (`160 1 Mentah` dan `160 2 Setengah Matang`) yang diuji secara seragam pada resolusi **`384×384`** tanpa distorsi warna (*color jitter* nonaktif):
- **`DINOv3-ConvNeXt-Tiny`** meraih performa terbaik dengan **Test Accuracy `99.69%`** (**Macro F1 `0.9969`**, **AUC Macro `1.0000`**, `Test Loss = 0.0024`), hanya mengalami **`1` kesalahan** dari `320` data uji (terbaik di **Epoch 7**, berhenti Epoch 15, waktu latih `23 menit 46 detik`).
- **`Next-ViT-Small`** menempati posisi kedua dengan **Test Accuracy `99.38%`** (**Macro F1 `0.9937`**, **AUC Macro `0.9986`**, `Test Loss = 0.0167`, **`2/320` kesalahan**; terbaik di **Epoch 6**, berhenti Epoch 14, waktu latih `15 menit 25 detik`).
- **`ConvNeXt-Tiny (From Scratch)`** tetap meraih hasil solid **Test Accuracy `98.75%`** (**Macro F1 `0.9875`**, **AUC Macro `0.9993`**, `Test Loss = 0.1582`, **`4/320` kesalahan**), namun membutuhkan **Epoch 64** untuk mencapai bobot terbaik (berhenti Epoch 89) dengan durasi pelatihan **`139 menit 54 detik`** (~`2 jam 20 menit`).

##### Tabel 3.4 Perbandingan Hasil Evaluasi Model pada Dataset Kematangan (`n = 320`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | AUC Macro | *1 Mentah* (`160`) P / R / F1 | *2 Setengah Matang* (`160`) P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`DINOv3-ConvNeXt-Tiny`** | `7 / 15` | `99.90%` / `100.00%` | `0.0024` | **`99.69%`** | **`0.9969`** | `1.0000` | `1.0000` / `0.9938` / `0.9969` | `0.9938` / `1.0000` / `0.9969` | `[[159, 1], [0, 160]]` (`1` salah) |
| **`ConvNeXt-Tiny (Scratch)`** | `64 / 89` | `98.98%` / `100.00%` | `0.1582` | `98.75%` | `0.9875` | `0.9993` | `0.9937` / `0.9812` / `0.9874` | `0.9815` / `0.9938` / `0.9876` | `[[157, 3], [1, 159]]` (`4` salah) |
| **`Next-ViT-Small`** | `6 / 14` | `99.80%` / `100.00%` | `0.0167` | `99.38%` | `0.9937` | `0.9986` | `1.0000` / `0.9875` / `0.9937` | `0.9877` / `1.0000` / `0.9938` | `[[158, 2], [0, 160]]` (`2` salah) |

> **[TEMPAT GAMBAR 3.3]**  
> *Tempelkan grafik kurva training (`curves_kematangan_*.png`), Confusion Matrix (`eval_cm_kematangan_*.png`), dan Kurva ROC (`roc_kematangan_*.png`) untuk Dataset Kematangan.*  
> **Caption**: *Gambar 3.3 Kurva Pelatihan, Confusion Matrix, dan Kurva ROC Ketiga Model pada Dataset Kematangan (`384×384`, `n = 320`).*

---

### 3.2 Studi Ablasi Pelatihan `ConvNeXt-Tiny (From Scratch)` pada Dataset Buah *(DATA HISTORIS ABLASI)*
Pelatihan jaringan berkapasitas `27.82 juta` parameter dari inisialisasi acak sangat rentan gagal apabila konfigurasi tidak sesuai dengan skala dataset. Melalui serangkaian eksperimen terstruktur pra-penyetelan (*ablation study*) pada dataset `Buah` (`272` uji), ditemukan tiga faktor kritis yang mendasari perancangan hiperparameter *From Scratch*:
1. **Penyebab & Pemecahan *Mode Collapse* (Pra-Revisi → V1)**: Dengan *learning rate* `5e-4`, *weight decay* `5e-2`, `drop_path = 0.2`, augmentasi agresif, dan `WeightedRandomSampler`, model mengalami *mode collapse* hingga Epoch 17 (`Train Acc ~50%`, validasi memprediksi satu kelas secara bergantian). Penurunan *LR* ke `1.5e-4`, `weight decay` ke `1e-4`, penambahan *Linear Warmup* `5` epoch, dan pergantian metode penyeimbang ke *Class Weights* menstabilkan konvergensi menjadi **`97.79%`** (`6/272` salah).
2. **Dampak Kenaikan Resolusi (`256×256` → `384×384`, V1 → V2)**: Karena rasio aspek buah `~8.5:1`, padding persegi `256×256` menyusutkan tinggi buah menjadi `~30 px` (kurang dari `1 px` pada *feature map* akhir stride-32). Memperbesar resolusi ke `384×384` menurunkan kesalahan uji dari `6` menjadi **`4` citra (`98.53%`)**.
3. **Efek Regularisasi & Augmentasi Ringan (V2 → V3)**: Penambahan `DropPath=0.1`, `LabelSmoothing=0.05`, *vertical flip*, dan rotasi ringan `±5°` mengurangi kecenderungan *overfitting* pada V2 dan mencapai hasil ablasi terbaik **`98.90%`** (**Macro F1 `0.9860`**, hanya `3/272` salah dengan *Recall* kelas *Mucronata* `100%`). Resep V3 inilah yang diadopsi menjadi konfigurasi target `ConvNeXt-Tiny (Scratch)` pada pipeline terpadu saat ini.

##### Tabel 3.5 Hasil Studi Ablasi Pra-Eksekusi `ConvNeXt-Tiny (From Scratch)` pada Dataset Buah (`n = 272`) *(DATA HISTORIS ABLASI)*

| Tahap Eksperimen | Resolusi | Perubahan Konfigurasi Utama | Epoch Stop | Test Loss | Test Acc | Test Macro F1 | Jumlah Salah | Status Pelatihan |
| :--- | :-: | :--- | :-: | :---: | :---: | :---: | :-: | :--- |
| **Pra-Revisi** | `256` | `LR=5e-4`, `WD=5e-2`, `DropPath=0.2`, Sampler | `17` | `~0.69` *(train)* | — | — | — | ***Mode Collapse*** |
| **Versi 1 (Stabil)** | `256` | `LR=1.5e-4`, `WD=1e-4`, `Warmup 5`, *Class Weights* | `32` | `0.0953` | `97.79%` | `0.9722` | `6 / 272` | **Konvergen Stabil** |
| **Versi 2 (Resolusi)** | `384` | Peningkatan input `256×256 → 384×384` | `56` | `0.1103` | `98.53%` | `0.9813` | `4 / 272` | Sedikit *Overfitting* |
| **Versi 3 (Reg + Aug)** | `384` | `+ DropPath=0.1`, `LS=0.05`, `VFlip=0.5`, `Rot ±5°` | `80` | `0.2322` | **`98.90%`** | **`0.9860`** | **`3 / 272`** | **Resep Dasar Pipeline** |

> **[TEMPAT GAMBAR 3.4]**  
> *Tempelkan grafik perbandingan progres studi ablasi dari Mode Collapse ke V1–V3 (`ablation_comparison.png`).*  
> **Caption**: *Gambar 3.4 Progres Akurasi dan Penurunan Kesalahan Uji pada Studi Ablasi ConvNeXt-Tiny (From Scratch).*

---

### 3.3 Rekapitulasi Perbandingan Lintas Dataset dan Efisiensi Komputasi *(DATA ASLI)*

##### Tabel 3.6 Rekapitulasi Komprehensif Matriks Eksperimen Lengkap (`3 Dataset × 3 Model = 9/9 Selesai`)

| Dataset | Model | Resolusi | Params | Best / Stop Ep | Gap Train–Val @Best | Test Acc | Macro F1 | AUC Macro | Salah Uji | Waktu Latih *(T4)* | Inferensi *(T4)* |
| :--- | :--- | :-: | :-: | :-: | :---: | :-: | :-: | :-: | :-: | :---: | :---: |
| **Buah** | `DINOv3-ConvNeXt-Tiny` | `384` | `27.82M` | `9 / 17` | `0.00%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/272`** | `25 mnt 1 dtk` (`1501.3s`) | `14.07 ms/img` |
| **Buah** | `ConvNeXt-Tiny (Scratch)` | `384` | `27.82M` | `76 / 80` | `-1.97%` | `99.63%` | `0.9953` | `1.0000` | `1/272` | *Dihentikan Ep 80 (re-eval)* | `13.67 ms/img` |
| **Buah** | `Next-ViT-Small` | `384` | `30.74M` | `29 / 35` | `0.00%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/272`** | `35 mnt 28 dtk` (`2128.2s`) | `27.11 ms/img` |
| **Daun** | `DINOv3-ConvNeXt-Tiny` | `256` | `27.82M` | `9 / 17` | `-0.54%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/166`** | **`5 mnt 11 dtk`** (`310.8s`) | **`9.28 ms/img`** |
| **Daun** | `ConvNeXt-Tiny (Scratch)` | `256` | `27.82M` | `156 / 181` | `-1.19%` | `95.18%` | `0.9519` | `0.9960` | `8/166` | `53 mnt 14 dtk` (`3193.7s`) | `11.99 ms/img` |
| **Daun** | `Next-ViT-Small` | `384` | `30.74M` | `18 / 26` | `-0.18%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/166`** | `16 mnt 51 dtk` (`1011.0s`) | `28.98 ms/img` |
| **Kematangan** | `DINOv3-ConvNeXt-Tiny` | `384` | `27.82M` | `7 / 15` | `-0.10%` | **`99.69%`** | **`0.9969`** | `1.0000` | **`1/320`** | `23 mnt 46 dtk` (`1425.7s`) | `16.16 ms/img` |
| **Kematangan** | `ConvNeXt-Tiny (Scratch)` | `384` | `27.82M` | `64 / 89` | `-1.02%` | `98.75%` | `0.9875` | `0.9993` | `4/320` | `139 mnt 54 dtk` (`8394.4s`) | `21.91 ms/img` |
| **Kematangan** | `Next-ViT-Small` | `384` | `30.74M` | `6 / 14` | `-0.20%` | `99.38%` | `0.9937` | `0.9986` | `2/320` | **`15 mnt 25 dtk`** (`925.0s`) | `29.30 ms/img` |

**Sintesis Komparasi Lintas Model *(DATA ASLI)*:**
1. **`DINOv3-ConvNeXt-Tiny` (Unggul Mutlak Secara Akurasi & Efisiensi)**: Meraih rata-rata akurasi tertinggi di seluruh dataset (**`99.90%`**; `100.00% / 100.00% / 99.69%`) dengan **hanya `1` kesalahan dari total `758` citra uji** lintas ketiga domain. Model ini juga konsisten mencapai titik optimal paling cepat (**`7–9` epoch**) serta memiliki kecepatan inferensi tercepat pada resolusi setara (`14.07–16.16 ms/citra` pada `384×384`, dibanding `27.11–29.30 ms/citra` pada `Next-ViT-Small`).
2. **`Next-ViT-Small` (Akurasi Tinggi dengan Latensi Inferensi Lebih Besar)**: Mencatat rata-rata **`99.79%`** (`100.00% / 100.00% / 99.38%`, total hanya `2/758` salah). Arsitektur hibrida CNN–Transformer ini menyapu bersih `100%` pada `Buah` dan `Daun`, namun memiliki latensi inferensi per citra sekitar **`1.8×` hingga `2×` lebih lambat** dibanding `ConvNeXt-Tiny` pada resolusi `384×384` karena beban komputasi blok atensi (`E-MHSA`).
3. **`ConvNeXt-Tiny (From Scratch)` (Kompetitif dengan Biaya Komputasi Tinggi & Sensitif Ukuran Sampel)**: Meraih rata-rata **`97.85%`** lintas tiga dataset (**`99.63%`** pada `Buah`, **`95.18%`** pada `Daun`, dan **`98.75%`** pada `Kematangan`). Pada `Buah` (`924` latih, 2 kelas), *From Scratch* mampu menandingi model *pretrained* hingga selisih `0.37%`; namun membutuhkan waktu pelatihan `53 menit` pada `Daun` hingga **`2 jam 20 menit`** pada `Kematangan` (jauh lebih lama daripada `DINOv3` dan `Next-ViT`) dan paling terbatas pada tugas `4`-kelas berjumlah sampel kecil (`Daun`, `8/166` kesalahan).

> **[TEMPAT GAMBAR 3.5]**  
> *Tempelkan grafik perbandingan akurasi uji dan kecepatan konvergensi lintas 3 dataset × 3 model (`global_comparison_chart.png`).*  
> **Caption**: *Gambar 3.5 Perbandingan Test Accuracy dan Kecepatan Konvergensi (Best Epoch) Antar-Model di Ketiga Dataset.*

---

### 3.4 Analisis Kesalahan dan Interpretabilitas Visual (*Error Analysis & Grad-CAM*)

#### A. Penelusuran Kasus Salah Klasifikasi *(DATA ASLI)*
Berdasarkan berkas keluaran hasil uji pada seluruh `9` eksperimen:
- **Dataset Buah (`0` kesalahan pada kedua model *pretrained*, `1` kesalahan pada `ConvNeXt-Tiny From Scratch`)**: Baik `DINOv3-ConvNeXt-Tiny` (`384×384`) maupun `Next-ViT-Small` (`384×384`) mengklasifikasikan seluruh `272` citra uji (`72 Mucronata` dan `200 Stylosa`) tanpa satu pun kesalahan. Pada `ConvNeXt-Tiny (Scratch)`, seluruh `72` sampel `Mucronata` terdeteksi tepat (`Recall = 100.00%`), dan hanya **`1` sampel `Stylosa`** yang meleset terprediksi sebagai `Mucronata` (`Recall Stylosa = 99.50%`).
- **Dataset Daun (`0` kesalahan pada kedua model *pretrained*, `8` kesalahan pada `ConvNeXt-Tiny From Scratch`)**: Ke-8 berkas uji yang keliru diprediksi oleh `ConvNeXt-Tiny (Scratch)` meliputi:
  - Kelas asli *Bruguiera gymnorhiza* (`3` salah): `DSC_8876_small.JPG` → *Lumnitzera racemosa* (`conf: 41.36%`), `DSC_8877_small.JPG` → *Rhizopora apiculata* (`conf: 61.25%`), dan `DSC_8927_small.JPG` → *Lumnitzera racemosa* (`conf: 88.57%`).
  - Kelas asli *Lumnitzera racemosa* (`2` salah): `DSC_9370_small.JPG` → *Rhizopora apiculata* (`conf: 58.79%`) dan `DSC_9726_small.JPG` → *Rhizopora mucronata* (`conf: 65.15%`).
  - Kelas asli *Rhizopora apiculata* (`1` salah): `DSC_9039_small.JPG` → *Bruguiera gymnorhiza* (`conf: 55.86%`).
  - Kelas asli *Rhizopora mucronata* (`2` salah): `DSC_9147_small.JPG` → *Bruguiera gymnorhiza* (`conf: 87.48%`) dan `DSC_9250_small.JPG` → *Lumnitzera racemosa* (`conf: 79.09%`).
- **Dataset Kematangan (`1`, `2`, dan `4` kesalahan pada 320 uji)**:
  - **`DINOv3-ConvNeXt-Tiny` (`1` salah)**: Hanya **`m_mentah (351).jpg`** (`1 Mentah` → `2 Setengah Matang`, `conf: 72.77%`), karena pencahayaan bayangan di atas latar pasir terang membuat ujung bawah propagul tampak kecokelatan menyerupai fase transisi.
  - **`Next-ViT-Small` (`2` salah)**: **`m_mentah (351).jpg`** (`conf: 95.56%`) dan **`m_mentah (387).jpg`** (`conf: 95.32%`), keduanya berasal dari kelas `1 Mentah` yang terprediksi sebagai `2 Setengah Matang`.
  - **`ConvNeXt-Tiny (From Scratch)` (`4` salah)**: Tiga sampel `1 Mentah` terprediksi `2 Setengah Matang`—yakni **`m_mentah (365).jpg`** (`97.55%`), **`m_mentah (387).jpg`** (`96.24%`), dan **`m_mentah (395).jpg`** (`96.06%`)—serta satu sampel `2 Setengah Matang` terprediksi `1 Mentah` pada **`m_setengah (335).jpg`** (`94.31%`). Tingginya skor *confidence* (>94%) pada kesalahan *From Scratch* menandakan adanya bias fitur lokal latar belakang (*overconfident error*).

> **[TEMPAT GAMBAR 3.6]**  
> *Tempelkan grid citra uji yang gagal diklasifikasikan beserta label asli, prediksi, dan confidence (`error_grid_*.png`).*  
> **Caption**: *Gambar 3.6 Sampel Data Uji yang Salah Diprediksi (*Misclassified Samples*) beserta Skor Kepercayaan Model.*

#### B. Interpretabilitas Spasial (*Grad-CAM*) *(DATA ASLI)*
Visualisasi *Grad-CAM* (Selvaraju et al., 2017) pada lapisan konvolusi spasial terakhir (`nn.Conv2d`) mengungkap perbedaan mendasar mengenai bagian citra mana yang benar-benar dijadikan dasar keputusan oleh masing-masing paradigma model:
1. **Bukti *Shortcut Learning* pada `ConvNeXt-Tiny (From Scratch)`**:
   - Pada **`Daun`**, meskipun model menebak benar dengan keyakinan tinggi (`98.3%`), peta aktivasi memperlihatkan **empat titik hotspot terang tepat di keempat sudut area *padding*/latar luar daun**, menandakan ketergantungan sebagian fitur terhadap artefak tepi bingkai citra.
   - Pada **`Kematangan`**, aktivasi melebar secara horizontal melintasi **batang pohon latar belakang hingga menembus area *padding* hitam di sisi kiri**, jauh keluar dari area propagul.
2. **Fokus Anatomis Bersih pada Model *Pretrained* (`DINOv3` & `Next-ViT`)**:
   - Pada **`Daun`**, baik `DINOv3-ConvNeXt-Tiny` (`97.3%`) maupun `Next-ViT-Small` (`95.3%`) memusatkan fokus merah–kuning secara rapat pada **helaian, pertulangan, serta tepi ujung daun**, bebas dari artefak *padding* abu-abu.
   - Pada **`Kematangan`**, `DINOv3-ConvNeXt-Tiny` (`97.2%`) dan `Next-ViT-Small` (`97.5%`) secara independen mengunci **bagian kepala buah/kotiledon di ujung atas propagul** sebagai pusat informasi kematangan serta mengabaikan latar hutan di sekelilingnya.
   - Pada **`Buah`**, `Next-ViT-Small` (`98.0%`) menyorot titik merah presisi tepat di **pangkal/leher propagul** yang merupakan ciri morfologis pembeda utama *Mucronata* dan *Stylosa*, sementara perbandingan visual penuh ke-9 model pada `gradcam_comparison.png` disajikan pada Gambar 3.7. *(Catatan teknis: pada `buah_dinov3` versi `256×256` terdahulu, peta aktivasi Grad-CAM tampak datar biru akibat gradien layer `Conv2d` akhir terpotong operasi `ReLU` pada objek sangat pipih.)*

> **[TEMPAT GAMBAR 3.7]**  
> *Tempelkan grid perbandingan peta aktivasi Grad-CAM antar ketiga model untuk ketiga dataset (`gradcam_comparison.png`).*  
> **Caption**: *Gambar 3.7 Perbandingan Peta Aktivasi Spasial Grad-CAM antara DINOv3-ConvNeXt-Tiny, ConvNeXt-Tiny (From Scratch), dan Next-ViT-Small.*

---

### 3.5 Refleksi, Kendala Teknis dan Solusi (*Reflection & Challenges*)
1. **Ketidakstabilan & Beban Komputasi Pelatihan *From Scratch***: Inisialisasi acak `ConvNeXt-Tiny` sempat mengalami *mode collapse* akibat *learning rate* dan *weight decay* yang terlalu agresif, serta memakan waktu hingga `139 menit` pada GPU `Tesla T4` untuk `Kematangan`. Penyetelan *Linear Warmup*, penurunan LR (`1.5×10⁻⁴`–`2×10⁻⁴`), *gradient clipping*, dan resolusi `384×384` berhasil menstabilkan konvergensi, sementara *Grad-CAM* menyoroti bahwa keterbatasan jumlah data tetap berpotensi menimbulkan *shortcut learning* pada *From Scratch*.
2. **Penanganan Rasio Aspek Ekstrem & Kebocoran Data**: *Squashing* langsung pada buah berasio `8.5:1` merusak proporsi morfologis, sedangkan peningkatan resolusi `DINOv3` dari `256×256` ke `384×384` serta penyelarasan augmentasi `Buah` (`vflip=0.5`, `rot=±5°`) menaikkan akurasi menjadi `100.00%` (`0/272` salah). Pada `Daun`, penggunaan murni data asli (`825` citra) mencegah kebocoran evaluasi akibat salinan augmentasi di disk.
3. **Efisiensi *Early Stopping* vs Latensi Inferensi**: Pada model *pretrained*, akurasi validasi `100%` sering tercapai di bawah Epoch `10`. Kriteria seleksi berbasis `Val Macro F1` dengan *tie-breaker* `Val Loss` menghentikan pelatihan secara adaptif pada Epoch `14–26`, dan pengukuran kecepatan inferensi mengonfirmasi bahwa `DINOv3-ConvNeXt-Tiny` unggul ~`2×` lebih cepat daripada `Next-ViT-Small` pada resolusi setara.

---

## BAB IV — PENUTUP

### 4.1 Kesimpulan
1. Desain pra-pemrosesan dan augmentasi yang adaptif per domain—*Letterbox Padding* hitam pada `384×384` untuk `Buah`/`Kematangan`, *padding* dan rotasi penuh berbasis warna median tepi untuk `Daun`, serta penonaktifan *color jitter* pada `Kematangan`—berhasil menjaga ciri biologis utama dan mencegah kebocoran data.
2. Pada evaluasi menyeluruh **`3 Dataset × 3 Arsitektur` (`9/9` eksperimen selesai)** di GPU `NVIDIA Tesla T4`:
   - **`DINOv3-ConvNeXt-Tiny`** menjadi arsitektur terbaik secara menyeluruh dengan rata-rata akurasi **`99.90%`** (**`100.00%`** pada `Buah` [`0/272`], **`100.00%`** pada `Daun` [`0/166`], dan **`99.69%`** pada `Kematangan` [`1/320`]), konvergensi tercepat (`7–9` epoch terbaik), inferensi tercepat pada resolusi `384×384` (`14.07–16.16 ms/img`), serta peta aktivasi *Grad-CAM* yang terpusat rapi pada anatomi mangrove.
   - **`Next-ViT-Small`** membuktikan keandalan arsitektur hibrida CNN–Transformer dengan rata-rata akurasi **`99.79%`** (**`100.00%`** pada `Buah` & `Daun`, **`99.38%`** pada `Kematangan`), dengan kompensasi waktu inferensi yang lebih lama (`27.11–29.30 ms/img`).
   - **`ConvNeXt-Tiny (From Scratch)`** mencatat rata-rata akurasi **`97.85%`** (**`99.63%`** pada `Buah` [`1/272` salah, `Best Ep 76/80`], **`95.18%`** pada `Daun` [`8/166` salah, `Best Ep 156/181`], dan **`98.75%`** pada `Kematangan` [`4/320` salah, `Best Ep 64/89`]), membuktikan arsitektur modern ini tetap sangat kompetitif tanpa bobot *pretrained* meski memerlukan epoch dan waktu latih jauh lebih besar.
3. Analisis visual *Grad-CAM* menegaskan bahwa kesetaraan angka *confidence* tinggi tidak otomatis menjamin keandalan fitur: model *From Scratch* terbukti lebih rentan menyerap artefak *padding* dan latar belakang (*shortcut learning*), sedangkan *transfer learning* (`DINOv3` dan `Next-ViT`) memusatkan fokus pada organ anatomis mangrove yang relevan.

### 4.2 Saran dan Pengembangan Lanjutan (*Future Improvement*)
1. **Inklusi Kelas Penuh & Data Transisi**: Mengikutsertakan kembali kelas `3 Mendekati Matang` pada skenario evaluasi 3-kelas `Kematangan` serta menambah citra lapangan pada zona peralihan warna seperti kasus `m_mentah (351).jpg`.
2. **Validasi Silang (*K-Fold Cross-Validation*) & *Test-Time Augmentation (TTA)***: Menerapkan *5-Fold Stratified CV* untuk mengukur stabilitas varians antar-lipatan serta menguji *TTA* ringan guna meningkatkan ketahanan prediksi pada sampel perbatasan.
3. **Optimasi Deployment**: Mengonversi model terbaik (`DINOv3-ConvNeXt-Tiny`) ke format *ONNX* atau *TorchScript/TFLite* guna mendukung inferensi *real-time* pada aplikasi pemantauan mangrove lapangan.

---

## DAFTAR PUSTAKA

- Li, J., Xia, X., Li, W., Li, H., Wang, X., Xiao, X., Wang, R., Zheng, M., & Pan, X. (2022). Next-ViT: Next Generation Vision Transformer for Efficient Deployment in Realistic Industrial Scenarios. *arXiv preprint arXiv:2207.05501*.
- Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2999–3007. https://doi.org/10.1109/ICCV.2017.324
- Liu, Z., Mao, J., Wu, C., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., Tolan, J., Brandt, J., Couprie, C., Mairal, J., Jégou, H., Labatut, P., & Bojanowski, P. (2025). DINOv3. *arXiv preprint arXiv:2508.10104*.
