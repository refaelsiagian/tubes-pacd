<!--
CATATAN PENULIS (HAPUS BLOK KOMENTAR INI SAAT MEMINDAHKAN KE WORD / LATEX):
1. Draf ini disusun agar 100% BERDIRI SENDIRI sebagai laporan akademik formal tanpa menyebut nama file internal eksperimen maupun peringkat eksternal.
2. Seluruh angka audit duplikasi SHA-256, pembagian dataset bersih, hyperparameter, waktu latih, inferensi, ROC-AUC, per-class metrics, confusion matrix, dan analisis Grad-CAM untuk seluruh 12 eksperimen (`3 Dataset × 4 Model`) merupakan DATA ASLI dari notebook final (`Notebook_Klasifikasi_Mangrove_ALAMAK_OY.ipynb`).
3. Hanya bagian tautan repositori pada tabel awal yang masih berupa placeholder untuk dilengkapi sebelum finalisasi.
4. Kotak `[TEMPAT GAMBAR X.Y]` menandai posisi penempelan gambar dari folder `PACD_2026_Outputs` (termasuk diagram arsitektur pada Gambar 2.3 yang disiapkan terpisah).
-->

<div align="center">

**LAPORAN TUGAS BESAR**  
**PEMROSESAN DAN ANALISIS CITRA DIGITAL**

**STUDI KOMPARATIF ARSITEKTUR *SELF-SUPERVISED* `DINOv3-CONVNEXT-TINY`, *HYBRID* `NEXT-VIT-SMALL`, DAN PELATIHAN *FROM SCRATCH* PADA KLASIFIKASI CITRA MANGROVE MULTI-DOMAIN BEBAS KEBOCORAN DATA**

*(Tempelkan Logo Universitas Sumatera Utara di sini)*

**Disusun Oleh:**  
**Tim ALAMAK OY**
- Refael Juari Siagian (`NIM: 231402055`)  
- Yuna Dhuha Shabrina (`NIM: 231402007`)  
- Lisa Tri Utari (`NIM: 231402076`)  

**Dosen Pengampu:**  
Prof. Dr. Romi Fadillah Rahmat, B.Comp.Sc., M.Sc.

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

- **BAB I PENDAHULUAN** (`1.1 Identitas Kelompok`, `1.2 Latar Belakang Proyek`, `1.3 Tujuan Proyek`)
- **BAB II PENDEKATAN DAN PERANCANGAN SISTEM (*Approach & Design*)** (`2.1 Lingkungan Komputasi`, `2.2 Deskripsi, Audit Duplikasi & Pembagian Dataset`, `2.3 Pra-pemrosesan & Augmentasi Adaptif`, `2.4 Arsitektur Sistem dan Perbandingan Model`, `2.5 Strategi Pelatihan & Protokol Evaluasi`)
- **BAB III HASIL, ANALISIS KOMPARATIF & REFLEKSI (*Result & Reflection*)** (`3.1 Hasil dan Evaluasi Matriks 3×4`, `3.2 Rekapitulasi Perbandingan Lintas Dataset dan Efisiensi Komputasi`, `3.3 Analisis Kesalahan dan Interpretabilitas Visual Grad-CAM`, `3.4 Refleksi, Kendala Teknis dan Solusi`)
- **BAB IV PENUTUP** (`4.1 Kesimpulan`, `4.2 Saran & Pengembangan Lanjutan`)
- **DAFTAR PUSTAKA**

> *(Catatan format: Aktifkan penomoran otomatis Caption & Insert Table of Figures di Word/LaTeX untuk halaman Daftar Gambar dan Daftar Tabel setelah seluruh ilustrasi dimasukkan.)*

---

## BAB I — PENDAHULUAN

### 1.1 Identitas Kelompok
Proyek klasifikasi citra tumbuhan mangrove ini disusun untuk memenuhi Tugas Besar mata kuliah Pemrosesan dan Analisis Citra Digital oleh kelompok **Tim ALAMAK OY**:

| No | Nama Mahasiswa | NIM |
| :-: | :--- | :---: |
| 1 | Refael Juari Siagian | `231402055` |
| 2 | Yuna Dhuha Shabrina | `231402007` |
| 3 | Lisa Tri Utari | `231402076` |

### 1.2 Latar Belakang Proyek (*Project Information*)
Ekosistem mangrove memiliki peran ekologis strategis dalam menjaga stabilitas pesisir dan keanekaragaman hayati. Identifikasi spesies serta pemantauan tingkat kematangan propagul secara manual di lapangan memerlukan keahlian taksonomi khusus, memakan waktu lama, dan rentan terhadap subjektivitas pengamat. Pemanfaatan *deep learning* berbasis visi komputer (*computer vision*) menawarkan solusi klasifikasi citra otomatis yang cepat dan konsisten.

Namun, penerapan klasifikasi otomatis pada objek mangrove di dunia nyata menghadapi tiga skenario visual yang sangat berbeda satu sama lain:
1. **Klasifikasi Spesies Buah/Propagul (`Buah`)**: Membedakan *Rhizophora mucronata* (`Mucronata`) dan *Rhizophora stylosa* (`Stylosa`) yang memiliki bentuk memanjang horizontal sangat pipih (rasio aspek sekitar **`8.5 : 1`**) di atas latar studio gelap serta memiliki distribusi jumlah sampel kelas yang tidak seimbang.
2. **Klasifikasi Spesies Daun (`Daun`)**: Membedakan empat spesies mangrove—*Bruguiera gymnorhiza*, *Lumnitzera racemosa*, *Rhizopora apiculata*, dan *Rhizopora mucronata*—dari jumlah data asli yang relatif terbatas (`825` citra murni) dengan kemiripan bentuk serta pertulangan antar-spesies.
3. **Klasifikasi Tingkat Kematangan Buah (`Kematangan`)**: Membedakan kondisi `1 Mentah` dan `2 Setengah Matang` pada citra kondisi lapangan yang memiliki latar belakang kompleks (dedaunan hutan, pasir, serta variasi bayangan) dan sangat bergantung pada keakuratan gradasi pigmen warna alami.

Selain tantangan domain visual, audit integritas berkas menemukan adanya citra duplikat identik (*exact duplicates*) di dalam folder latih, di dalam folder uji, maupun lintas folder latih–uji pada dataset `Buah` dan `Kematangan`. Oleh karena itu, seluruh eksperimen dijalankan dengan mekanisme **penyaringan hash SHA-256 di memori** tanpa menghapus file asli agar evaluasi benar-benar bebas dari kebocoran data (*zero data leakage*), sekaligus membandingkan **empat skenario model (`3 Dataset × 4 Model = 12 Skenario`)**:
- **Model *Pure CNN* Modern berbasis *Self-Supervised Pretraining***: **`DINOv3-ConvNeXt-Tiny`** (`27.82` juta parameter).
- **Model *Pure CNN* Modern Tanpa *Pretraining***: **`ConvNeXt-Tiny (From Scratch)`** (`27.82` juta parameter).
- **Model *Hybrid CNN–Vision Transformer Pretrained***: **`Next-ViT-Small`** (`30.74` juta parameter).
- **Model *Hybrid CNN–Vision Transformer* Tanpa *Pretraining***: **`Next-ViT-Small (From Scratch)`** (`30.74` juta parameter).

### 1.3 Tujuan Proyek
1. Merancang sistem pra-pemrosesan dan augmentasi adaptif yang mampu menjaga geometri objek pipih (`8.5:1`), mengeliminasi duplikat dan kebocoran data antar-split melalui audit hash SHA-256 di memori, dan mempertahankan keaslian sinyal warna pada tugas kematangan.
2. Mengevaluasi serta membandingkan akurasi, stabilitas konvergensi, efisiensi waktu latih/inferensi, dan kemampuan generalisasi antara pendekatan *transfer learning* (`DINOv3-ConvNeXt-Tiny` dan `Next-ViT-Small`) terhadap pelatihan dari nol (*From Scratch*) pada arsitektur `ConvNeXt-Tiny` maupun `Next-ViT-Small` di ketiga domain mangrove.
3. Meninjau pola kesalahan prediksi serta fokus aktivasi spasial keempat model pada seluruh dataset menggunakan pemetaan gradien ***Grad-CAM*** guna membuktikan ketahanan terhadap *shortcut learning* pada data uji bebas kebocoran.

---

## BAB II — PENDEKATAN DAN PERANCANGAN SISTEM *(Approach & Design)*

### 2.1 Lingkungan Komputasi (*Technology & Hardware*)
Seluruh proses pelatihan, validasi, dan pengujian model dilakukan pada platform **Google Colaboratory** (`Linux-6.6.159+-x86_64`, Python `3.13.18`) berbasis akselerasi GPU **`NVIDIA Tesla T4`** menggunakan bahasa pemrograman Python serta kerangka kerja PyTorch dan `timm`.

#### Tabel 2.1 Lingkungan Komputasi *(DATA ASLI)*

| Komponen | Spesifikasi | Keterangan |
| :--- | :--- | :--- |
| **Platform Komputasi** | Google Colaboratory (`Linux-6.6.159+`, Python `3.13.18`) | Lingkungan eksekusi cloud berbasis GPU |
| **GPU & Memori Video** | **`NVIDIA Tesla T4`** (`14.56 GB` VRAM, CUDA `13.0`) | Akselerator pelatihan & inferensi |
| **CPU & RAM Sistem** | `x86_64`, `12.67 GB` RAM | Pemrosesan I/O dataset |
| **Pustaka Utama** | `torch 2.14.1+cu130`, `timm 1.0.31`, `torchvision 0.29.1+cu130`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.4.6`, `Pillow 13.0.0`, `OpenCV 4.14.0`, `matplotlib 3.10.0` | Pemodelan arsitektur, transformasi citra, dan evaluasi |

### 2.2 Deskripsi, Audit Duplikasi, dan Pembagian Dataset (*Dataset & Data Splitting*)
Setiap dataset telah dipisahkan ke dalam himpunan latih awal (*Data Latih*) dan himpunan uji independen (*Data Uji*). Sebelum pelatihan dimulai, dilakukan empat langkah kurasi dan sanitasi data guna menjamin validitas ilmiah:
1. **Kurasi Data Asli pada Dataset `Daun`**: Pada sumber data mentah terdapat salinan gambar hasil augmentasi terpisah di disk; untuk mencegah kebocoran informasi (*data leakage*) antara data latih dan data validasi, eksperimen secara ketat hanya menggunakan himpunan **citra asli (`825` citra)** tanpa gambar hasil augmentasi statis.
2. **Penyaringan & Pembagian Berbasis Prefiks pada Dataset `Kematangan`**: Evaluasi difokuskan pada dua tingkat kematangan aktif (`1 Mentah` dan `2 Setengah Matang`, sedangkan kategori peralihan `3 Mendekati Matang` dikecualikan). Selain itu, proses pemisahan latih–validasi mempertimbangkan prefiks nama berkas (`m_` / `s_`) agar proporsi varian spesies di dalam tiap kelas tetap seimbang.
3. **Tahap Audit Duplikasi & Anti-Kebocoran Data (*In-Memory SHA-256 Deduplication*)**: Setiap berkas citra pada `Data Latih` dan `Data Uji` dihitung tanda tangan hash `SHA-256`-nya **di memori tanpa menghapus file fisik di disk**:
   - Salinan duplikat di dalam `Data Uji` (*intra-test duplicate*) hanya dipertahankan satu berkas unik.
   - Salinan duplikat di dalam `Data Latih` (*intra-train duplicate*) hanya dipertahankan satu berkas unik agar tidak muncul citra kembar antara *Training* dan *Validation*.
   - Berkas pada `Data Latih` yang memiliki hash identik dengan berkas di `Data Uji` (*cross-split leakage*) dikecualikan dari `Data Latih` sehingga evaluasi pada `Data Uji` berlangsung sepenuhnya pada sampel *unseen*.
4. **Skema Pembagian Data Bersih**: Himpunan `Data Latih` yang telah bebas duplikat dibagi ulang secara terstratifikasi (*stratified split*, `seed = 42`) menjadi **`85% Training Set`** dan **`15% Validation Set`**, sementara **`Data Uji`** bersih dipertahankan terpisah seluruhnya untuk pengujian akhir.

#### Tabel 2.2 Hasil Tahap Audit Duplikasi SHA-256 & Keamanan Split *(DATA ASLI)*

| Dataset | Awal (`Latih / Uji`) | Total Awal | Dupe Intra-Latih | Dupe Intra-Uji | Bocor Latih–Uji | Total Dikecualikan | Dipakai (`Latih / Uji`) | Total Dipakai |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buah** | `1.088 / 272` | `1.360` | `10` | `0` | `22` | **`32`** | `1.056 / 272` | **`1.328`** |
| **Daun_Original** | `659 / 166` | `825` | `0` | `0` | `0` | **`0`** | `659 / 166` | **`825`** |
| **Kematangan** | `1.163 / 320` | `1.483` | `179` | `19` | `161` | **`359`** | `823 / 301` | **`1.124`** |

#### Tabel 2.3 Ringkasan Distribusi Kelas dan Pembagian Dataset Bersih *(DATA ASLI)*

| Dataset | Kelas | Training (`85%` Latih) | Validation (`15%` Latih) | Testing (`Unseen`) | Total Dipakai |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Buah** | *Mucronata* | `225` | `40` | `72` | `337` |
| **Buah** | *Stylosa* | `672` | `119` | `200` | `991` |
| **Subtotal Buah** | **2 Kelas** | **`897` (`67.55%`)** | **`159` (`11.97%`)** | **`272` (`20.48%`)** | **`1.328`** |
| **Daun_Original** | *Bruguiera gymnorhiza* | `141` | `25` | `42` | `208` |
| **Daun_Original** | *Lumnitzera racemosa* | `140` | `25` | `42` | `207` |
| **Daun_Original** | *Rhizopora apiculata* | `139` | `25` | `41` | `205` |
| **Daun_Original** | *Rhizopora mucronata* | `140` | `24` | `41` | `205` |
| **Subtotal Daun** | **4 Kelas** | **`560` (`67.88%`)** | **`99` (`12.00%`)** | **`166` (`20.12%`)** | **`825`** |
| **Kematangan** | *1 Mentah* | `348` | `62` | `152` | `562` |
| **Kematangan** | *2 Setengah Matang* | `351` | `62` | `149` | `562` |
| **Subtotal Kematangan** | **2 Kelas** | **`699` (`62.19%`)** | **`124` (`11.03%`)** | **`301` (`26.78%`)** | **`1.124`** |

> **[TEMPAT GAMBAR 2.1]**  
> *Tempelkan grafik distribusi kelas & grid contoh citra asli ketiga dataset (`eda_distribution_all_datasets.png`).*  
> **Caption**: *Gambar 2.1 Distribusi Jumlah Sampel Bersih dan Contoh Citra Asli pada Dataset Buah, Daun_Original, dan Kematangan Mangrove.*

### 2.3 Pra-pemrosesan dan Augmentasi Adaptif (*Pre-processing & Augmentation*)
Berbeda dari pengubahan ukuran (*resize*) langsung yang dapat merusak proporsi objek, seluruh citra diproses menggunakan metode **Letterbox Padding**: sisi terpanjang citra diskalakan proporsional ke dimensi target (`256×256` atau `384×384` piksel) menggunakan interpolasi bikubik, lalu sisa bidang tepi diisi padding simetris agar rasio aspek alami objek tetap utuh.

Setiap dataset memperoleh konfigurasi pra-pemrosesan dan augmentasi *on-the-fly* (hanya diterapkan pada *Training Set*) yang disesuaikan dengan domain visualnya:
- **Dataset Buah**: Mengingat latar foto studio berwarna gelap dan propagul sangat pipih (`~720×84` px), seluruh arsitektur menggunakan resolusi seragam **`384×384`** agar tinggi objek tetap terwakili memadai pada peta fitur akhir, padding hitam `(0,0,0)`, serta augmentasi yang diseragamkan meliputi *horizontal flip* (`p=0.5`), *vertical flip* (`p=0.5`), rotasi ringan `±5°`, dan variasi kecerahan/kontras ringan (`0.1, 0.1, 0.0`).
- **Dataset Daun**: Karena daun difoto di atas latar kertas terang dan dapat memiliki berbagai sudut orientasi, digunakan **padding adaptif berbasis warna median tepi gambar** (`pad_mode = edge`) serta rotasi acak penuh **`±180°`** yang sudut kosongnya ikut diisi warna latar tepi, disertai flip horizontal/vertikal (`p=0.5`) dan variasi kecerahan, kontras, serta saturasi ringan (`0.1, 0.1, 0.1`).
- **Dataset Kematangan**: Mengingat warna merupakan indikator biologis utama penentu kematangan, **augmentasi pergeseran warna (*color jitter*) dinonaktifkan sepenuhnya** agar rona hijau dan kuning kecokelatan tetap murni. Transformasi pada resolusi `384×384` hanya mencakup padding hitam, flip horizontal (`p=0.5`), serta transformasi afine ringan (rotasi `±10°`, translasi `5%`, dan skala `0.95–1.05`).

Selanjutnya, seluruh citra dikonversi menjadi tensor dan dinormalisasi menggunakan nilai *mean* dan *standar deviasi* standar yang sesuai dengan konfigurasi *pretraining* masing-masing model (`ImageNet` untuk seluruh skenario *From Scratch* dan *Next-ViT-Small Pretrained*, serta statistik bawaan *DINOv3* untuk `DINOv3-ConvNeXt-Tiny`). Untuk menangani ketidakseimbangan jumlah sampel latih pada dataset `Buah` (`225` vs `672`) dan `Kematangan`, diterapkan pembobotan kelas (*Class Weights*) atau *Weighted Random Sampling*.

#### Tabel 2.4 Ringkasan Konfigurasi Pra-pemrosesan & Augmentasi per Dataset *(DATA ASLI)*

| Parameter | Dataset Buah | Dataset Daun | Dataset Kematangan |
| :--- | :--- | :--- | :--- |
| **Resolusi Input** | `384×384` (Seluruh Model) | `256×256` (`DINOv3`, `ConvNeXt Scratch`), `384×384` (`Next-ViT Pretrained` & `Next-ViT Scratch`) | `384×384` (Seluruh Model) |
| **Metode Resize** | *Letterbox Padding* (Jaga Rasio Aspek) | *Letterbox Padding* (Jaga Rasio Aspek) | *Letterbox Padding* (Jaga Rasio Aspek) |
| **Warna Padding** | Hitam `(0, 0, 0)` | Warna Median Tepi Citra | Hitam `(0, 0, 0)` |
| **Flip Acak** | Horizontal (`0.5`) & Vertikal (`0.5`) | Horizontal (`0.5`) & Vertikal (`0.5`) | Horizontal (`0.5`) |
| **Rotasi / Afine** | Rotasi `±5°` | Rotasi Penuh `±180°` (Isi Tepi) | Afine (`±10°`, geser `5%`, skala `0.95–1.05`) |
| **Variasi Warna** | Kecerahan & Kontras (`0.1, 0.1, 0.0`) | Kecerahan, Kontras & Saturasi (`0.1, 0.1, 0.1`) | **Dinonaktifkan** *(Warna Murni)* |
| **Penyeimbang Kelas** | *Class Weights* (`DINOv3`, `ConvNeXt Scratch`, `Next-ViT Scratch`) / *Sampler* (`Next-ViT Pretrained`) | Tidak diperlukan *(Seimbang)* | *Class Weights* |

> **[TEMPAT GAMBAR 2.2]**  
> *Tempelkan grid perbandingan Before vs After pra-pemrosesan & augmentasi (`preprocess_preview_all.png`).*  
> **Caption**: *Gambar 2.2 Perbandingan Citra Mentah terhadap Hasil Letterbox Padding dan Augmentasi Adaptif pada Ketiga Dataset.*

### 2.4 Arsitektur Sistem dan Perbandingan Model (*System Architecture & Modeling*)

#### A. Alur Kerja Sistem Terpadu
Secara menyeluruh, sistem klasifikasi dibangun dalam alur terstandar mulai dari audit duplikasi hash `SHA-256` dan pemisahan data terstratifikasi, pra-pemrosesan spesifik domain, pelatihan terhadap empat konfigurasi model (`DINOv3-ConvNeXt-Tiny`, `ConvNeXt-Tiny Scratch`, `Next-ViT-Small Pretrained`, dan `Next-ViT-Small Scratch`), pemilihan bobot terbaik berdasarkan *Validation Macro F1-Score*, hingga evaluasi akhir pada *Data Uji* bersih.

> **[TEMPAT GAMBAR 2.3 — DISIAPKAN TERPISAH]**  
> *Tempelkan diagram arsitektur detail sistem/model yang disusun secara terpisah di sini.*  
> **Caption**: *Gambar 2.3 Diagram Arsitektur Sistem dan Aliran Lapisan Model Klasifikasi Citra Mangrove Multi-Domain.*

#### B. Penjelasan Mendalam & Perbedaan Arsitektur Model

Proyek ini mengevaluasi dua keluarga arsitektur utama (`ConvNeXt-Tiny` vs `Next-ViT-Small`) yang masing-masing diuji pada skenario **dengan *pretraining*** dan **tanpa *pretraining* (*From Scratch*)**:

1. **`ConvNeXt-Tiny` (Fondasi *Modern Pure CNN* — `27.82` Juta Parameter)**  
   Diperkenalkan oleh Liu et al. (2022), `ConvNeXt` memodernisasi jaringan konvolusi klasik (`ResNet`) dengan mengadopsi prinsip desain makro dan mikro dari *Vision Transformer* (khususnya `Swin Transformer`) tanpa menggunakan lapisan *self-attention*:
   - **Struktur Hierarkis 4 Tahap**: Dimulai dari *Patchify Stem* (`konvolusi 4×4, stride 4`) yang langsung memampatkan citra masukan menjadi peta fitur awal, diikuti empat tahap (*stages*) berdimensi kanal **`(96, 192, 384, 768)`** dengan kedalaman blok **`(3, 3, 9, 3)`**.
   - **Konvolusi *Depthwise* Kernel Besar (`7×7`)**: Menggantikan kernel konvolusi kecil `3×3` standar agar setiap blok mampu menangkap konteks spasial jauh lebih luas sambil mempertahankan efisiensi *inductive bias* konvolusi 2D terhadap tepi dan tekstur.
   - **Desain Mikro Modern**: Menggunakan struktur *Inverted Bottleneck* (ekspansi kanal `4×` di dalam blok), normalisasi **`LayerNorm`** menggantikan `BatchNorm`, serta aktivasi **`GELU`** yang lebih halus dibanding `ReLU`.

2. **`Next-ViT-Small` (*Hybrid CNN–Vision Transformer* — `30.74` Juta Parameter)**  
   Berbeda dari `ConvNeXt` yang sepenuhnya konvolusional, `Next-ViT-Small` (Li et al., 2022; `30,740,418` parameter) adalah **arsitektur hibrida sejati** yang menggabungkan kecepatan ekstraksi lokal CNN dengan pemahaman konteks global *Vision Transformer* pada resolusi native `384×384` melalui strategi ***Next Hybrid Strategy (`NHS`)***:
   - ***Next Convolution Block (`NCB`)***: Blok konvolusi bergaya Transformer yang menggabungkan perhatian konvolusional multi-kepala dengan *feed-forward network* yang ramah inferensi, bertugas menangkap **fitur lokal berfrekuensi tinggi** (seperti lekuk tepi daun dan tekstur permukaan propagul).
   - ***Next Transformer Block (`NTB`)***: Blok berbasis ***Efficient Multi-Head Self-Attention (`E-MHSA`)*** yang dipadukan dengan jalur konvolusi sebagai pencampur sinyal frekuensi tinggi–rendah (*high-and-low frequency mixer*), memungkinkan model menautkan **hubungan fitur jarak jauh (*long-range dependencies*)** di seluruh bidang citra.

3. **Perbandingan Paradigma *Pretrained* vs *From Scratch***  
   - **`DINOv3-ConvNeXt-Tiny` (*Self-Supervised Pretrained*)**: Menggunakan bobot hasil pelatihan awal *self-supervised* (`DINOv3`, Siméoni et al., 2025) pada `LVD-1689M`. Fitur spasial padatnya telah memiliki kepekaan alami dalam memisahkan objek utama dari latar belakang (*foreground–background segmentation*), sehingga *fine-tuning* konvergen sangat cepat hanya dalam `9–17` epoch terbaik.
   - **`Next-ViT-Small` (*Supervised Pretrained*)**: Memanfaatkan bobot awal terawasi *ImageNet-1K* pada resolusi native `384×384`, memadukan detektor lokal `NCB` dan atensi global `NTB` sehingga mencapai konvergensi dalam `8–32` epoch terbaik.
   - **`ConvNeXt-Tiny (From Scratch)` vs `Next-ViT-Small (From Scratch)`**: Kedua varian *From Scratch* diinisialisasi secara acak (`pretrained=False`) tanpa pengetahuan visual eksternal, dengan jadwal pelatihan panjang hingga `80` epoch (`Linear Warmup 5 epoch`, `Gradient Clipping 1.0`, `DropPath 0.1`, dan *weight decay* `10⁻⁴`). Perbandingan ini menguji secara adil apakah struktur hibrida `NCB+NTB` pada `Next-ViT` juga mampu belajar lebih baik daripada *Pure CNN* `ConvNeXt` ketika sama-sama dilatih dari nol pada data mangrove bebas kebocoran.

#### Tabel 2.5 Perbandingan Konseptual Keempat Konfigurasi Model *(DATA ASLI)*

| Aspek Pembanding | `DINOv3-ConvNeXt-Tiny` | `ConvNeXt-Tiny (Scratch)` | `Next-ViT-Small (Pretrained)` | `Next-ViT-Small (Scratch)` |
| :--- | :--- | :--- | :--- | :--- |
| **Tipe Arsitektur** | *Pure CNN* Modern | *Pure CNN* Modern | Hybrid CNN + ViT | Hybrid CNN + ViT |
| **Total Parameter** | `27.82 Juta` | `27.82 Juta` | `30.74 Juta` | `30.74 Juta` |
| **Mekanisme Spasial Inti** | *Depthwise Conv* `7×7` | *Depthwise Conv* `7×7` | *NCB* + *NTB* (*E-MHSA*) | *NCB* + *NTB* (*E-MHSA*) |
| **Pengetahuan Awal (*Pretraining*)** | *Self-Supervised* (`LVD-1689M`) | **Tidak Ada** (Acak) | *Supervised* (`ImageNet-1K @ 384px`) | **Tidak Ada** (Acak) |
| **Rentang Epoch Terbaik** | `9–17` epoch | `53–69` epoch | `8–32` epoch | `55–70` epoch |
| **Karakteristik Dominan** | Konvergensi & akurasi tertinggi lintas domain | Sangat sensitif terhadap ukuran sampel & rentan *background bias* | Lokalisasi objek tajam pada resolusi `384×384` | Generalisasi *from scratch* jauh lebih kuat pada dataset kecil (`Daun`) |

### 2.5 Strategi Pelatihan, *Transfer Learning*, *Fine-Tuning*, dan Evaluasi (*Training & Evaluation*)
Seluruh eksperimen dilatih menggunakan optimizer **`AdamW`** dengan *batch size* **`16`** (`drop_last=True` selama pelatihan dan `drop_last=False` saat validasi/pengujian). Bobot terbaik dipilih berdasarkan nilai **`Validation Macro F1-Score`** tertinggi (dengan *tie-breaker* `Validation Loss` terendah) yang dipadukan dengan *Early Stopping*.

1. **Skema *Transfer Learning* dan *1-Stage Full Fine-Tuning* (`DINOv3-ConvNeXt-Tiny` & `Next-ViT-Small Pretrained`)**:
   - Kepala klasifikasi asli diganti baru menyesuaikan jumlah kelas mangrove (`2` atau `4` kelas).
   - Diterapkan *Differential Learning Rate*: laju belajar *backbone* kecil (`2×10⁻⁵`–`3×10⁻⁵`) untuk menjaga fitur dasar agar terhindar dari *catastrophic forgetting*, dan laju belajar *head* lebih besar (`1×10⁻⁴`) dengan `weight_decay = 10⁻²`, penjadwal *Cosine Annealing*, maksimal `35` epoch (*patience* `8`). Khusus `Kematangan`, digunakan **`Focal Loss` (`γ = 2.0`)** (Lin et al., 2017).
2. **Skema Pelatihan *From Scratch* (`ConvNeXt-Tiny Scratch` & `Next-ViT-Small Scratch`)**:
   - Seluruh parameter diinisialisasi acak dengan *Uniform Learning Rate* (`1.5×10⁻⁴` pada `Buah`/`Daun`, `2×10⁻⁴` pada `Kematangan`), `weight_decay = 10⁻⁴`, **`Linear Warmup` (`5` epoch)** sebelum *Cosine Annealing* (`eta_min = 10⁻⁶`), *Stochastic Depth* (`drop_path_rate = 0.1`), **`Gradient Clipping (max_norm = 1.0)`**, `Cross-Entropy Loss` (`Label Smoothing = 0.05`), serta batas maksimal **`80` epoch** (*patience* `20` untuk `Buah`, `25` untuk `Daun` dan `Kematangan`).

#### Tabel 2.6 Konfigurasi Hyperparameter Seluruh `12` Eksperimen *(DATA ASLI)*

| Dataset | Model | Resolusi | Learning Rate (`Backbone / Head`) | Weight Decay | Scheduler | Fungsi Loss | Maks Ep / Patience |
| :--- | :--- | :-: | :--- | :-: | :--- | :--- | :-: |
| **Buah** | `DINOv3-ConvNeXt-Tiny` | `384` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Buah** | `ConvNeXt-Tiny (Scratch)` | `384` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `80` / `20` |
| **Buah** | `Next-ViT-Small (Pretrained)` | `384` | `3e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Buah** | `Next-ViT-Small (Scratch)` | `384` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `80` / `20` |
| **Daun_Original** | `DINOv3-ConvNeXt-Tiny` | `256` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Daun_Original** | `ConvNeXt-Tiny (Scratch)` | `256` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `80` / `25` |
| **Daun_Original** | `Next-ViT-Small (Pretrained)` | `384` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Daun_Original** | `Next-ViT-Small (Scratch)` | `384` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `80` / `25` |
| **Kematangan** | `DINOv3-ConvNeXt-Tiny` | `384` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Focal Loss (γ=2.0)` | `35` / `8` |
| **Kematangan** | `ConvNeXt-Tiny (Scratch)` | `384` | `2e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `80` / `25` |
| **Kematangan** | `Next-ViT-Small (Pretrained)` | `384` | `3e-5` / `1e-4` | `1e-2` | Cosine | `Focal Loss (γ=2.0)` | `35` / `8` |
| **Kematangan** | `Next-ViT-Small (Scratch)` | `384` | `2e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `80` / `25` |

---

## BAB III — HASIL, ANALISIS KOMPARATIF & REFLEKSI *(Result & Reflection)*

### 3.1 Hasil dan Evaluasi Matriks `3 × 4` *(DATA ASLI)*

#### 3.1.1 Hasil Klasifikasi pada Dataset Buah (`n = 272` Data Uji Bersih)
Pada dataset `Buah` setelah penyaringan `32` duplikat dari `Data Latih` (`897` Train, `159` Val, dan `272` Test dengan komposisi `72 Mucronata` berbanding `200 Stylosa`), keempat konfigurasi pada resolusi `384×384` mencatatkan akurasi uji di atas **`98.5%`**:
1. **`DINOv3-ConvNeXt-Tiny`** meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, **AUC Macro `1.0000`**, `Test Loss = 0.2078`, **`0/272` kesalahan**), mencapai bobot terbaik pada **Epoch 13** (berhenti Epoch 21, waktu latih `1.830.41 detik` / `30 menit 30 detik`).
2. **`Next-ViT-Small (Pretrained)`** juga meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, **AUC Macro `1.0000`**, `Test Loss = 0.1189`, **`0/272` kesalahan**), mencapai *validation loss* minimum terbaik di **Epoch 20** (berhenti Epoch 28, waktu latih `1.606.02 detik` / `26 menit 46 detik`).
3. **`Next-ViT-Small (From Scratch)`** mengungguli `ConvNeXt-Tiny (Scratch)` dengan **Test Accuracy `99.63%`** (**Macro F1 `0.9953`**, **Precision `0.9975`**, **AUC Macro `1.0000`**, `Test Loss = 0.2179`), hanya **`1/272` kesalahan** (`Best Ep 55`, berhenti Epoch 75, waktu latih `4.561.33 detik` / `76 menit 1 detik`).
4. **`ConvNeXt-Tiny (From Scratch)`** mencatatkan **Test Accuracy `98.53%`** (**Macro F1 `0.9813`**, **Precision `0.9772`**, **AUC Macro `0.9837`**, `Test Loss = 0.2550`) dengan **`4/272` kesalahan**, menyentuh bobot terbaik di **Epoch 69** hingga batas **Epoch 80** (waktu latih `6.982.81 detik` / `116 menit 23 detik`).

##### Tabel 3.1 Perbandingan Hasil Evaluasi Model pada Dataset Buah (`n = 272`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | AUC Macro | *Mucronata* (`72`) P / R / F1 | *Stylosa* (`200`) P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`DINOv3-ConvNeXt-Tiny`** (`384`) | `13 / 21` | `100.00%` / `100.00%` | `0.2078` | **`100.00%`** | **`1.0000`** | `1.0000` | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `[[72, 0], [0, 200]]` (`0` salah) |
| **`ConvNeXt-Tiny (Scratch)`** (`384`) | `69 / 80` | `97.21%` / `98.74%` | `0.2550` | `98.53%` | `0.9813` | `0.9837` | `0.9595` / `0.9861` / `0.9726` | `0.9949` / `0.9850` / `0.9899` | `[[71, 1], [3, 197]]` (`4` salah) |
| **`Next-ViT-Small (Pretrained)`** (`384`) | `20 / 28` | `100.00%` / `100.00%` | `0.1189` | **`100.00%`** | **`1.0000`** | `1.0000` | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `[[72, 0], [0, 200]]` (`0` salah) |
| **`Next-ViT-Small (Scratch)`** (`384`) | `55 / 75` | `99.67%` / `100.00%` | `0.2179` | `99.63%` | `0.9953` | `1.0000` | `1.0000` / `0.9861` / `0.9930` | `0.9950` / `1.0000` / `0.9975` | `[[71, 1], [0, 200]]` (`1` salah) |

> **[TEMPAT GAMBAR 3.1]**  
> *Tempelkan grafik kurva training (`curves_buah_*.png`), Confusion Matrix (`eval_cm_buah_*.png`), dan Kurva ROC (`roc_buah_*.png`) dari `PACD_2026_Outputs`.*  
> **Caption**: *Gambar 3.1 Kurva Pelatihan, Matriks Evaluasi Uji, dan Kurva ROC pada Dataset Buah Mangrove (`n = 272`).*

---

#### 3.1.2 Hasil Klasifikasi pada Dataset Daun (`n = 166` Data Uji Bersih)
Pada tugas klasifikasi empat spesies daun murni (`560` gambar latih, `0` duplikat), terlihat perbedaan paling mencolok antara keempat konfigurasi:
1. **`DINOv3-ConvNeXt-Tiny` (`256×256`)** dan **`Next-ViT-Small (Pretrained)` (`384×384`)** keduanya kembali meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, **AUC Macro `1.0000`**, **`0/166` kesalahan**), dengan *Test Loss* `0.2091` dan `0.2071`. `DINOv3` konvergen lebih cepat di **Epoch 9** (berhenti Epoch 17, `268.74 detik` / `4 menit 29 detik`), sedangkan `Next-ViT-Small` di **Epoch 32** (berhenti Epoch 35, `1.256.43 detik` / `20 menit 56 detik`).
2. **`Next-ViT-Small (From Scratch)` (`384×384`)** menonjol jauh di atas `ConvNeXt-Tiny (Scratch)` dengan **Test Accuracy `97.59%`** (**Macro F1 `0.9759`**, **AUC Macro `0.9980`**, `Test Loss = 0.2994`, hanya **`4/166` kesalahan** pada **Best Epoch 70** / stop Epoch 80, waktu latih `3.127.18 detik` / `52 menit 7 detik`). Kelas *Lumnitzera racemosa* mencapai `100.00%` tanpa kesalahan.
3. **`ConvNeXt-Tiny (From Scratch)` (`256×256`)** dalam batas `80` epoch (`Best Ep 67`, stop Epoch 80, `1.256.92 detik` / `20 menit 57 detik`) hanya mencapai **Test Accuracy `83.73%`** (**Macro F1 `0.8360`**, **AUC Macro `0.9600`**, `Test Loss = 0.6305`, **`27/166` kesalahan**), menunjukkan bahwa arsitektur *Pure CNN* tanpa *pretraining* jauh lebih kesulitan mengekstrak pembeda antar-spesies dari `~140` citra latih per kelas dalam durasi latih setara.

##### Tabel 3.2 Perbandingan Hasil Evaluasi Model pada Dataset Daun (`n = 166`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | Macro Prec | AUC Macro | Jumlah Salah |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`DINOv3-ConvNeXt-Tiny`** (`256`) | `9 / 17` | `99.46%` / `100.00%` | `0.2091` | **`100.00%`** | **`1.0000`** | `1.0000` | `1.0000` | **`0 / 166`** |
| **`ConvNeXt-Tiny (Scratch)`** (`256`) | `67 / 80` | `80.18%` / `85.86%` | `0.6305` | `83.73%` | `0.8360` | `0.8462` | `0.9600` | `27 / 166` |
| **`Next-ViT-Small (Pretrained)`** (`384`) | `32 / 35` | `99.82%` / `100.00%` | `0.2071` | **`100.00%`** | **`1.0000`** | `1.0000` | `1.0000` | **`0 / 166`** |
| **`Next-ViT-Small (Scratch)`** (`384`) | `70 / 80` | `96.07%` / `98.99%` | `0.2994` | `97.59%` | `0.9759` | `0.9765` | `0.9980` | `4 / 166` |

**Confusion Matrix 4×4 Aktual Dataset Daun *(DATA ASLI)*:**  
*(Baris = Kelas Asli [`Bruguiera`, `Lumnitzera`, `R. apiculata`, `R. mucronata`]; Kolom = Prediksi Model)*
- **`ConvNeXt-Tiny (Scratch)`**: `[[35, 1, 4, 2], [1, 41, 0, 0], [4, 3, 31, 3], [0, 9, 0, 32]]` (`27` salah; kesalahan terbesar berupa `9` sampel *Rhizopora mucronata* yang meleset diprediksi sebagai *Lumnitzera racemosa*).
- **`Next-ViT-Small (Scratch)`**: `[[41, 0, 1, 0], [0, 42, 0, 0], [1, 0, 40, 0], [1, 0, 1, 39]]` (`4` salah).
- **`DINOv3-ConvNeXt-Tiny` & `Next-ViT-Small (Pretrained)`**: Matriks diagonal sempurna `diag(42, 42, 41, 41)` dengan `AUC Macro = 1.0000`.

> **[TEMPAT GAMBAR 3.2]**  
> *Tempelkan grafik kurva training (`curves_daun_*.png`), Confusion Matrix (`eval_cm_daun_*.png`), dan Kurva ROC (`roc_daun_*.png`) untuk Dataset Daun.*  
> **Caption**: *Gambar 3.2 Kurva Pelatihan, Confusion Matrix, dan Kurva ROC Keempat Model pada Dataset Daun_Original (`n = 166`).*

---

#### 3.1.3 Hasil Klasifikasi pada Dataset Kematangan (`n = 301` Data Uji Bersih)
Pada dataset lapangan `Kematangan` setelah penyaringan `359` berkas duplikat/bocor (`699` Train, `124` Val, dan **`301` Test** terdiri dari `152` `1 Mentah` dan `149` `2 Setengah Matang`) dengan *color jitter* nonaktif:
1. **`DINOv3-ConvNeXt-Tiny`** meraih performa terbaik dengan **Test Accuracy `99.34%`** (**Macro F1 `0.9934`**, **AUC Macro `0.9961`**, `Test Loss = 0.0222`), hanya mengalami **`2/301` kesalahan** (terbaik di **Epoch 17**, berhenti Epoch 25, waktu latih `1.583.07 detik` / `26 menit 23 detik`).
2. **`Next-ViT-Small (Pretrained)`** menempati posisi kedua dengan **Test Accuracy `98.67%`** (**Macro F1 `0.9867`**, **AUC Macro `0.9948`**, `Test Loss = 0.0318`, **`4/301` kesalahan**; terbaik di **Epoch 8**, berhenti Epoch 16, waktu latih `694.73 detik` / `11 menit 35 detik`).
3. **`Next-ViT-Small (From Scratch)`** menempati posisi ketiga (mengungguli `ConvNeXt-Tiny Scratch`) dengan **Test Accuracy `96.35%`** (**Macro F1 `0.9634`**, **Precision `0.9641`**, **AUC Macro `0.9798`**, `Test Loss = 0.2374`, **`11/301` kesalahan**; terbaik di **Epoch 63**, berhenti Epoch 80, waktu latih `3.719.67 detik` / `62 menit 0 detik`).
4. **`ConvNeXt-Tiny (From Scratch)`** meraih **Test Accuracy `96.01%`** (**Macro F1 `0.9601`**, **Precision `0.9607`**, **AUC Macro `0.9958`**, `Test Loss = 0.2311`, **`12/301` kesalahan**; terbaik di **Epoch 53**, berhenti Epoch 78, waktu latih `4.956.35 detik` / `82 menit 36 detik`).

##### Tabel 3.3 Perbandingan Hasil Evaluasi Model pada Dataset Kematangan (`n = 301`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | AUC Macro | *1 Mentah* (`152`) P / R / F1 | *2 Setengah Matang* (`149`) P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`DINOv3-ConvNeXt-Tiny`** (`384`) | `17 / 25` | `100.00%` / `100.00%` | `0.0222` | **`99.34%`** | **`0.9934`** | **`0.9961`** | `1.0000` / `0.9868` / `0.9934` | `0.9868` / `1.0000` / `0.9933` | `[[150, 2], [0, 149]]` (`2` salah) |
| **`ConvNeXt-Tiny (Scratch)`** (`384`) | `53 / 78` | `98.98%` / `99.19%` | `0.2311` | `96.01%` | `0.9601` | `0.9958` | `0.9795` / `0.9408` / `0.9597` | `0.9419` / `0.9799` / `0.9605` | `[[143, 9], [3, 146]]` (`12` salah) |
| **`Next-ViT-Small (Pretrained)`** (`384`) | `8 / 16` | `100.00%` / `100.00%` | `0.0318` | `98.67%` | `0.9867` | `0.9948` | `0.9933` / `0.9803` / `0.9868` | `0.9801` / `0.9933` / `0.9867` | `[[149, 3], [1, 148]]` (`4` salah) |
| **`Next-ViT-Small (Scratch)`** (`384`) | `63 / 80` | `98.40%` / `98.39%` | `0.2374` | `96.35%` | `0.9634` | `0.9798` | `0.9490` / `0.9803` / `0.9644` | `0.9792` / `0.9463` / `0.9625` | `[[149, 3], [8, 141]]` (`11` salah) |

> **[TEMPAT GAMBAR 3.3]**  
> *Tempelkan grafik kurva training (`curves_kematangan_*.png`), Confusion Matrix (`eval_cm_kematangan_*.png`), dan Kurva ROC (`roc_kematangan_*.png`) untuk Dataset Kematangan.*  
> **Caption**: *Gambar 3.3 Kurva Pelatihan, Confusion Matrix, dan Kurva ROC Keempat Model pada Dataset Kematangan Bersih (`384×384`, `n = 301`).*

---

### 3.2 Rekapitulasi Perbandingan Lintas Dataset dan Efisiensi Komputasi *(DATA ASLI)*

##### Tabel 3.4 Rekapitulasi Komprehensif Matriks Eksperimen Lengkap (`3 Dataset × 4 Model = 12/12 Selesai`)

| Dataset | Model | Resolusi | Params | Best / Stop Ep | Gap Train–Val @Best | Test Acc | Macro F1 | AUC Macro | Salah Uji | Waktu Latih *(T4)* | Inferensi *(T4)* |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: |
| **Buah** | `DINOv3-ConvNeXt-Tiny` | `384` | `27.82M` | `13 / 21` | `0.00%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/272`** | `30 mnt 30 dtk` (`1830.41s`) | `14.04 ms/img` |
| **Buah** | `ConvNeXt-Tiny (Scratch)` | `384` | `27.82M` | `69 / 80` | `-1.53%` | `98.53%` | `0.9813` | `0.9837` | `4/272` | `116 mnt 23 dtk` (`6982.81s`) | **`13.42 ms/img`** |
| **Buah** | `Next-ViT-Small (Pretrained)` | `384` | `30.74M` | `20 / 28` | `0.00%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/272`** | **`26 mnt 46 dtk`** (`1606.02s`) | `25.97 ms/img` |
| **Buah** | `Next-ViT-Small (Scratch)` | `384` | `30.74M` | `55 / 75` | `-0.33%` | `99.63%` | `0.9953` | `1.0000` | `1/272` | `76 mnt 1 dtk` (`4561.33s`) | `26.65 ms/img` |
| **Daun_Original** | `DINOv3-ConvNeXt-Tiny` | `256` | `27.82M` | `9 / 17` | `-0.54%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/166`** | **`4 mnt 29 dtk`** (`268.74s`) | `8.10 ms/img` |
| **Daun_Original** | `ConvNeXt-Tiny (Scratch)` | `256` | `27.82M` | `67 / 80` | `-5.68%` | `83.73%` | `0.8360` | `0.9600` | `27/166` | `20 mnt 57 dtk` (`1256.92s`) | **`7.81 ms/img`** |
| **Daun_Original** | `Next-ViT-Small (Pretrained)` | `384` | `30.74M` | `32 / 35` | `-0.18%` | **`100.00%`** | **`1.0000`** | `1.0000` | **`0/166`** | `20 mnt 56 dtk` (`1256.43s`) | `27.14 ms/img` |
| **Daun_Original** | `Next-ViT-Small (Scratch)` | `384` | `30.74M` | `70 / 80` | `-2.92%` | `97.59%` | `0.9759` | `0.9980` | `4/166` | `52 mnt 7 dtk` (`3127.18s`) | `28.12 ms/img` |
| **Kematangan** | `DINOv3-ConvNeXt-Tiny` | `384` | `27.82M` | `17 / 25` | `0.00%` | **`99.34%`** | **`0.9934`** | **`0.9961`** | **`2/301`** | `26 mnt 23 dtk` (`1583.07s`) | `20.96 ms/img` |
| **Kematangan** | `ConvNeXt-Tiny (Scratch)` | `384` | `27.82M` | `53 / 78` | `-0.21%` | `96.01%` | `0.9601` | `0.9958` | `12/301` | `82 mnt 36 dtk` (`4956.35s`) | **`20.61 ms/img`** |
| **Kematangan** | `Next-ViT-Small (Pretrained)` | `384` | `30.74M` | `8 / 16` | `0.00%` | `98.67%` | `0.9867` | `0.9948` | `4/301` | **`11 mnt 35 dtk`** (`694.73s`) | `26.32 ms/img` |
| **Kematangan** | `Next-ViT-Small (Scratch)` | `384` | `30.74M` | `63 / 80` | `+0.01%` | `96.35%` | `0.9634` | `0.9798` | `11/301` | `62 mnt 0 dtk` (`3719.67s`) | `29.11 ms/img` |

**Sintesis Komparasi Lintas Model *(DATA ASLI)*:**
1. **`DINOv3-ConvNeXt-Tiny` (Terbaik Secara Keseluruhan)**: Meraih rata-rata akurasi tertinggi lintas tiga domain (**`99.78%`**; `100.00% / 100.00% / 99.34%`) dengan **hanya `2` kesalahan dari total `739` citra uji bersih**, konvergensi cepat (`9–17` epoch terbaik), serta inferensi cepat (`14.04–20.96 ms/img` pada `384×384`, `8.10 ms/img` pada `256×256`).
2. **`Next-ViT-Small (Pretrained)` (Runner-up Akurasi & Fokus Spasial Tajam)**: Mencatat rata-rata **`99.56%`** (`100.00% / 100.00% / 98.67%`, total `4/739` salah), menyapu bersih `100%` pada `Buah` dan `Daun`, dengan waktu inferensi `25.97–27.14 ms/img` akibat beban komputasi blok atensi `E-MHSA`.
3. **`Next-ViT-Small (From Scratch)` (Unggul Telak di Kelas *From Scratch*)**: Meraih rata-rata **`97.86%`** (`99.63% / 97.59% / 96.35%`, total `16/739` salah), **mengungguli `ConvNeXt-Tiny (From Scratch)` di seluruh dataset**—terutama selisih **`+13.86%` pada `Daun_Original`** (`97.59%` vs `83.73%`)—membuktikan bahwa kombinasi `NCB + NTB` pada `384×384` membentuk representasi jauh lebih efektif saat dilatih dari nol.
4. **`ConvNeXt-Tiny (From Scratch)` (Paling Terdampak Ketidaktersediaan Pretraining)**: Mencatat rata-rata **`92.76%`** (`98.53% / 83.73% / 96.01%`, total `43/739` salah). Begitu data uji dan latih disterilkan dari duplikat/kebocoran serta dibatasi `80` epoch, keterbatasan kapasitas belajar murni *Pure CNN* pada jumlah sampel kecil (`Daun`) maupun objek tipis (`Buah`, `116 menit` latih) terlihat sangat jelas.

> **[TEMPAT GAMBAR 3.4]**  
> *Tempelkan grafik perbandingan akurasi uji dan kecepatan konvergensi lintas 3 dataset × 4 model (`global_comparison_chart.png`).*  
> **Caption**: *Gambar 3.4 Perbandingan Test Accuracy dan Kecepatan Konvergensi (Best Epoch) Keempat Model di Ketiga Dataset.*

---

### 3.3 Analisis Kesalahan dan Interpretabilitas Visual (*Error Analysis & Grad-CAM*)

#### A. Penelusuran Kasus Salah Klasifikasi *(DATA ASLI)*
Berdasarkan keluaran evaluasi uji pada seluruh `12` eksperimen bebas kebocoran data (`739` citra uji total):
- **Dataset Buah (`0` kesalahan pada kedua model *pretrained*, `1` pada `Next-ViT Scratch`, `4` pada `ConvNeXt Scratch`)**:
  - `DINOv3-ConvNeXt-Tiny` dan `Next-ViT-Small (Pretrained)` menyapu bersih `272/272` citra uji (`0` salah).
  - **`Next-ViT-Small (Scratch)` (`1` salah)**: Hanya **`Mucronata - (31).jpg`** (`Mucronata` → `Stylosa`, `conf: 90.6%`).
  - **`ConvNeXt-Tiny (Scratch)` (`4` salah)**: **`Stylosa - (37).jpg`** (`99.7%`), **`Stylosa - (38).jpg`** (`96.6%`), **`Mucronata - (42).jpg`** (`93.3%`), dan **`Stylosa - (2).jpg`** (`50.5%`).
- **Dataset Daun (`0` kesalahan pada kedua model *pretrained*, `4` pada `Next-ViT Scratch`, `27` pada `ConvNeXt Scratch`)**:
  - `DINOv3-ConvNeXt-Tiny` dan `Next-ViT-Small (Pretrained)` menyapu bersih `166/166` citra uji (`0` salah).
  - **`Next-ViT-Small (Scratch)` (`4` salah)**: **`DSC_9039_small.JPG`** (*R. apiculata* → *B. gymnorhiza*, `86.5%`), **`DSC_9147_small.JPG`** (*R. mucronata* → *B. gymnorhiza*, `83.2%`), **`DSC_9250_small.JPG`** (*R. mucronata* → *R. apiculata*, `76.4%`), dan **`DSC_8877_small.JPG`** (*B. gymnorhiza* → *R. apiculata*, `62.8%`).
  - **`ConvNeXt-Tiny (Scratch)` (`27` salah)**: Kesalahan dominan terjadi saat membedakan *Rhizopora mucronata* (sering meleset ke *Lumnitzera racemosa*) dan *Rhizopora apiculata*.
- **Dataset Kematangan (`n = 301` uji bersih: `2`, `4`, `11`, dan `12` kesalahan)**:
  - **`DINOv3-ConvNeXt-Tiny` (`2` salah)**: Hanya **`m_mentah (351).jpg`** (`conf: 99.4%`) dan **`m_mentah (387).jpg`** (`conf: 85.5%`), keduanya dari kelas `1 Mentah` yang terprediksi `2 Setengah Matang` akibat kondisi pencahayaan latar pasir terang dan rona ujung propagul yang tampak kecokelatan.
  - **`Next-ViT-Small (Pretrained)` (`4` salah)**: **`m_mentah (351).jpg`** (`97.4%`), **`m_mentah (387).jpg`** (`96.4%`), **`s_mentah (357).jpg`** (`92.9%`) terprediksi `2 Setengah Matang`, serta **`m_setengah (371).jpg`** (`59.6%`) terprediksi `1 Mentah`.
  - **`Next-ViT-Small (Scratch)` (`11` salah)** & **`ConvNeXt-Tiny (Scratch)` (`12` salah)**: Meleset pada sampel dengan pencahayaan latar hutan ramai dan kemiripan warna batang propagul fase peralihan.

> **[TEMPAT GAMBAR 3.5]**  
> *Tempelkan grid citra uji yang gagal diklasifikasikan beserta label asli, prediksi, dan confidence (`error_grid_*.png`).*  
> **Caption**: *Gambar 3.5 Sampel Data Uji yang Salah Diprediksi (*Misclassified Samples*) beserta Skor Kepercayaan Model.*

#### B. Interpretabilitas Spasial (*Grad-CAM*) *(DATA ASLI)*
Visualisasi *Grad-CAM* (Selvaraju et al., 2017) pada lapisan konvolusi spasial terakhir (`nn.Conv2d`) memperlihatkan kontras kualitas fitur yang sangat jelas di antara keempat model (`gradcam_comparison.png`):
1. **Bukti Nyata *Shortcut Learning* pada `ConvNeXt-Tiny (From Scratch)`**:
   - Pada **`Buah`** (`99.7%` *confidence*), hotspot merah–kuning justru muncul **di tepi atas area *letterbox padding* hitam**, bukan pada tubuh propagul.
   - Pada **`Daun`** (`91.6%`), muncul **empat titik hotspot di area tepi/sudut latar luar di sekitar daun**, nyaris mengabaikan helaian daun di tengah.
   - Pada **`Kematangan`** (`97.2%`), aktivasi menyebar horizontal **melintasi batang/latar hutan hingga area padding hitam**.
2. **Fokus Anatomis Bersih pada `Next-ViT-Small` (*Pretrained* & *Scratch*)**:
   - **`Next-ViT-Small (Pretrained)`** menunjukkan lokalisasi paling konsisten di ketiga domain: tepat di **pangkal propagul** pada `Buah` (`97.9%`), **ujung & pangkal helaian daun** pada `Daun` (`94.9%`), serta **kepala/kotiledon atas propagul** pada `Kematangan` (`97.9%`).
   - **`Next-ViT-Small (From Scratch)`** tetap mampu memusatkan aktivasi tepat pada objek utama—di **pangkal propagul** pada `Buah` (`98.9%`) dan secara sangat rapat pada **tengah helaian/tulang daun** pada `Daun` (`99.0%`)—yang menjelaskan mengapa akurasi *From Scratch*-nya jauh melampaui `ConvNeXt-Tiny (Scratch)`, meski pada `Kematangan` (`97.4%`) sebagian fokus masih menyentuh dedaunan di samping propagul.
3. **Karakteristik Fokus `DINOv3-ConvNeXt-Tiny`**:
   - Memusatkan titik merah presisi di **pangkal propagul** pada `Buah` (`99.5%`) dan menyelimuti **helaian serta pangkal daun** dengan rapat pada `Daun` (`97.3%`). Pada sampel uji `Kematangan` (`98.9%`), peta gradien blok konvolusi akhir tampak bergeser ke sudut kiri atas akibat karakteristik aktivasi sebelum *global pooling*, meski prediksi kelas tetap akurat (`99.34%`).

> **[TEMPAT GAMBAR 3.6]**  
> *Tempelkan grid perbandingan peta aktivasi Grad-CAM keempat model untuk ketiga dataset (`gradcam_comparison.png`).*  
> **Caption**: *Gambar 3.6 Perbandingan Peta Aktivasi Spasial Grad-CAM antara DINOv3-ConvNeXt-Tiny, ConvNeXt-Tiny (Scratch), Next-ViT-Small (Pretrained), dan Next-ViT-Small (Scratch).*

---

### 3.4 Refleksi, Kendala Teknis dan Solusi (*Reflection & Challenges*)
1. **Dampak Kritis Audit Duplikasi & Anti-Kebocoran (`SHA-256`)**: Tanpa tahap penyaringan duplikat, `32` berkas pada `Buah` dan `359` berkas pada `Kematangan` (termasuk `161` kebocoran lintas Latih–Uji) sempat membuat performa model—khususnya *From Scratch*—terlihat lebih tinggi secara artifisial. Penyaringan di memori berhasil menjaga integritas file asli sekaligus mengungkapkan kemampuan generalisasi sebenarnya di dunia nyata.
2. **Keunggulan Hibrida `Next-ViT` Saat Dilatih *From Scratch***: Pada kondisi data bersih dan batas `80` epoch, `ConvNeXt-Tiny (From Scratch)` mengalami penurunan tajam menjadi `83.73%` pada `Daun` dan cenderung melakukan *shortcut learning* ke tepi *padding* (terbukti di *Grad-CAM*). Sebaliknya, `Next-ViT-Small (From Scratch)` mampu menembus `97.59%` pada `Daun` (`+13.86%`) dan `99.63%` pada `Buah` dengan fokus aktivasi tepat pada organ tumbuhan.
3. **Trade-off Akurasi vs Kecepatan Inferensi**: Penambahan mekanisme atensi (`E-MHSA`) membuat `Next-ViT-Small` unggul dalam lokalisasi spasial pada `From Scratch`, tetapi memiliki latensi inferensi lebih lambat (`25.97–29.11 ms/img`) dibanding `DINOv3-ConvNeXt-Tiny` (`14.04–20.96 ms/img` pada `384×384`).

---

## BAB IV — PENUTUP

### 4.1 Kesimpulan
1. Integrasi **tahap audit hash `SHA-256` di memori** (mengecualikan `32` duplikat pada `Buah` dan `359` duplikat pada `Kematangan` tanpa menghapus file di disk) bersama pra-pemrosesan *Letterbox Padding* adaptif memastikan seluruh evaluasi pada `Buah` (`n = 272`), `Daun_Original` (`n = 166`), dan `Kematangan` (`n = 301`) berlangsung bersih tanpa kebocoran data.
2. Pada evaluasi menyeluruh **`3 Dataset × 4 Model` (`12/12` eksperimen selesai)** di GPU `NVIDIA Tesla T4`:
   - **`DINOv3-ConvNeXt-Tiny`** menjadi model terbaik secara menyeluruh dengan rata-rata akurasi **`99.78%`** (`100.00%` pada `Buah` [`0/272`], `100.00%` pada `Daun` [`0/166`], dan `99.34%` pada `Kematangan` [`2/301`]), konvergensi cepat (`9–17` epoch terbaik), serta kecepatan inferensi unggul (`8.10–20.96 ms/img`).
   - **`Next-ViT-Small (Pretrained)`** menempati posisi kedua dengan rata-rata akurasi **`99.56%`** (`100.00%` pada `Buah` & `Daun`, `98.67%` pada `Kematangan` [`4/301`]) dan lokalisasi *Grad-CAM* paling presisi pada anatomi objek di ketiga domain, dengan latensi inferensi `25.97–27.14 ms/img`.
   - **`Next-ViT-Small (From Scratch)`** meraih rata-rata akurasi **`97.86%`** (`99.63%` pada `Buah` [`1/272`], `97.59%` pada `Daun` [`4/166`], dan `96.35%` pada `Kematangan` [`11/301`]), **mengungguli `ConvNeXt-Tiny (From Scratch)` di seluruh domain**.
   - **`ConvNeXt-Tiny (From Scratch)`** meraih rata-rata akurasi **`92.76%`** (`98.53%` pada `Buah` [`4/272`], `83.73%` pada `Daun` [`27/166`], dan `96.01%` pada `Kematangan` [`12/301`]), menegaskan kerentanan *Pure CNN* tanpa *pretraining* terhadap keterbatasan sampel dan *shortcut learning*.
3. Visualisasi *Grad-CAM* mengonfirmasi bahwa angka *confidence* tinggi pada model *From Scratch* konvolusional (`ConvNeXt-Tiny Scratch`) dapat bertumpu pada artefak *padding* dan latar belakang (*shortcut learning*), sedangkan model *pretrained* dan arsitektur hibrida `Next-ViT` mampu memusatkan fokus langsung pada organ morfologis mangrove.

### 4.2 Saran dan Pengembangan Lanjutan (*Future Improvement*)
1. **Inklusi Kelas Penuh & Data Transisi**: Mengikutsertakan kembali kelas `3 Mendekati Matang` pada skenario evaluasi 3-kelas `Kematangan` serta menambah citra lapangan bersih pada zona peralihan warna seperti kasus `m_mentah (351).jpg` dan `m_mentah (387).jpg`.
2. **Validasi Silang (*Stratified Group K-Fold*)**: Menerapkan validasi silang berkelompok (`5-Fold`) setelah penyaringan duplikat untuk mengukur kestabilan varians akurasi antar-lipatan.
3. **Optimasi Deployment**: Mengonversi model terbaik (`DINOv3-ConvNeXt-Tiny`) ke format *ONNX* atau *TorchScript/TFLite* guna mendukung inferensi *real-time* pada aplikasi pemantauan mangrove lapangan.

---

## DAFTAR PUSTAKA

- Li, J., Xia, X., Li, W., Li, H., Wang, X., Xiao, X., Wang, R., Zheng, M., & Pan, X. (2022). Next-ViT: Next Generation Vision Transformer for Efficient Deployment in Realistic Industrial Scenarios. *arXiv preprint arXiv:2207.05501*.
- Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2999–3007. https://doi.org/10.1109/ICCV.2017.324
- Liu, Z., Mao, J., Wu, C., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., Tolan, J., Brandt, J., Couprie, C., Mairal, J., Jégou, H., Labatut, P., & Bojanowski, P. (2025). DINOv3. *arXiv preprint arXiv:2508.10104*.
