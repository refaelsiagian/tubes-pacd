<!--
CATATAN PENULIS (HAPUS BLOK KOMENTAR INI SAAT MEMINDAHKAN KE WORD / LATEX):
1. Draf ini disusun agar 100% BERDIRI SENDIRI sebagai laporan akademik formal tanpa menyebut nama file internal notebook, kode variabel, ataupun peringkat eksternal.
2. Seluruh angka utama (split dataset, parameter model, epoch, metrik uji, dan studi ablasi) adalah DATA ASLI dari hasil eksperimen Anda.
3. Bagian bertanda `⚠️ [DATA DUMMY — WAJIB DIGANTI DATA ASLI]` berisi placeholder sementara untuk data yang belum diekspor (biodata, link repositori, spesifikasi GPU/durasi Colab, pecahan sel off-diagonal 4×4 Daun Scratch, ROC-AUC, beberapa nama berkas error, dan analisis visual Grad-CAM).
4. Kotak `[TEMPAT GAMBAR X.Y]` menandai posisi persis penempelan gambar hasil ekspor notebook ke dokumen akhir.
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
2. Mengevaluasi serta membandingkan akurasi, stabilitas konvergensi, dan kemampuan generalisasi antara pendekatan *Self-Supervised Transfer Learning* (`DINOv3-ConvNeXt-Tiny`), pelatihan dari nol (`ConvNeXt-Tiny From Scratch`), dan arsitektur hibrida (`Next-ViT-Small`) pada ketiga dataset mangrove.
3. Menganalisis dinamika kegagalan konvergensi (*mode collapse*) pada pelatihan *from scratch* melalui studi ablasi serta meninjau pola kesalahan prediksi dan fokus aktivasi visual model menggunakan *Grad-CAM*.

---

## BAB II — PENDEKATAN DAN PERANCANGAN SISTEM *(Approach & Design)*

### 2.1 Lingkungan Komputasi (*Technology & Hardware*)
Seluruh proses pelatihan, validasi, dan pengujian model dilakukan pada platform **Google Colaboratory** berbasis akselerasi GPU menggunakan bahasa pemrograman Python serta kerangka kerja PyTorch dan `timm`.

> ⚠️ **[DATA DUMMY — WAJIB DIGANTI DENGAN HASIL LOG HARDWARE COLAB ASLI]**

| Komponen | Spesifikasi *(Sementara Dummy — Sesuaikan dari Runtime Colab)* | Keterangan |
| :--- | :--- | :--- |
| **Platform Komputasi** | Google Colaboratory | Lingkungan eksekusi cloud berbasis GPU |
| **GPU & Memori Video** | `NVIDIA Tesla T4 (15 GB VRAM)` *(DUMMY — isi T4 / L4 / A100 asli)* | Akselerator pelatihan & inferensi |
| **CPU & RAM Sistem** | `Intel Xeon @ 2.20GHz, 12.7 GB RAM` *(DUMMY)* | Pemrosesan I/O dataset |
| **Pustaka Utama** | `PyTorch 2.x`, `timm`, `torchvision`, `scikit-learn`, `OpenCV`, `Pillow` *(DUMMY — isi versi eksak)* | Pemodelan arsitektur, transformasi citra, dan evaluasi |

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
- **Dataset Buah**: Mengingat latar foto studio berwarna gelap dan propagul sangat pipih (`~720×84` px), digunakan padding hitam `(0,0,0)` dengan *horizontal flip* (`p=0.5`) dan variasi kecerahan/kontras ringan (`0.1`). Khusus skema *From Scratch*, ditambahkan *vertical flip* dan rotasi terbatas `±5°` untuk memperkaya variasi tanpa memotong ujung propagul.
- **Dataset Daun**: Karena daun difoto di atas latar kertas terang dan dapat memiliki berbagai sudut orientasi, digunakan **padding adaptif berbasis warna median tepi gambar** serta rotasi acak penuh **`±180°`** yang sudut kosongnya ikut diisi warna latar tepi, disertai flip horizontal/vertikal dan variasi warna ringan (`0.1`).
- **Dataset Kematangan**: Mengingat warna merupakan indikator biologis utama penentu kematangan, **augmentasi pergeseran warna (*color jitter*) dinonaktifkan sepenuhnya** agar rona hijau dan kuning kecokelatan tetap murni. Transformasi hanya mencakup padding hitam, flip horizontal, serta transformasi afine ringan (rotasi `±10°`, translasi `5%`, dan skala `0.95–1.05`).

Selanjutnya, seluruh citra dikonversi menjadi tensor dan dinormalisasi menggunakan nilai *mean* dan *standar deviasi* standar yang sesuai dengan konfigurasi *pretraining* masing-masing model (`ImageNet` untuk *From Scratch* dan *Next-ViT-Small*, serta statistik bawaan *DINOv3* untuk `DINOv3-ConvNeXt-Tiny`). Untuk menangani ketidakseimbangan jumlah sampel latih pada dataset `Buah` (`245` vs `679`) dan `Kematangan` (`544` vs `444`), digunakan teknik *Weighted Random Sampling* atau pembobotan kelas (*Class Weights*) pada fungsi *loss*.

#### Tabel 2.2 Ringkasan Konfigurasi Pra-pemrosesan & Augmentasi per Dataset *(DATA ASLI)*

| Parameter | Dataset Buah | Dataset Daun | Dataset Kematangan |
| :--- | :--- | :--- | :--- |
| **Resolusi Input** | `256×256` (`DINOv3`), `384×384` (`Scratch`, `Next-ViT`) | `256×256` (`DINOv3`, `Scratch`), `384×384` (`Next-ViT`) | `384×384` (Seluruh Model) |
| **Metode Resize** | *Letterbox Padding* (Jaga Rasio Aspek) | *Letterbox Padding* (Jaga Rasio Aspek) | *Letterbox Padding* (Jaga Rasio Aspek) |
| **Warna Padding** | Hitam `(0, 0, 0)` | Warna Median Tepi Citra | Hitam `(0, 0, 0)` |
| **Flip Acak** | Horizontal (`0.5`) *(+ Vertikal pada Scratch)* | Horizontal (`0.5`) & Vertikal (`0.5`) | Horizontal (`0.5`) |
| **Rotasi / Afine** | `0°` *(`±5°` pada Scratch)* | Rotasi Penuh `±180°` (Isi Tepi) | Afine (`±10°`, geser `5%`, skala `0.95–1.05`) |
| **Variasi Warna** | Kecerahan & Kontras (`0.1`) | Kecerahan, Kontras & Saturasi (`0.1`) | **Dinonaktifkan** *(Warna Murni)* |
| **Penyeimbang Kelas** | *Weighted Sampler* / *Class Weights* | Tidak diperlukan *(Seimbang)* | *Class Weights* |

> **[TEMPAT GAMBAR 2.2]**  
> *Tempelkan grid perbandingan Before vs After pra-pemrosesan & augmentasi (`preprocess_preview_all.png`).*  
> **Caption**: *Gambar 2.2 Perbandingan Citra Mentah terhadap Hasil Letterbox Padding dan Augmentasi Adaptif pada Ketiga Dataset.*

### 2.4 Arsitektur Sistem dan Perbandingan Model (*System Architecture & Modeling*)

#### A. Alur Kerja Sistem Terpadu
Secara menyeluruh, sistem klasifikasi dibangun dalam alur terstandar mulai dari pemisahan data terstratifikasi, pra-pemrosesan spesifik domain, pelatihan paralel terhadap tiga kandidat arsitektur, pemilihan bobot terbaik berdasarkan *Validation Macro F1-Score*, hingga evaluasi akhir pada *Data Uji* yang belum pernah dilihat model.

> **[TEMPAT GAMBAR 2.3]**  
> *Tempelkan diagram alur arsitektur sistem end-to-end (`system_architecture.png`).*  
> **Caption**: *Gambar 2.3 Diagram Arsitektur Sistem Klasifikasi Citra Mangrove Multi-Domain.*

#### B. Penjelasan Mendalam & Perbedaan Ketiga Arsitektur Model

Proyek ini tidak hanya membandingkan skor akhir, melainkan mengevaluasi tiga mekanisme ekstraksi fitur dan paradigma pembelajaran yang berbeda secara arsitektural:

1. **`ConvNeXt-Tiny` (Fondasi *Modern Pure CNN* — `~27.82` Juta Parameter)**  
   Diperkenalkan oleh Liu et al. (2022), `ConvNeXt` memodernisasi jaringan konvolusi klasik (`ResNet`) dengan mengadopsi prinsip desain makro dan mikro dari *Vision Transformer* (khususnya `Swin Transformer`) tanpa menggunakan lapisan *self-attention*:
   - **Struktur Hierarkis 4 Tahap**: Dimulai dari *Patchify Stem* (`konvolusi 4×4, stride 4`) yang langsung memampatkan citra masukan menjadi peta fitur awal, diikuti empat tahap (*stages*) berdimensi kanal **`(96, 192, 384, 768)`** dengan kedalaman blok **`(3, 3, 9, 3)`**.
   - **Konvolusi *Depthwise* Kernel Besar (`7×7`)**: Menggantikan kernel konvolusi kecil `3×3` standar agar setiap blok mampu menangkap konteks spasial jauh lebih luas sambil mempertahankan efisiensi *inductive bias* konvolusi 2D terhadap tepi dan tekstur.
   - **Desain Mikro Modern**: Menggunakan struktur *Inverted Bottleneck* (ekspansi kanal `4×` di dalam blok), normalisasi **`LayerNorm`** menggantikan `BatchNorm`, serta aktivasi **`GELU`** yang lebih halus dibanding `ReLU`.

2. **Perbedaan Paradigma: `DINOv3-ConvNeXt-Tiny` (*Self-Supervised Pretrained*) vs `ConvNeXt-Tiny (From Scratch)`**  
   Meskipun kedua model ini memiliki **topologi jaringan dan jumlah parameter yang 100% identik (`27.82M`)**, perilaku belajarnya sangat kontras karena perbedaan titik awal representasi fitur:
   - **`DINOv3-ConvNeXt-Tiny` (*Self-Supervised Foundation Model*)**: Menggunakan bobot hasil pelatihan awal *self-supervised* (`DINOv3`, Siméoni et al., 2025) pada kumpulan citra berskala raksasa (`LVD-1689M`). Karena dilatih tanpa ketergantungan label sempit dengan teknik *Gram anchoring*, fitur spasial padatnya telah memiliki kepekaan alami dalam memisahkan objek utama dari latar belakang (*foreground–background segmentation*). Akibatnya, proses adaptasi (*fine-tuning*) hanya membutuhkan pembaruan bobot kecil (*differential learning rate*) dan mencapai konvergensi sangat cepat dalam hitungan belasan epoch.
   - **`ConvNeXt-Tiny (From Scratch)`**: Seluruh `27.82 juta` bobot diinisialisasi secara acak dari nol (*random initialization*) tanpa pengetahuan visual sebelumnya. Model harus membangun sendiri detektor tepi dasar, pola pertulangan daun, hingga ciri warna kematangan hanya dari ratusan citra latih mangrove. Oleh karena itu, model ini sangat sensitif terhadap konfigurasi stabilitas (memerlukan *Linear Warmup*, *Gradient Clipping*, *weight decay* rendah, serta resolusi lebih besar untuk struktur pipih agar tidak terjadi *mode collapse*) dan membutuhkan waktu konvergensi jauh lebih panjang.

3. **`Next-ViT-Small` (*Hybrid CNN–Vision Transformer* — `~30.74` Juta Parameter)**  
   Berbeda dari `ConvNeXt` yang sepenuhnya konvolusional, `Next-ViT-Small` (Li et al., 2022) adalah **arsitektur hibrida sejati** yang dirancang untuk menggabungkan kecepatan ekstraksi lokal CNN dengan pemahaman konteks global *Vision Transformer* pada resolusi native `384×384` melalui strategi ***Next Hybrid Strategy (`NHS`)***:
   - ***Next Convolution Block (`NCB`)***: Blok konvolusi bergaya Transformer yang menggabungkan perhatian konvolusional multi-kepala dengan *feed-forward network* yang ramah inferensi, bertugas menangkap **fitur lokal berfrekuensi tinggi** (seperti lekuk tepi daun dan tekstur permukaan propagul).
   - ***Next Transformer Block (`NTB`)***: Blok berbasis ***Efficient Multi-Head Self-Attention (`E-MHSA`)*** yang dipadukan dengan jalur konvolusi sebagai pencampur sinyal frekuensi tinggi–rendah (*high-and-low frequency mixer*), memungkinkan model menautkan **hubungan fitur jarak jauh (*long-range dependencies*)** di seluruh bidang citra.
   - **Keunggulan Komparatif terhadap `ConvNeXt`**: Apabila `ConvNeXt` memperluas jangkauan pandang melalui kernel konvolusi `7×7`, `Next-ViT-Small` secara eksplisit menyelingi lapisan konvolusi (`NCB`) dengan mekanisme atensi diri global (`NTB`), menjadikannya sangat responsif pada objek berstruktur memanjang maupun morfologi global pada resolusi tinggi `384×384`.

#### Tabel 2.3 Perbandingan Konseptual Ketiga Pendekatan Model

| Aspek Pembanding | `DINOv3-ConvNeXt-Tiny` | `ConvNeXt-Tiny (From Scratch)` | `Next-ViT-Small` |
| :--- | :--- | :--- | :--- |
| **Tipe Arsitektur** | *Pure CNN* Modern | *Pure CNN* Modern | **Hybrid CNN + Vision Transformer** |
| **Total Parameter** | `~27.82 Juta` | `~27.82 Juta` | `~30.74 Juta` |
| **Mekanisme Spasial Inti** | *Depthwise Conv* `7×7` | *Depthwise Conv* `7×7` | Kombinasi *NCB* (Konvolusi) + *NTB* (*Self-Attention*) |
| **Pengetahuan Awal (*Pretraining*)** | *Self-Supervised* (`LVD-1689M`) | **Tidak Ada** (Inisialisasi Acak) | *Supervised* (`ImageNet-1K` @ `384px`) |
| **Kebutuhan Data & Epoch** | Sangat rendah (`~6–13` epoch) | Tinggi (`~83–193` epoch) | Rendah (`~13–29` epoch) |
| **Sensitivitas Hyperparameter** | Rendah (stabil dengan *Diff. LR*) | **Tinggi** (rentan *mode collapse* tanpa *warmup* & *clipping*) | Rendah–Sedang |
| **Karakteristik Dominan** | Pemisahan *foreground–background* terbaik pada latar ramai | Mengukur kapasitas murni fitur dataset lokal | Penangkapan struktur global + detail lokal pada `384×384` |

### 2.5 Strategi Pelatihan, *Transfer Learning*, *Fine-Tuning*, dan Evaluasi (*Training & Evaluation*)
Seluruh eksperimen dilatih menggunakan optimizer **`AdamW`** dengan *batch size* **`16`** (`drop_last=True` selama pelatihan dan `drop_last=False` saat validasi/pengujian). Bobot terbaik dipilih berdasarkan nilai **`Validation Macro F1-Score`** tertinggi (dengan *tie-breaker* `Validation Loss` terendah) yang dipadukan dengan *Early Stopping*.

Secara metodologis, proyek ini membandingkan dua mekanisme pembelajaran parameter yang saling bertolak belakang:

1. **Proses *Transfer Learning* dan *1-Stage Full Fine-Tuning* (`DINOv3-ConvNeXt-Tiny` & `Next-ViT-Small`)**  
   - **Adaptasi Kepala Klasifikasi (*Classification Head Replacement*)**: Saat model diinisialisasi, bobot pada bagian tulang punggung (*backbone* — meliputi blok konvolusi *stem* serta seluruh tahap ekstraksi fitur konvolusional/atensi) dimuat dari hasil pelatihan awal skala besar (`LVD-1689M` pada `DINOv3-ConvNeXt-Tiny` dan `ImageNet-1K` pada `Next-ViT-Small`). Sementara itu, lapisan klasifikasi asli diganti baru dan diinisialisasi secara acak menyesuaikan jumlah kelas target mangrove (`2` atau `4` kelas).
   - ***1-Stage Full Fine-Tuning* dengan *Differential Learning Rate***: Alih-alih membekukan (*freeze*) seluruh *backbone* terlebih dahulu pada tahap awal lalu membukanya belakangan, penelitian ini menerapkan pembaruan seluruh lapisan secara serentak sejak epoch pertama dengan **dua laju belajar berbeda (*Differential Learning Rate*)**:
     - **Laju belajar *backbone* sangat kecil (`2×10⁻⁵`–`3×10⁻⁵`) + `weight decay = 10⁻²`**: menjaga pengetahuan representasi visual yang sudah terlatih hanya mengalami penyesuaian halus (*gentle adaptation*) pada fitur biologis mangrove, sehingga mencegah ***catastrophic forgetting*** (rusaknya bobot *pretrained* akibat gradien besar dari *head* baru yang masih acak).
     - **Laju belajar *head* lebih tinggi (`1×10⁻⁴`, atau `3.3×` hingga `5×` lebih cepat)**: mempercepat lapisan klasifikasi baru menemukan batas pemisah kelas mangrove hanya dalam `6–29` epoch.
   - Penjadwal *Cosine Annealing* menurunkan laju belajar secara mulus hingga mendekati nol selama maksimal `35` epoch (*patience* `8`). Khusus dataset `Kematangan`, diterapkan **`Focal Loss` (`γ = 2.0`)** (Lin et al., 2017) guna memberi penalti gradien lebih besar pada sampel warna transisi yang sulit.

2. **Proses Pelatihan Setara untuk *From Scratch* (`ConvNeXt-Tiny` Tanpa *Transfer Learning*)**  
   - **Inisialisasi Acak Menyeluruh (*End-to-End Random Initialization*)**: Berbeda dengan dua model *pretrained*, seluruh `27.82` juta parameter pada `ConvNeXt-Tiny (From Scratch)`—mulai dari *patchify stem* awal, empat tahap blok konvolusi *depthwise*, hingga kepala klasifikasi—diinisialisasi dari bobot acak tanpa pengetahuan visual eksternal (*zero prior knowledge*).
   - **Laju Belajar Seragam (*Uniform Learning Rate*) & Stabilisasi Gradien**: Karena tidak ada fitur *backbone* lama yang harus dilindungi dari *catastrophic forgetting*, *backbone* dan *head* diperlakukan setara menggunakan **satu laju belajar seragam yang lebih besar (`1.5×10⁻⁴`–`2×10⁻⁴`)** serta **`weight decay` lebih ringan (`10⁻⁴`)** agar filter visual baru dapat terbentuk bebas dari nol.
   - **Pengaman Anti-*Mode Collapse***: Bobot yang sepenuhnya acak sangat rentan menghasilkan gradien tidak stabil pada epoch awal. Oleh sebab itu, skema ini wajib dikawal oleh **`Linear Warmup` (`5` epoch)** untuk menaikkan laju belajar secara bertahap sebelum masuk ke *Cosine Annealing* (`eta_min = 10⁻⁶`), **`Gradient Clipping (max_norm = 1.0)`**, *Stochastic Depth* (`drop_path_rate = 0.1`), serta `Cross-Entropy Loss` (`Label Smoothing = 0.05`) dengan durasi pelatihan jauh lebih panjang (`150–200` epoch, *patience* `20–25`).

#### Tabel 2.4 Konfigurasi Hyperparameter Seluruh Eksperimen *(DATA ASLI)*

| Dataset | Model | Resolusi | Learning Rate (`Backbone / Head`) | Weight Decay | Scheduler | Fungsi Loss | Maks Epoch / Patience |
| :--- | :--- | :-: | :--- | :-: | :--- | :--- | :-: |
| **Buah** | `DINOv3-ConvNeXt-Tiny` | `256` | `2e-5` / `1e-4` | `1e-2` | Cosine | `Cross-Entropy (LS=0.05)` | `35` / `8` |
| **Buah** | `ConvNeXt-Tiny (Scratch)` | `384` | `1.5e-4` *(Seragam, Clip 1.0)* | `1e-4` | Warmup 5 + Cosine | `Cross-Entropy (LS=0.05)` | `150` / `20` |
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
Pada dataset `Buah` yang memiliki ketimpangan kelas (`72 Mucronata` berbanding `200 Stylosa`) serta bentuk memanjang `8.5:1`, ketiga paradigma arsitektur mencapai akurasi uji di atas **`98.5%`**:
- **`Next-ViT-Small` (`384×384`)** mencatatkan hasil sempurna dengan **Test Accuracy `100.00%`** dan **Macro F1 `1.0000`** (`0` kesalahan dari `272` citra uji; `Test Loss = 0.1189`). Akurasi validasi `100%` telah tercapai sejak Epoch 3 dan nilai *validation loss* terendah dicapai di **Epoch 25** (`0.1186`).
- **`DINOv3-ConvNeXt-Tiny` (`256×256`)** memperoleh **Test Accuracy `99.63%`** (**Macro F1 `0.9953`**, `Test Loss = 0.1274`) dengan konvergensi paling cepat—mencapai titik terbaik hanya pada **Epoch 6** (`Val F1 = 1.0000`) dan berhenti di Epoch 14, dengan hanya **`1` kesalahan** (`Stylosa` terprediksi sebagai `Mucronata`).
- **`ConvNeXt-Tiny (From Scratch)` (`384×384`)** mencapai titik optimal pada **Epoch 92** (berhenti di Epoch 112) dan meraih **Test Accuracy `98.53%`** (**Macro F1 `0.9813`**, `Test Loss = 0.2464`, `4` kesalahan).

##### Tabel 3.1 Perbandingan Hasil Evaluasi Model pada Dataset Buah (`n = 272`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | *Mucronata* (`72`) P / R / F1 | *Stylosa* (`200`) P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`DINOv3-ConvNeXt-Tiny`** | `6 / 14` | `100.00%` / `100.00%` | `0.1274` | `99.63%` | `0.9953` | `0.9863` / `1.0000` / `0.9931` | `1.0000` / `0.9950` / `0.9975` | `[[72, 0], [1, 199]]` (`1` salah) |
| **`ConvNeXt-Tiny (Scratch)`** | `92 / 112` | `97.15%` / `99.39%` | `0.2464` | `98.53%` | `0.9813` | `0.9595` / `0.9861` / `0.9726` | `0.9949` / `0.9850` / `0.9899` | `[[71, 1], [3, 197]]` (`4` salah) |
| **`Next-ViT-Small`** | `25 / 35` | `100.00%` / `100.00%` | `0.1189` | **`100.00%`** | **`1.0000`** | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `[[72, 0], [0, 200]]` (`0` salah) |

> **[TEMPAT GAMBAR 3.1]**  
> *Tempelkan grafik kurva training (`curves_buah_*.png`) dan Confusion Matrix (`eval_cm_buah_*.png`) untuk ketiga model.*  
> **Caption**: *Gambar 3.1 Kurva Pelatihan dan Matriks Evaluasi Uji Ketiga Model pada Dataset Buah Mangrove (`n = 272`).*

---

#### 3.1.2 Hasil Klasifikasi pada Dataset Daun (`n = 166` Data Uji)
Pada tugas klasifikasi empat spesies daun dengan ukuran dataset terbatas (`560` gambar latih), terlihat kesenjangan yang paling bermakna antara model dengan pengetahuan awal dan model yang belajar dari nol:
- **`DINOv3-ConvNeXt-Tiny` (`256×256`)** dan **`Next-ViT-Small` (`384×384`)** keduanya berhasil meraih **Test Accuracy sempurna `100.00%`** (**Macro F1 `1.0000`**, `0/166` kesalahan, dengan *Test Loss* `0.2091` dan `0.2094`). `DINOv3` mencapai kondisi optimal lebih cepat di **Epoch 9** (berhenti Epoch 17), sedangkan `Next-ViT-Small` menyentuh akurasi validasi `100%` di Epoch 14 dan *loss* validasi minimum di **Epoch 29**.
- **`ConvNeXt-Tiny (From Scratch)` (`256×256`)** melatih fitur pembeda empat spesies daun murni dari `~140` citra per kelas hingga Epoch 200 (terbaik di **Epoch 193**, `Val F1 = 0.9798`), menghasilkan **Test Accuracy `96.39%`** (**Macro F1 `0.9637`**, `Test Loss = 0.3111`, `6/166` kesalahan).

##### Tabel 3.2 Perbandingan Hasil Evaluasi Model pada Dataset Daun (`n = 166`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | Jumlah Salah |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`DINOv3-ConvNeXt-Tiny`** (`256`) | `9 / 17` | `99.46%` / `100.00%` | `0.2091` | **`100.00%`** | **`1.0000`** | **`0 / 166`** |
| **`ConvNeXt-Tiny (Scratch)`** (`256`) | `193 / 200` | `97.14%` / `97.98%` | `0.3111` | `96.39%` | `0.9637` | `6 / 166` |
| **`Next-ViT-Small`** (`384`) | `29 / 35` | `99.46%` / `100.00%` | `0.2094` | **`100.00%`** | **`1.0000`** | **`0 / 166`** |

##### Tabel 3.3 Rincian Metrik & TP/TN/FP/FN per Kelas untuk `ConvNeXt-Tiny (From Scratch)` pada Dataset Daun *(DATA ASLI)*

| Spesies Daun | Support | Precision | Recall | F1-Score | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :-: | :-: | :-: | :-: |
| *Bruguiera gymnorhiza* | `42` | `0.9744` | `0.9048` | `0.9383` | `38` | `4` | `1` | `123` |
| *Lumnitzera racemosa* | `42` | `0.9545` | `1.0000` | `0.9767` | `42` | `0` | `2` | `122` |
| *Rhizopora apiculata* | `41` | `0.9318` | `1.0000` | `0.9647` | `41` | `0` | `3` | `122` |
| *Rhizopora mucronata* | `41` | `1.0000` | `0.9512` | `0.9750` | `39` | `2` | `0` | `125` |

> ⚠️ **[SEBAGIAN DATA DUMMY — VERIFIKASI SEL OFF-DIAGONAL 4×4 DARI GAMBAR CONFUSION MATRIX]**  
> Nilai `TP`, `FN`, `FP`, `TN` pada Tabel 3.3 sudah **100% eksak**. Untuk menuliskan pasangan tertukar sel *off-diagonal* 4×4 secara persis (misalnya berapa dari `4` sampel *Bruguiera* yang tertukar ke *Lumnitzera* vs *Rhizopora apiculata*), periksa gambar Confusion Matrix **`ConvNeXt-Tiny (From Scratch)` Dataset Daun** sebelum finalisasi.  
> *Contoh matriks sementara (DUMMY)*: `[[38, 2, 2, 0], [0, 42, 0, 0], [0, 0, 41, 0], [1, 0, 1, 39]]`.

> ⚠️ **[DATA DUMMY — LENGKAPI SKOR ROC-AUC DARI EKSPOR EVALUASI]**  
> **Kurva ROC & Skor AUC Multiclass Dataset Daun**: `AUC Macro = 1.0000` untuk `DINOv3-ConvNeXt-Tiny` & `Next-ViT-Small`, serta `AUC Macro = 0.9965` *(DUMMY)* untuk `ConvNeXt-Tiny (From Scratch)`.

> **[TEMPAT GAMBAR 3.2]**  
> *Tempelkan grafik kurva training (`curves_daun_*.png`), Confusion Matrix (`eval_cm_daun_*.png`), dan Kurva ROC (`roc_daun_*.png`) untuk Dataset Daun.*  
> **Caption**: *Gambar 3.2 Kurva Pelatihan, Confusion Matrix, dan Kurva ROC Ketiga Model pada Dataset Daun Mangrove (`n = 166`).*

---

#### 3.1.3 Hasil Klasifikasi pada Dataset Kematangan (`n = 320` Data Uji)
Pada dataset lapangan `Kematangan` (`160 Mentah` dan `160 Setengah Matang`) yang diuji secara seragam pada resolusi **`384×384`** tanpa distorsi warna (*color jitter* nonaktif):
- **`DINOv3-ConvNeXt-Tiny`** meraih performa terbaik dengan **Test Accuracy `99.69%`** (**Macro F1 `0.9969`**, `Test Loss = 0.0026`), hanya mengalami **`1` kesalahan** dari `320` data uji (terbaik di **Epoch 13**, berhenti Epoch 21).
- **`ConvNeXt-Tiny (From Scratch)`** menunjukkan hasil sangat kompetitif pada **Epoch 83** (berhenti Epoch 108) dengan **Test Accuracy `99.38%`** (**Macro F1 `0.9938`**, `Test Loss = 0.1379`, `2/320` kesalahan)—bahkan mengungguli model *hybrid* `Next-ViT-Small` pada tugas berbasis warna berlatar alami ini.
- **`Next-ViT-Small`** mencatat **Test Accuracy `99.06%`** (**Macro F1 `0.9906`**, `Test Loss = 0.0351`, `3/320` kesalahan; terbaik di **Epoch 13**, berhenti Epoch 21).

##### Tabel 3.4 Perbandingan Hasil Evaluasi Model pada Dataset Kematangan (`n = 320`) *(DATA ASLI)*

| Model | Best Ep / Stop | Train / Val Acc @Best | Test Loss | Test Acc | Macro F1 | *1 Mentah* (`160`) P / R / F1 | *2 Setengah Matang* (`160`) P / R / F1 | Confusion Matrix |
| :--- | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| **`DINOv3-ConvNeXt-Tiny`** | `13 / 21` | `100.00%` / `100.00%` | `0.0026` | **`99.69%`** | **`0.9969`** | `1.0000` / `0.9938` / `0.9969` | `0.9938` / `1.0000` / `0.9969` | `[[159, 1], [0, 160]]` (`1` salah) |
| **`ConvNeXt-Tiny (Scratch)`** | `83 / 108` | `99.49%` / `100.00%` | `0.1379` | `99.38%` | `0.9938` | `0.9938` / `0.9938` / `0.9938` | `0.9938` / `0.9938` / `0.9938` | `[[159, 1], [1, 159]]` (`2` salah) |
| **`Next-ViT-Small`** | `13 / 21` | `99.28%` / `100.00%` | `0.0351` | `99.06%` | `0.9906` | `0.9937` / `0.9875` / `0.9906` | `0.9876` / `0.9938` / `0.9907` | `[[158, 2], [1, 159]]` (`3` salah) |

> **[TEMPAT GAMBAR 3.3]**  
> *Tempelkan grafik kurva training (`curves_kematangan_*.png`) dan Confusion Matrix (`eval_cm_kematangan_*.png`) untuk Dataset Kematangan.*  
> **Caption**: *Gambar 3.3 Kurva Pelatihan dan Matriks Evaluasi Uji Ketiga Model pada Dataset Kematangan (`384×384`, `n = 320`).*

---

### 3.2 Studi Ablasi Pelatihan `ConvNeXt-Tiny (From Scratch)` *(DATA ASLI)*
Pelatihan jaringan berkapasitas `27.82 juta` parameter dari inisialisasi acak sangat rentan gagal apabila konfigurasi tidak sesuai dengan skala dataset. Melalui serangkaian eksperimen terstruktur (*ablation study*) pada dataset `Buah` (`272` uji), ditemukan tiga faktor kritis penentu konvergensi:
1. **Penyebab & Pemecahan *Mode Collapse* (Pra-Revisi → V1)**: Dengan *learning rate* `5e-4`, *weight decay* `5e-2`, `drop_path = 0.2`, augmentasi agresif, dan `WeightedRandomSampler`, model mengalami *mode collapse* hingga Epoch 17 (`Train Acc ~50%`, validasi memprediksi satu kelas secara bergantian). Penurunan *LR* ke `1.5e-4`, `weight decay` ke `1e-4`, penambahan *Linear Warmup* `5` epoch, dan pergantian metode penyeimbang ke *Class Weights* menstabilkan konvergensi menjadi **`97.79%`** (`6/272` salah).
2. **Dampak Kenaikan Resolusi (`256×256` → `384×384`, V1 → V2)**: Karena rasio aspek buah `~8.5:1`, padding persegi `256×256` menyusutkan tinggi buah menjadi `~30 px` (kurang dari `1 px` pada *feature map* akhir stride-32). Memperbesar resolusi ke `384×384` menurunkan kesalahan uji dari `6` menjadi **`4` citra (`98.53%`)**.
3. **Efek Regularisasi & Augmentasi Ringan (V2 → V3)**: Penambahan `DropPath=0.1`, `LabelSmoothing=0.05`, *vertical flip*, dan rotasi ringan `±5°` mengurangi kecenderungan *overfitting* pada V2 dan mencapai hasil ablasi terbaik **`98.90%`** (**Macro F1 `0.9860`**, hanya `3/272` salah dengan *Recall* kelas *Mucronata* `100%`).

##### Tabel 3.5 Hasil Studi Ablasi `ConvNeXt-Tiny (From Scratch)` pada Dataset Buah (`n = 272`) *(DATA ASLI)*

| Tahap Eksperimen | Resolusi | Perubahan Konfigurasi Utama | Epoch Stop | Test Loss | Test Acc | Test Macro F1 | Jumlah Salah | Status Pelatihan |
| :--- | :-: | :--- | :-: | :---: | :---: | :---: | :-: | :--- |
| **Pra-Revisi** | `256` | `LR=5e-4`, `WD=5e-2`, `DropPath=0.2`, Sampler | `17` | `~0.69` *(train)* | — | — | — | ***Mode Collapse*** |
| **Versi 1 (Stabil)** | `256` | `LR=1.5e-4`, `WD=1e-4`, `Warmup 5`, *Class Weights* | `32` | `0.0953` | `97.79%` | `0.9722` | `6 / 272` | **Konvergen Stabil** |
| **Versi 2 (Resolusi)** | `384` | Peningkatan input `256×256 → 384×384` | `56` | `0.1103` | `98.53%` | `0.9813` | `4 / 272` | Sedikit *Overfitting* |
| **Versi 3 (Reg + Aug)** | `384` | `+ DropPath=0.1`, `LS=0.05`, `VFlip=0.5`, `Rot ±5°` | `80` | `0.2322` | **`98.90%`** | **`0.9860`** | **`3 / 272`** | **Generalisasi Optimal** |

> **[TEMPAT GAMBAR 3.4]**  
> *Tempelkan grafik perbandingan progres studi ablasi dari Mode Collapse ke V1–V3 (`ablation_comparison.png`).*  
> **Caption**: *Gambar 3.4 Progres Akurasi dan Penurunan Kesalahan Uji pada Studi Ablasi ConvNeXt-Tiny (From Scratch).*

---

### 3.3 Rekapitulasi Perbandingan Lintas Dataset dan Efisiensi Komputasi

##### Tabel 3.6 Rekapitulasi Komprehensif Seluruh Eksperimen (`3 Dataset × 3 Model`)

> *(Kolom Metrik & Epoch adalah **DATA ASLI**; kolom Waktu Latih & Kecepatan Inferensi bertanda `[DUMMY]` untuk dilengkapi dari catatan runtime Colab.)*

| Dataset | Model | Resolusi | Params | Best / Stop Ep | Selisih Train–Val @Best | Test Acc | Macro F1 | Salah Uji | Waktu Latih ⚠️ `[DUMMY]` | Inferensi ⚠️ `[DUMMY]` |
| :--- | :--- | :-: | :-: | :-: | :---: | :-: | :-: | :-: | :---: | :---: |
| **Buah** | `DINOv3-ConvNeXt-Tiny` | `256` | `27.82M` | `6 / 14` | `0.00%` | `99.63%` | `0.9953` | `1/272` | `~45 dtk` | `~3.2 ms/img` |
| **Buah** | `ConvNeXt-Tiny (Scratch)` | `384` | `27.82M` | `92 / 112` | `-2.24%` | `98.53%` | `0.9813` | `4/272` | `~14 mnt` | `~4.8 ms/img` |
| **Buah** | `Next-ViT-Small` | `384` | `30.74M` | `25 / 35` | `0.00%` | **`100.00%`** | **`1.0000`** | **`0/272`** | `~5 mnt` | `~6.1 ms/img` |
| **Daun** | `DINOv3-ConvNeXt-Tiny` | `256` | `27.82M` | `9 / 17` | `-0.54%` | **`100.00%`** | **`1.0000`** | **`0/166`** | `~38 dtk` | `~3.2 ms/img` |
| **Daun** | `ConvNeXt-Tiny (Scratch)` | `256` | `27.82M` | `193 / 200` | `-0.84%` | `96.39%` | `0.9637` | `6/166` | `~11 mnt` | `~3.2 ms/img` |
| **Daun** | `Next-ViT-Small` | `384` | `30.74M` | `29 / 35` | `-0.54%` | **`100.00%`** | **`1.0000`** | **`0/166`** | `~3 mnt` | `~6.1 ms/img` |
| **Kematangan** | `DINOv3-ConvNeXt-Tiny` | `384` | `27.82M` | `13 / 21` | `0.00%` | **`99.69%`** | **`0.9969`** | **`1/320`** | `~2 mnt` | `~4.8 ms/img` |
| **Kematangan** | `ConvNeXt-Tiny (Scratch)` | `384` | `27.82M` | `83 / 108` | `-0.51%` | `99.38%` | `0.9938` | `2/320` | `~16 mnt` | `~4.8 ms/img` |
| **Kematangan** | `Next-ViT-Small` | `384` | `30.74M` | `13 / 21` | `-0.72%` | `99.06%` | `0.9906` | `3/320` | `~4 mnt` | `~6.1 ms/img` |

**Sintesis Komparasi Lintas Model *(DATA ASLI)*:**
1. **`DINOv3-ConvNeXt-Tiny`** meraih rata-rata akurasi tertinggi di seluruh tugas (**`99.77%`**; `99.63% / 100.00% / 99.69%`) serta membutuhkan jumlah epoch paling sedikit (`6–13` epoch terbaik). Hal ini menunjukkan bahwa *self-supervised pretraining* berkapasitas besar menghasilkan keseimbangan terbaik antara ketajaman objek dan efisiensi konvergensi.
2. **`Next-ViT-Small`** mencatat rata-rata **`99.69%`** (`100.00% / 100.00% / 99.06%`). Kombinasi blok konvolusi dan *self-attention* pada resolusi `384×384` terbukti sempurna untuk bentuk geometris (`Buah` dan `Daun`), namun memiliki sedikit lebih banyak kesalahan pada variasi warna latar hutan di `Kematangan` (`3` salah dibanding `1` pada `DINOv3`).
3. **`ConvNeXt-Tiny (From Scratch)`** memperoleh rata-rata **`97.99%`** (`98.53% / 96.39% / 99.38%`). Kesenjangan performa paling terasa terjadi pada dataset `Daun` berjumlah kecil (`560` latih / 4 kelas), sedangkan pada dataset berjumlah lebih besar dan bertumpu pada warna (`Kematangan`, `988` latih / 2 kelas), pelatihan dari nol mampu menembus `99.38%`—membuktikan bahwa arsitektur yang sama tetap sangat mumpuni bila jumlah data memadai dan hiperparameter dioptimalkan.

> **[TEMPAT GAMBAR 3.5]**  
> *Tempelkan grafik perbandingan akurasi uji dan kecepatan konvergensi lintas 3 dataset × 3 model (`global_comparison_chart.png`).*  
> **Caption**: *Gambar 3.5 Perbandingan Test Accuracy dan Kecepatan Konvergensi (Best Epoch) Antar-Model di Ketiga Dataset.*

---

### 3.4 Analisis Kesalahan dan Interpretabilitas Visual (*Error Analysis & Grad-CAM*)

#### A. Penelusuran Kasus Salah Klasifikasi
- **Kasus Nyata Teridentifikasi pada Dataset Kematangan** *(DATA ASLI)*: Satu-satunya sampel uji yang menyebabkan `DINOv3-ConvNeXt-Tiny` tertahan pada `99.69%` (`319/320`) adalah **`m_mentah (351).jpg`** (label asli `1 Mentah` diprediksi sebagai `2 Setengah Matang`). Secara visual, pencahayaan bayangan di atas latar pasir terang membuat ujung bawah propagul tampak menguning/kecokelatan, menyerupai fase transisi menuju setengah matang.

> ⚠️ **[DATA DUMMY — WAJIB DILENGKAPI DENGAN GALERI CITRA ERROR ASLI]**  
> Untuk sisa kesalahan pada model lain (`1` pada Buah `DINOv3`, `4` pada Buah `Scratch`, `6` pada Daun `Scratch`, `2` pada Kematangan `Scratch`, dan `3` pada Kematangan `Next-ViT-Small`), lengkapi deskripsi nama berkas dan persentase keyakinan (*confidence*) dari grafik *Error Analysis* hasil eksekusi:
> - *Contoh sementara (DUMMY)*: Pada Buah `DINOv3`, satu kesalahan terjadi pada `Stylosa/<nama_file_dummy>.jpg` (`conf: 54.2%`) karena kemiripan sudut lekuk pangkal buah. Pada Daun `Scratch`, mayoritas dari `6` kesalahan berasal dari `4` sampel *Bruguiera gymnorhiza* yang memiliki pencahayaan tepi daun menyerupai spesies pembanding.

> **[TEMPAT GAMBAR 3.6]**  
> *Tempelkan grid citra uji yang gagal diklasifikasikan beserta label asli, prediksi, dan confidence (`error_grid_*.png`).*  
> **Caption**: *Gambar 3.6 Sampel Data Uji yang Salah Diprediksi (*Misclassified Samples*) beserta Skor Kepercayaan Model.*

#### B. Interpretabilitas Spasial (*Grad-CAM*)
> ⚠️ **[DATA DUMMY — WAJIB DIVERIFIKASI DARI OVERLAY GRAD-CAM HASIL EKSEKUSI]**  
> Pemetaan gradien (*Grad-CAM*) (Selvaraju et al., 2017) pada lapisan konvolusi akhir digunakan untuk membuktikan bahwa keputusan klasifikasi bertumpu pada organ mangrove, bukan artefak latar belakang atau area *letterbox padding*.  
> - *Hipotesis pengamatan sementara (DUMMY — sesuaikan dengan heatmap aktual)*: `DINOv3-ConvNeXt-Tiny` dan `Next-ViT-Small` memusatkan aktivasi secara rapat di sepanjang badan propagul (`Buah`), pertulangan serta tepi helaian (`Daun`), dan area perubahan warna propagul (`Kematangan`), sementara `ConvNeXt-Tiny (From Scratch)` pada dataset kecil cenderung memiliki sebaran aktivasi yang sedikit melebar menuju tepi latar.

> **[TEMPAT GAMBAR 3.7]**  
> *Tempelkan grid perbandingan peta aktivasi Grad-CAM antar ketiga model untuk ketiga dataset (`gradcam_comparison.png`).*  
> **Caption**: *Gambar 3.7 Perbandingan Peta Aktivasi Spasial Grad-CAM antara DINOv3-ConvNeXt-Tiny, ConvNeXt-Tiny (From Scratch), dan Next-ViT-Small.*

---

### 3.5 Refleksi, Kendala Teknis dan Solusi (*Reflection & Challenges*)
1. **Ketidakstabilan Pelatihan *From Scratch***: Inisialisasi acak `ConvNeXt-Tiny` pada ratusan citra sempat mengalami *mode collapse* akibat *learning rate* dan *weight decay* yang terlalu agresif. Masalah teratasi melalui *Linear Warmup*, penurunan LR (`1.5×10⁻⁴`), *gradient clipping*, serta pemilihan resolusi `384×384`.
2. **Penanganan Rasio Aspek Ekstrem & Kebocoran Data**: *Squashing* langsung pada buah berasio `8.5:1` merusak bentuk morfologis, sementara data daun teraugmentasi berisiko membocorkan informasi validasi. Penerapan *Letterbox Padding* dan penggunaan data murni asli memastikan evaluasi berjalan objektif.
3. **Efisiensi Penghentian Dini (*Early Stopping*) pada Model *Pretrained***: Ketika *validation F1-score* telah menyentuh `1.0000` di epoch awal (seperti pada `Next-ViT-Small`), perbaikan *validation loss* yang sangat mikroskopis (`< 5×10⁻⁴`) berpotensi membuat pelatihan terus berjalan hingga batas maksimum epoch tanpa peningkatan akurasi berarti. Penetapan ambang *delta loss* yang cukup ketat membantu menghemat waktu komputasi GPU.

---

## BAB IV — PENUTUP

### 4.1 Kesimpulan
1. Desain pra-pemrosesan dan augmentasi yang adaptif per domain—*Letterbox Padding* berwarna hitam untuk `Buah`/`Kematangan`, *padding* dan rotasi penuh berbasis warna median tepi untuk `Daun`, serta penonaktifan *color jitter* pada `Kematangan`—berhasil mempertahankan ciri biologis utama di seluruh dataset.
2. Pada evaluasi menyeluruh `3 Dataset × 3 Arsitektur`:
   - **`DINOv3-ConvNeXt-Tiny`** memberikan performa keseluruhan paling konsisten (rata-rata **`99.77%`**: Buah `99.63%`, Daun `100.00%`, Kematangan `99.69%`) dengan kecepatan konvergensi tercepat (`6–13` epoch).
   - **`Next-ViT-Small`** menunjukkan keunggulan arsitektur hibrida konvolusi–atensi pada resolusi `384×384` dengan menyapu bersih akurasi **`100.00%`** pada `Buah` dan `Daun`, serta **`99.06%`** pada `Kematangan` (rata-rata **`99.69%`**).
   - **`ConvNeXt-Tiny (From Scratch)`** membuktikan bahwa tanpa bobot *pretraining* pun model mampu mencapai akurasi tinggi setelah penyetelan studi ablasi: **`98.53%`** pada `Buah` (`98.90%` pada resep ablasi V3), **`96.39%`** pada `Daun`, dan **`99.38%`** pada `Kematangan`.
3. Studi ablasi dan analisis kesalahan mengonfirmasi bahwa faktor utama pembatas performa di `From Scratch` adalah ketersediaan jumlah sampel latih per kelas (terlihat pada 4 kelas `Daun`), sedangkan di tugas `Kematangan`, kesalahan tunggal berasal dari sampel warna transisi alami.

### 4.2 Saran dan Pengembangan Lanjutan (*Future Improvement*)
1. **Inklusi Kelas Penuh & Data Transisi**: Mengikutsertakan kembali kelas `3 Mendekati Matang` pada skenario evaluasi 3-kelas `Kematangan` serta menambah citra lapangan pada zona transisi warna.
2. **Validasi Silang (*K-Fold Cross-Validation*) & *Test-Time Augmentation (TTA)***: Menerapkan *5-Fold Stratified CV* untuk menguji varians performa serta menguji *TTA* ringan guna meningkatkan ketahanan prediksi pada sampel perbatasan.
3. **Optimasi Deployment**: Mengonversi model terbaik ke format ringan (*ONNX* atau *TorchScript/TFLite*) agar siap diintegrasikan ke aplikasi pemantauan mangrove di lapangan.

---

## DAFTAR PUSTAKA

- Li, J., Xia, X., Li, W., Li, H., Wang, X., Xiao, X., Wang, R., Zheng, M., & Pan, X. (2022). Next-ViT: Next Generation Vision Transformer for Efficient Deployment in Realistic Industrial Scenarios. *arXiv preprint arXiv:2207.05501*.
- Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2999–3007. https://doi.org/10.1109/ICCV.2017.324
- Liu, Z., Mao, J., Wu, C., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., Tolan, J., Brandt, J., Couprie, C., Mairal, J., Jégou, H., Labatut, P., & Bojanowski, P. (2025). DINOv3. *arXiv preprint arXiv:2508.10104*.
