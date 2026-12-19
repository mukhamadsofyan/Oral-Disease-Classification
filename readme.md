<div align="center">

# GigiLens

### Klasifikasi Penyakit Gigi dan Mulut dari Foto Intraoral
**MobileNetV2 vs EfficientNetB0 · Transfer Learning · Grad-CAM · Aplikasi Web Streamlit**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Proyek-Ujian%20Akhir%20ML%202026-0B2E8A)

<!-- DEMO:START -->
<!-- DEMO:END -->

</div>

---

Proyek ini membangun sistem yang menerima **satu foto dari dalam mulut** dan menebak kondisinya ke dalam enam kelas: karang gigi, gigi berlubang, radang gusi, hipodonsia, sariawan, dan perubahan warna gigi. Dua arsitektur CNN dibandingkan dengan perlakuan yang identik, hasilnya dijelaskan lewat **Grad-CAM**, lalu model dipasang dalam aplikasi web yang bisa dicoba langsung.

<!-- HIGHLIGHTS:START -->
<!-- HIGHLIGHTS:END -->

## Daftar Isi

1. [Latar Belakang dan Tujuan](#latar-belakang-dan-tujuan)
2. [Dataset](#dataset)
3. [Metodologi](#metodologi)
4. [Model Description](#model-description)
5. [Results and Analysis](#results-and-analysis)
6. [Kesesuaian dengan Ketentuan Modul](#kesesuaian-dengan-ketentuan-modul)
7. [Aplikasi Web](#aplikasi-web)
8. [Struktur Repositori](#struktur-repositori)
9. [Cara Menjalankan](#cara-menjalankan)
10. [Keterbatasan dan Etika](#keterbatasan-dan-etika)
11. [Referensi](#referensi)
12. [Pembuat](#pembuat)

---

## Latar Belakang dan Tujuan

Penyakit gigi dan mulut umumnya terlihat jelas pada foto dari dalam mulut: bercak gelap pada gigi, gusi yang merah dan bengkak, atau luka pada jaringan lunak. Namun banyak orang tidak tahu apakah keluhannya perlu segera diperiksa. Proyek ini mencoba menjawab pertanyaan sederhana: **apakah foto ponsel dari dalam mulut cukup untuk memberi perkiraan awal yang berguna, dan bagian foto mana yang dipakai model untuk memutuskan?**

Tujuan teknis:

- Membandingkan dua arsitektur ringan (MobileNetV2 dan EfficientNetB0) pada tugas klasifikasi citra enam kelas dengan protokol yang sama dan adil.
- Menjaga validitas evaluasi: data kembar dibuang, pembagian data dilakukan sebelum augmentasi, dan hasil diuji secara statistik.
- Membuat keputusan model dapat diperiksa lewat peta Grad-CAM, bukan hanya angka akurasi.
- Menyediakan aplikasi web yang jujur: ketika keyakinan rendah, aplikasi menjawab "Belum yakin" dan tidak memaksa menebak.

Sistem ini adalah **alat edukasi**. Hasilnya bukan diagnosis medis.

## Dataset

| | |
|---|---|
| Nama | Oral Diseases |
| Sumber | [Kaggle, `salmansajid05/oral-diseases`](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) |
| Jenis | Foto intraoral, klasifikasi multikelas |
| Kelas | 6 (lihat tabel di bawah) |
| Lisensi | Mengikuti halaman dataset di Kaggle |

Dataset di Kaggle memuat beberapa folder: foto asli per kelas, folder hasil augmentasi bawaan, dan satu folder anotasi YOLO untuk deteksi objek. Proyek ini **hanya memakai foto asli per kelas**. Folder augmentasi bawaan dan folder YOLO dilewati, supaya jumlah dan rasio augmentasi bisa dihitung dan dibuktikan sendiri.

| Kelas | Keterangan singkat |
|---|---|
| `calculus` | Karang gigi: plak yang mengeras di gigi dan garis gusi |
| `caries` | Gigi berlubang akibat demineralisasi email |
| `gingivitis` | Radang gusi: merah, bengkak, mudah berdarah |
| `hypodontia` | Satu atau lebih gigi permanen tidak tumbuh sejak lahir |
| `mouth_ulcer` | Sariawan: luka dangkal pada jaringan lunak mulut |
| `tooth_discoloration` | Gigi kuning, cokelat, atau abu-abu |

### Pembersihan data

Dataset publik semacam ini sering memuat foto kembar atau hampir kembar. Jika satu foto muncul di data latih dan data uji, akurasi terlihat bagus tetapi tidak jujur. Karena itu pembersihan dilakukan **sebelum** pembagian data:

1. **Cek integritas**: berkas yang tidak bisa dibuka dibuang.
2. **Duplikat persis**: dideteksi dengan hash MD5.
3. **Duplikat hampir sama** (ukuran atau kompresi berbeda): dideteksi dengan *difference hash* 64-bit; dua gambar dianggap kembar bila selisih bit (jarak Hamming) tidak lebih dari 3. Pengelompokan memakai union-find.
4. **Kembar berlabel berbeda** (foto sama tetapi masuk dua kelas): dibuang seluruhnya karena labelnya tidak bisa dipercaya.

### Komposisi data

<!-- DATASET:START -->
<!-- DATASET:END -->

![Distribusi kelas](oral_output/figures/01_distribusi_kelas.png)

![Contoh foto per kelas](oral_output/figures/02_contoh_per_kelas.png)

## Metodologi

```mermaid
flowchart LR
    A[Dataset original] --> B[Cek integritas]
    B --> C[Hapus duplikat<br/>MD5 + dHash]
    C --> D[Split 70/15/15<br/>stratified]
    D --> E[Augmentasi offline<br/>hanya data latih]
    E --> F[Latih MobileNetV2]
    E --> G[Latih EfficientNetB0]
    F --> H[Evaluasi data uji]
    G --> H
    H --> I[Grad-CAM + analisis kesalahan]
    I --> J[Aplikasi web Streamlit]
```

### Pembagian data

Data dibagi **70% latih, 15% validasi, 15% uji** secara *stratified* (proporsi kelas dijaga) dengan seed tetap. Pembagian dilakukan **sebelum augmentasi**, sehingga tidak ada turunan augmentasi dari foto uji yang bocor ke data latih. Data validasi dipakai untuk *early stopping* dan penjadwalan learning rate. Data uji hanya dipakai sekali di akhir.

### Augmentasi

Augmentasi dibuat **offline sebagai berkas gambar** (bukan sekadar transformasi saat training) agar jumlah dan rasionya bisa dibuktikan. Aturan modul: rasio asli : augmentasi maksimal **1 : 4**.

| Transformasi | Rentang |
|---|---|
| Flip horizontal | acak |
| Rotasi | ±15° dengan pemotongan tengah (tanpa sudut hitam) |
| Zoom | potong 85-100% lalu ubah ukuran |
| Kecerahan dan kontras | ±15% |
| Blur ringan | radius kecil |

Warna (hue dan saturasi) **sengaja tidak diubah**, karena warna adalah petunjuk klinis utama: merah pada gusi, cokelat pada gigi berlubang, kuning pada karang gigi.

Kelas diseimbangkan lebih dulu, lalu ditambah sampai target total tercapai, dengan batas atas 4 kali jumlah foto asli latih per kelas. Batas ini diperiksa dengan `assert` di notebook.

### Pra-pemrosesan

- Ukuran masukan 224 × 224, interpolasi bilinear (sama persis saat training dan saat aplikasi web).
- Normalisasi ImageNet dilakukan **di dalam model**, sehingga model yang disimpan langsung menerima piksel 0-255. Aplikasi web tidak perlu menulis ulang pra-pemrosesan, dan Grad-CAM memakai masukan yang sama.

## Model Description

Kedua model memakai bobot ImageNet dari `torchvision`, dengan susunan identik agar perbandingannya adil:

`Gambar 224×224×3` → normalisasi ImageNet → **backbone terlatih** → `AdaptiveAvgPool` → `Dropout(0,3)` → `Linear(1280, 6)`

| | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| Gagasan utama | *Depthwise separable convolution* dan *inverted residual* | *Compound scaling* (lebar, kedalaman, resolusi) dan blok squeeze-and-excitation |
| Parameter total (6 kelas) | 2.231.558 | 4.015.234 |
| Keunggulan yang diharapkan | Ringan dan cepat | Lebih akurat per parameter |

### Strategi training dua fase

| | Fase 1: kepala saja | Fase 2: fine-tuning |
|---|---|---|
| Yang dilatih | Hanya lapisan klasifikasi baru | Kepala + 30% blok teratas backbone |
| Learning rate | 1e-3 | 1e-5 |
| Epoch maksimal | 10 | 25 |
| Kesabaran *early stopping* | 4 | 5 |

Pengaturan bersama:

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Loss | Cross-entropy dengan *label smoothing* 0,1 |
| Regularisasi | Dropout 0,3 |
| Penjadwal LR | `ReduceLROnPlateau` (faktor 0,3, kesabaran 2) |
| Batch | 32 |
| Presisi | Campuran (float16) di GPU |
| BatchNorm backbone | Dibekukan dan berjalan di mode inferensi |
| Pemilihan bobot | Bobot dengan `val_loss` terendah; bila fine-tuning tidak membaik, dipakai bobot fase 1 |
| Seed | 42 |

Alasan memakai dua fase: kepala baru yang masih acak dapat merusak bobot ImageNet bila seluruh jaringan langsung dilatih. Kepala dilatih lebih dulu, baru sebagian backbone disesuaikan dengan learning rate yang sangat kecil.

## Results and Analysis

Semua angka di bagian ini diukur pada **data uji** yang tidak pernah dipakai saat training maupun pemilihan model.

<!-- RESULTS:START -->
<!-- RESULTS:END -->

### Kurva belajar

| MobileNetV2 | EfficientNetB0 |
|---|---|
| ![Kurva MobileNetV2](oral_output/figures/04_kurva_MobileNetV2.png) | ![Kurva EfficientNetB0](oral_output/figures/04_kurva_EfficientNetB0.png) |

Garis putus-putus menandai awal fine-tuning.

### Perbandingan model

![Perbandingan model](oral_output/figures/10_perbandingan_model.png)

### Matriks konfusi

| MobileNetV2 | EfficientNetB0 |
|---|---|
| ![Confusion MobileNetV2](oral_output/figures/06_confusion_MobileNetV2.png) | ![Confusion EfficientNetB0](oral_output/figures/06_confusion_EfficientNetB0.png) |

### Penjelasan keputusan model (Grad-CAM)

Grad-CAM menghitung bagian foto yang paling memengaruhi skor kelas terpilih. Area merah/kuning berarti pengaruh tinggi.

![Grad-CAM per kelas](oral_output/figures/08_gradcam_per_kelas.png)

Contoh prediksi yang **salah**, untuk memeriksa apakah model melihat bagian yang masuk akal:

![Grad-CAM prediksi salah](oral_output/figures/09_gradcam_salah.png)

Cara membaca: bila area terang jatuh pada bagian yang bermasalah (bercak pada gigi, gusi yang meradang), keputusan masuk akal. Bila jatuh pada bibir, latar, atau alat bantu, model kemungkinan memanfaatkan petunjuk yang tidak relevan.

### Analisis kesalahan

| MobileNetV2 | EfficientNetB0 |
|---|---|
| ![Kesalahan MobileNetV2](oral_output/figures/07_kesalahan_MobileNetV2.png) | ![Kesalahan EfficientNetB0](oral_output/figures/07_kesalahan_EfficientNetB0.png) |

<!-- ANALYSIS:START -->
<!-- ANALYSIS:END -->

## Kesesuaian dengan Ketentuan Modul

<!-- COMPLIANCE:START -->
<!-- COMPLIANCE:END -->

Dua ketentuan lain dipenuhi oleh komponen proyek: **XAI** lewat Grad-CAM, dan **deployment web** lewat aplikasi Streamlit di folder `app/`. Sumber dataset dicantumkan pada bagian [Dataset](#dataset).

## Aplikasi Web

Aplikasi **GigiLens** dibuat dengan Streamlit dan memuat model hasil training secara langsung.

| Fitur | Keterangan |
|---|---|
| Unggah atau kamera | Foto JPG, PNG, atau WEBP hingga 10 MB |
| Dua model sekaligus | Aplikasi menandai bila MobileNetV2 dan EfficientNetB0 berbeda pendapat |
| Grad-CAM interaktif | Geser garis untuk membandingkan foto dengan peta panas |
| Batas keyakinan | Di bawah 60% aplikasi menjawab "Belum yakin" |
| Saran perawatan | Ciri, penyebab umum, perawatan awal, dan kapan ke dokter gigi |
| Peringatan keselamatan | Tanda yang perlu segera ke dokter ditampilkan pada setiap hasil |
| Laporan | Hasil dapat diunduh sebagai berkas HTML |
| Privasi | Foto hanya diproses di memori dan tidak disimpan di server |

<!-- SCREENSHOTS:START -->
<!-- SCREENSHOTS:END -->

## Struktur Repositori

```
.
├── app/
│   ├── app.py                  # aplikasi web Streamlit
│   ├── foto.png                # foto pembuat (ditampilkan di halaman web)
│   ├── requirements.txt
│   └── .streamlit/config.toml  # tema
├── notebook/
│   └── Oral_Disease_Classification_PyTorch.ipynb   # seluruh pipeline: data, augmentasi, training, evaluasi
├── oral_output/                # keluaran notebook
│   ├── models/                 # MobileNetV2_best.pt, EfficientNetB0_best.pt
│   ├── figures/                # grafik dan Grad-CAM
│   ├── tables/                 # tabel hasil (CSV)
│   └── class_names.json
├── make_readme.py              # mengisi angka README dari oral_output/tables
├── .gitignore
└── README.md
```

Dataset (`data/`) dan hasil augmentasi (`oral_output/augmented_train/`) **tidak** disertakan di repositori karena ukurannya besar. Dataset diunduh dari tautan Kaggle di atas; hasil augmentasi dibuat ulang oleh notebook.

## Cara Menjalankan

### 1. Persiapan lingkungan

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

Pasang PyTorch **versi CUDA** dari [pytorch.org](https://pytorch.org/get-started/locally/). Di Windows, `pip install torch` biasa sering memasang versi CPU saja. Periksa dengan:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # harus True dan berakhiran +cu...
pip install pandas scikit-learn scipy matplotlib pillow tqdm jupyterlab ipykernel streamlit
```

### 2. Menyiapkan data

Unduh dataset dari Kaggle dan letakkan folder kelasnya di `data/` (satu folder per kelas). Folder `augment` dan `yolo` akan dilewati otomatis.

### 3. Melatih model

Buka `notebook/Oral_Disease_Classification_PyTorch.ipynb`, pilih kernel dari `.venv`, lalu *Run All*. Notebook mendeteksi `../data` sendiri dan menulis hasil ke `oral_output/`. Bila memori GPU 6 GB tidak cukup, turunkan `BATCH_SIZE` menjadi 16.

### 4. Menjalankan aplikasi web

```bash
cd app
streamlit run app.py
```

Aplikasi membaca model dari `../oral_output/models`.

### 5. Memperbarui README

```bash
python make_readme.py
```

Skrip membaca `oral_output/tables/` dan mengisi bagian angka pada README ini. Tautan demo dapat ditambahkan dengan `python make_readme.py --demo https://alamat-demo-anda`.

## Keterbatasan dan Etika

- **Bukan alat diagnosis.** Hasil adalah perkiraan awal untuk edukasi. Diagnosis dan rencana perawatan tetap oleh dokter gigi.
- **Data publik, bukan data klinis.** Foto berasal dari dataset Kaggle; kualitas, alat bantu (misalnya retraktor bibir), dan kondisi pencahayaan dapat berbeda dari foto ponsel pengguna sehari-hari.
- **Pelabelan tidak diverifikasi.** Label berasal dari pengunggah dataset dan tidak diaudit oleh dokter gigi dalam proyek ini.
- **Kelas terbatas.** Hanya enam kondisi yang dikenali. Foto dengan kondisi lain tetap akan dipaksa ke salah satu kelas, itulah sebabnya ada ambang keyakinan dan peringatan pada aplikasi.
- **Keragaman pasien tidak diketahui.** Dataset tidak menyertakan informasi usia, etnis, atau tipe kulit, sehingga performa pada kelompok tertentu tidak dapat dinilai.
- **Privasi.** Aplikasi tidak menyimpan foto pengguna.

## Referensi

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
2. Tan, M., Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
3. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
4. Deng, J., et al. (2009). *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR.
5. Szegedy, C., et al. (2016). *Rethinking the Inception Architecture for Computer Vision* (label smoothing). CVPR.
6. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS.
7. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2).
8. Dataset: *Oral Diseases*, Kaggle, [salmansajid05/oral-diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases).

## Pembuat

**Mukhamad Sofyan**
NIM 202310370311135 · Universitas Muhammadiyah Malang
Ujian Akhir Machine Learning 2026