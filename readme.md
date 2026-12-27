<div align="center">

# GigiLens

### Klasifikasi Penyakit Gigi dan Mulut dari Foto Intraoral
**MobileNetV2 vs EfficientNetB0 · Transfer Learning · Grad-CAM · Aplikasi Web Streamlit**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy%20ensemble-94,6%25-2E9E6B)
![Status](https://img.shields.io/badge/Proyek-Ujian%20Akhir%20ML%202026-0B2E8A)

[**Coba aplikasinya &rarr;**](https://gigilens-ai.streamlit.app/) &nbsp;·&nbsp; [**Kode di GitHub**](https://github.com/mukhamadsofyan/Oral-Disease-Classification)

</div>

---

Proyek ini membangun sistem yang menerima **satu foto dari dalam mulut** dan menebak kondisinya ke dalam enam kelas: karang gigi, gigi berlubang, radang gusi, hipodonsia, sariawan, dan perubahan warna gigi. Dua arsitektur CNN dibandingkan dengan perlakuan yang identik, keputusan model dijelaskan lewat **Grad-CAM**, lalu model dipasang dalam aplikasi web yang bisa dicoba langsung.

## Ringkasan Hasil

Semua angka diukur pada **367 foto uji** yang tidak pernah dipakai saat training maupun pemilihan model.

| | MobileNetV2 | EfficientNetB0 | Ensemble |
|---|---:|---:|---:|
| Accuracy | 92,92% | 93,19% | **94,55%** |
| F1 macro | 0,8828 | 0,8943 | **0,9057** |
| ROC-AUC (OvR) | 0,9792 | **0,9925** | 0,9911 |
| Parameter | 2,23 juta | 4,02 juta | 6,25 juta |

- **Ensemble** (rata-rata probabilitas kedua model) memberi hasil terbaik: 347 dari 367 foto uji benar, lima foto lebih banyak daripada model tunggal terbaik.
- **Selisih MobileNetV2 dan EfficientNetB0 tidak signifikan secara statistik** (uji McNemar p = 1,000). Keduanya setara; MobileNetV2 dua kali lebih ringan.
- **Kelas tersulit** adalah gigi berlubang dan perubahan warna gigi (F1 sekitar 0,72 sampai 0,76). Keduanya paling sedikit datanya dan paling sering tertukar satu sama lain.
- **Temuan dataset:** dari 5.563 foto asli di Kaggle, hanya **2.442 yang unik dan berlabel konsisten**. Sisanya duplikat atau muncul pada dua kelas sekaligus (lihat [Dataset](#dataset)).

## Daftar Isi

1. [Project Description](#project-description)
2. [Dataset](#dataset)
3. [Metodologi](#metodologi)
4. [Model Description](#model-description)
5. [Results and Analysis](#results-and-analysis)
6. [Aplikasi Web dan Kreativitas](#aplikasi-web-dan-kreativitas)
7. [Struktur Repositori](#struktur-repositori)
8. [Installation Steps](#installation-steps)
9. [Live Demo](#live-demo)
10. [Keterbatasan dan Etika](#keterbatasan-dan-etika)
11. [Pembuat](#pembuat)

---

## Project Description

> *Latar belakang dan tujuan pengembangan.*

Penyakit gigi dan mulut umumnya terlihat jelas pada foto dari dalam mulut: bercak gelap pada gigi, gusi yang merah dan bengkak, atau luka pada jaringan lunak. Namun banyak orang tidak tahu apakah keluhannya perlu segera diperiksa. Proyek ini mencoba menjawab pertanyaan sederhana: **apakah foto ponsel dari dalam mulut cukup untuk memberi perkiraan awal yang berguna, dan bagian foto mana yang dipakai model untuk memutuskan?**

Tujuan teknis:

- Membandingkan dua arsitektur ringan (MobileNetV2 dan EfficientNetB0) pada klasifikasi citra enam kelas dengan protokol yang sama dan adil.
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

Dataset di Kaggle memuat 13.862 gambar dalam beberapa jenis folder: foto asli per kelas, folder hasil augmentasi bawaan, dan satu folder anotasi YOLO untuk deteksi objek. Proyek ini **hanya memakai foto asli per kelas** (5.563 gambar). Folder augmentasi bawaan dan folder YOLO dilewati, supaya jumlah dan rasio augmentasi bisa dihitung dan dibuktikan sendiri.

| Kelas | Keterangan singkat |
|---|---|
| `calculus` | Karang gigi: plak yang mengeras di gigi dan garis gusi |
| `caries` | Gigi berlubang akibat demineralisasi email |
| `gingivitis` | Radang gusi: merah, bengkak, mudah berdarah |
| `hypodontia` | Satu atau lebih gigi permanen tidak tumbuh sejak lahir |
| `mouth_ulcer` | Sariawan: luka dangkal pada jaringan lunak mulut |
| `tooth_discoloration` | Gigi kuning, cokelat, atau abu-abu |

### Pembersihan data

Jika satu foto muncul di data latih dan data uji, akurasi terlihat bagus tetapi tidak jujur. Karena itu pembersihan dilakukan **sebelum** pembagian data:

1. **Cek integritas**: berkas yang tidak bisa dibuka dibuang (hasil: 0 berkas rusak).
2. **Duplikat persis**: dideteksi dengan hash MD5.
3. **Duplikat hampir sama** (ukuran atau kompresi berbeda): dideteksi dengan *difference hash* 64-bit; dua gambar dianggap kembar bila selisih bit (jarak Hamming) tidak lebih dari 3. Pengelompokan memakai union-find.
4. **Kembar berlabel berbeda** (foto sama tetapi masuk dua kelas): dibuang seluruhnya karena labelnya tidak bisa dipercaya.

Hasilnya cukup mengejutkan:

| Temuan | Jumlah |
|---|---:|
| Foto asli sebelum pembersihan | 5.563 |
| Duplikat persis (MD5) | 1.664 |
| Duplikat atau mirip (dHash ≤ 3 bit, termasuk MD5) | 2.866 |
| Dibuang karena labelnya konflik antar kelas | 1.554 |
| Dibuang sebagai salinan | 1.567 |
| **Foto unik tersisa** | **2.442** |

| Kelas | Sebelum | Sesudah | Dibuang |
|---|---:|---:|---:|
| calculus | 1.296 | 278 | 78,5% |
| caries | 219 | 180 | 17,8% |
| gingivitis | 2.349 | 804 | 65,8% |
| hypodontia | 1.251 | 792 | 36,7% |
| mouth_ulcer | 265 | 224 | 15,5% |
| tooth_discoloration | 183 | 164 | 10,4% |
| **Total** | **5.563** | **2.442** | **56,1%** |

Lebih dari separuh foto "asli" ternyata salinan atau muncul di lebih dari satu kelas. Seandainya duplikat dibiarkan, foto yang sama bisa berada di data latih dan data uji sehingga akurasi tampak lebih tinggi daripada kemampuan model sebenarnya. Ukuran foto bervariasi: lebar 121 sampai 685 piksel (median 612) dan tinggi 33 sampai 612 piksel (median 405).

### Komposisi data

Setelah pembersihan, data dibagi 70/15/15 secara stratified, lalu augmentasi ditambahkan **hanya pada data latih**.

| Kelas | Latih (asli) | Latih (augmentasi) | Latih (total) | Validasi | Uji | Asli total |
|---|---:|---:|---:|---:|---:|---:|
| calculus | 194 | 440 | 634 | 42 | 42 | 278 |
| caries | 126 | 449 | 575 | 27 | 27 | 180 |
| gingivitis | 563 | 388 | 951 | 120 | 121 | 804 |
| hypodontia | 554 | 389 | 943 | 119 | 119 | 792 |
| mouth_ulcer | 157 | 445 | 602 | 33 | 34 | 224 |
| tooth_discoloration | 115 | 451 | 566 | 25 | 24 | 164 |
| **Total** | **1.709** | **2.562** | **4.271** | **366** | **367** | **2.442** |

Total dataset akhir (asli + augmentasi) adalah **5.004 gambar**. Pemeriksaan akhir menunjukkan tidak ada foto kembar lintas data latih, validasi, dan uji (MD5 dan dHash pada ketiga pasangan: 0 kembar).

![Distribusi kelas](oral_output/figures/01_distribusi_kelas.png)

![Contoh foto per kelas](oral_output/figures/02_contoh_per_kelas.png)

## Metodologi

```mermaid
flowchart LR
    A[Dataset original<br/>5.563 foto] --> B[Cek integritas]
    B --> C[Hapus duplikat<br/>MD5 + dHash<br/>2.442 foto unik]
    C --> D[Split 70/15/15<br/>stratified]
    D --> E[Augmentasi offline<br/>hanya data latih]
    E --> F[Latih MobileNetV2]
    E --> G[Latih EfficientNetB0]
    F --> H[Evaluasi data uji<br/>+ ensemble]
    G --> H
    H --> I[Grad-CAM + analisis kesalahan]
    I --> J[Aplikasi web Streamlit]
```

### Pembagian data

Data dibagi **70% latih (1.709), 15% validasi (366), 15% uji (367)** secara *stratified* (proporsi kelas dijaga) dengan seed 42. Pembagian dilakukan **sebelum augmentasi**, sehingga tidak ada turunan augmentasi dari foto uji yang bocor ke data latih. Data validasi dipakai untuk *early stopping* dan penjadwalan learning rate. Data uji hanya dipakai di akhir.

### Augmentasi

Augmentasi dibuat **offline sebagai berkas gambar** (bukan sekadar transformasi saat training) agar jumlah dan rasionya bisa dibuktikan. Aturan modul: rasio asli : augmentasi maksimal **1 : 4**.

| Transformasi | Rentang |
|---|---|
| Flip horizontal | peluang 50% |
| Rotasi | ±15° dengan pemotongan tengah (tanpa sudut hitam) |
| Zoom | potong 85-100% lalu ubah ukuran |
| Kecerahan dan kontras | ×0,85 sampai ×1,15 |
| Blur ringan | peluang 20%, radius 0,3 sampai 0,9 |

Warna (hue dan saturasi) **sengaja tidak diubah**, karena warna adalah petunjuk klinis utama: merah pada gusi, cokelat pada gigi berlubang, kuning pada karang gigi.

Kelas diseimbangkan lebih dulu, lalu ditambah sampai total mencapai target 5.000, dengan batas atas 4 kali jumlah foto asli latih per kelas (diperiksa dengan `assert` di notebook).

| Kelas | Latih asli | Augmentasi | Rasio augmentasi : asli |
|---|---:|---:|---:|
| calculus | 194 | 440 | 2,27 |
| caries | 126 | 449 | 3,56 |
| gingivitis | 563 | 388 | 0,69 |
| hypodontia | 554 | 389 | 0,70 |
| mouth_ulcer | 157 | 445 | 2,83 |
| tooth_discoloration | 115 | 451 | 3,92 |

Rasio keseluruhan adalah **1 : 1,05** (2.562 augmentasi terhadap 2.442 foto asli), dan rasio terbesar per kelas **1 : 3,92**, keduanya di bawah batas 1 : 4.

![Contoh augmentasi](oral_output/figures/03_contoh_augmentasi.png)

### Pra-pemrosesan

- Ukuran masukan 224 × 224, interpolasi bilinear (sama persis saat training dan saat aplikasi web).
- Normalisasi ImageNet dilakukan **di dalam model**, sehingga model yang disimpan langsung menerima piksel 0-255. Aplikasi web tidak perlu menulis ulang pra-pemrosesan, dan Grad-CAM memakai masukan yang sama.
- Rasio kelas terbesar terhadap terkecil di data latih setelah augmentasi adalah 1,68 (951 berbanding 566). Bobot kelas tidak dipakai (`USE_CLASS_WEIGHT = False`) karena ketimpangannya sudah ringan.

## Model Description

> *Penjelasan model yang dipakai dan analisis kinerjanya.*

Kedua model memakai bobot ImageNet dari `torchvision`, dengan susunan identik agar perbandingannya adil:

`Gambar 224×224×3` → normalisasi ImageNet → **backbone terlatih** → `AdaptiveAvgPool` → `Dropout(0,3)` → `Linear(1280, 6)`

| | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| Gagasan utama | *Depthwise separable convolution* dan *inverted residual* | *Compound scaling* (lebar, kedalaman, resolusi) dan blok squeeze-and-excitation |
| Parameter total (6 kelas) | 2.231.558 | 4.015.234 |
| Parameter terlatih fase 1 / fase 2 | 7.686 / 1.786.822 | 7.686 / 3.137.570 |
| Ukuran berkas model | 9,17 MB | 16,36 MB |
| Waktu training (RTX 4050 Laptop) | 4,6 menit | 10,5 menit |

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

### Perilaku training

| Model | Fase 1: val. accuracy akhir | Fase 2: val. accuracy akhir | `val_loss` terbaik |
|---|---:|---:|---:|
| MobileNetV2 | 81,15% | 89,62% | 0,6739 (epoch 25) |
| EfficientNetB0 | 86,07% | 88,80% | 0,6652 (epoch 25) |

- **Fine-tuning jelas membantu**, terutama pada MobileNetV2 (naik sekitar 8,5 poin pada data validasi). EfficientNetB0 sudah kuat sejak fase 1, sehingga kenaikannya lebih kecil (sekitar 2,7 poin).
- **Ada kesenjangan latih-validasi.** Akurasi latih mencapai 100% pada epoch ke-18 sampai ke-19, sedangkan akurasi validasi bertahan di sekitar 89-90%. Model menghafal data latih dengan baik, tetapi data latih sebagian berupa hasil augmentasi dari foto yang sedikit, sehingga ini wajar. Nilai loss yang tidak turun di bawah sekitar 0,45 disebabkan *label smoothing*.
- *Early stopping* tidak terpicu: `val_loss` masih turun pelan sampai epoch terakhir, sehingga epoch lebih banyak mungkin memberi sedikit perbaikan.

| MobileNetV2 | EfficientNetB0 |
|---|---|
| ![Kurva MobileNetV2](oral_output/figures/04_kurva_MobileNetV2.png) | ![Kurva EfficientNetB0](oral_output/figures/04_kurva_EfficientNetB0.png) |

Garis putus-putus menandai awal fine-tuning.

## Results and Analysis

> *Perbandingan model, grafik, dan tabel metrik evaluasi.*

Semua angka di bagian ini diukur pada **data uji (367 foto)** yang tidak pernah dipakai saat training maupun pemilihan model.

### Perbandingan metrik

| Model | Accuracy | Balanced acc. | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | ROC-AUC (OvR) | Kappa | MCC | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 0,9292 | 0,8661 | 0,9078 | 0,8661 | 0,8828 | 0,9266 | 0,9792 | 0,9053 | 0,9060 | 0,3428 |
| EfficientNetB0 | 0,9319 | 0,8831 | 0,9087 | 0,8831 | 0,8943 | 0,9298 | **0,9925** | 0,9092 | 0,9096 | **0,2945** |
| **Ensemble** | **0,9455** | **0,8943** | **0,9202** | **0,8943** | **0,9057** | **0,9434** | 0,9911 | **0,9274** | **0,9278** | 0,3028 |

Accuracy, balanced accuracy, dan F1 macro dilaporkan bersama karena accuracy saja bisa menyesatkan bila kelas tidak seimbang. Kappa dan MCC mengoreksi kecocokan yang terjadi karena kebetulan. *Ensemble* adalah rata-rata probabilitas kedua model.

![Perbandingan model](oral_output/figures/10_perbandingan_model.png)

### Ketidakpastian angka

Karena data uji hanya 367 foto, satu foto yang berbeda mengubah accuracy sekitar 0,27 poin. Interval kepercayaan 95% (Wilson) untuk accuracy:

| Model | Foto benar | Accuracy | Interval 95% |
|---|---:|---:|---:|
| MobileNetV2 | 341 / 367 | 92,9% | 89,8% sampai 95,1% |
| EfficientNetB0 | 342 / 367 | 93,2% | 90,1% sampai 95,3% |
| Ensemble | 347 / 367 | 94,5% | 91,7% sampai 96,4% |

Ketiga interval saling tumpang tindih, jadi urutan antar-model sebaiknya dibaca sebagai kecenderungan, bukan kepastian.

### Uji signifikansi

| Uji | Hasil |
|---|---|
| McNemar, MobileNetV2 vs EfficientNetB0 | MobileNetV2 benar dan EfficientNetB0 salah: 8 foto; sebaliknya: 9 foto. χ² = 0,000, **p = 1,0000** |
| Bootstrap 1.000 kali, F1 macro MobileNetV2 | 0,8817 (95% CI 0,8315 sampai 0,9265) |
| Bootstrap 1.000 kali, F1 macro EfficientNetB0 | 0,8930 (95% CI 0,8462 sampai 0,9357) |
| Selisih F1 macro (MobileNetV2 − EfficientNetB0) | −0,0113 (95% CI −0,0478 sampai +0,0247) |

Interval selisih mencakup nol dan McNemar tidak menolak hipotesis nol, sehingga **tidak ada bukti bahwa salah satu model lebih baik** secara statistik. Pada 17 foto yang diprediksi berbeda benar-salahnya, kedua model hampir seimbang (8 berbanding 9).

### Efisiensi

| Model | Parameter | Ukuran berkas (MB) | Latensi (ms/gambar) | Waktu training (menit) |
|---|---:|---:|---:|---:|
| MobileNetV2 | 2.231.558 | 9,17 | 651,56 | 4,64 |
| EfficientNetB0 | 4.015.234 | 16,36 | 762,19 | 10,51 |

MobileNetV2 memiliki parameter dan ukuran berkas sekitar separuh EfficientNetB0, dilatih 2,3 kali lebih cepat, dan sekitar 15% lebih cepat saat inferensi. Latensi diukur dengan batch 1 pada 30 foto uji di laptop (GPU RTX 4050, float16). Nilai mutlaknya bergantung pada kondisi perangkat saat pengukuran, jadi pakailah untuk perbandingan relatif antar-model, bukan sebagai kecepatan aplikasi.

### Kinerja per kelas

**MobileNetV2**

| Kelas | Precision | Recall | F1 | Jumlah uji |
|---|---:|---:|---:|---:|
| calculus | 0,9535 | 0,9762 | 0,9647 | 42 |
| caries | 0,7308 | 0,7037 | 0,7170 | 27 |
| gingivitis | 0,9504 | 0,9504 | 0,9504 | 121 |
| hypodontia | 0,9297 | 1,0000 | 0,9636 | 119 |
| mouth_ulcer | 1,0000 | 0,9412 | 0,9697 | 34 |
| tooth_discoloration | 0,8824 | 0,6250 | 0,7317 | 24 |
| **Macro avg** | 0,9078 | 0,8661 | 0,8828 | 367 |

**EfficientNetB0**

| Kelas | Precision | Recall | F1 | Jumlah uji |
|---|---:|---:|---:|---:|
| calculus | 0,9302 | 0,9524 | 0,9412 | 42 |
| caries | 0,8261 | 0,7037 | 0,7600 | 27 |
| gingivitis | 0,9417 | 0,9339 | 0,9378 | 121 |
| hypodontia | 0,9444 | 1,0000 | 0,9714 | 119 |
| mouth_ulcer | 1,0000 | 1,0000 | 1,0000 | 34 |
| tooth_discoloration | 0,8095 | 0,7083 | 0,7556 | 24 |
| **Macro avg** | 0,9087 | 0,8831 | 0,8943 | 367 |

![F1 per kelas](oral_output/figures/05_f1_per_kelas.png)

### Matriks konfusi

| MobileNetV2 | EfficientNetB0 |
|---|---|
| ![Confusion MobileNetV2](oral_output/figures/06_confusion_MobileNetV2.png) | ![Confusion EfficientNetB0](oral_output/figures/06_confusion_EfficientNetB0.png) |

Pasangan kelas yang paling sering tertukar:

| MobileNetV2 | Jumlah | | EfficientNetB0 | Jumlah |
|---|---:|---|---|---:|
| tooth_discoloration → caries | 5 | | gingivitis → hypodontia | 6 |
| gingivitis → hypodontia | 5 | | tooth_discoloration → caries | 4 |
| caries → gingivitis | 4 | | caries → tooth_discoloration | 4 |
| tooth_discoloration → hypodontia | 3 | | caries → gingivitis | 3 |
| caries → tooth_discoloration | 2 | | tooth_discoloration → gingivitis | 2 |
| tooth_discoloration → gingivitis | 1 | | gingivitis → calculus | 2 |

### Penjelasan keputusan model (Grad-CAM)

Grad-CAM menghitung bagian foto yang paling memengaruhi skor kelas terpilih. Area merah/kuning berarti pengaruh tinggi. Implementasi diperiksa dengan membandingkan probabilitas model dengan dan tanpa hook Grad-CAM; selisihnya sekitar 0,0001, sehingga peta panas benar-benar berasal dari keputusan model yang sama.

![Grad-CAM per kelas](oral_output/figures/08_gradcam_per_kelas.png)

Pada contoh prediksi **benar** di atas, area terang cenderung jatuh pada bagian yang memang menjadi ciri kelasnya:

- **Hipodonsia**: kedua model memusatkan perhatian pada celah tempat gigi tidak tumbuh.
- **Gigi berlubang**: perhatian jatuh pada gigi yang menghitam dan berlubang.
- **Sariawan**: perhatian jatuh pada luka di lidah.
- **Radang gusi**: perhatian berada di sekitar garis gusi dan sela gigi depan.
- **Perubahan warna gigi**: perhatian berada pada permukaan gigi yang berwarna.
- **Karang gigi**: MobileNetV2 memusatkan perhatian pada gigi depan bawah tempat karang menumpuk. Peta EfficientNetB0 lebih tersebar dan sebagian jatuh di luar deposit, sehingga lebih sulit ditafsirkan.

Contoh prediksi yang **salah**, untuk memeriksa apakah model melihat bagian yang masuk akal:

![Grad-CAM prediksi salah](oral_output/figures/09_gradcam_salah.png)

Pada contoh salah, kesalahannya tampak masuk akal secara visual. Gigi dengan noda hitam yang seharusnya "perubahan warna" diprediksi sebagai "gigi berlubang" karena kedua kondisi sama-sama menampilkan bercak gelap pada gigi, dan peta panas memang jatuh pada bercak itu. Pada foto radang gusi yang miring dengan latar hitam, perhatian model terpecah ke pinggiran foto dan keyakinannya rendah (70% dan 52%). Ini menunjukkan bahwa **keyakinan rendah adalah sinyal yang berguna**, dan menjadi alasan aplikasi menjawab "Belum yakin" di bawah 60%.

### Analisis kesalahan

| MobileNetV2 | EfficientNetB0 |
|---|---|
| ![Kesalahan MobileNetV2](oral_output/figures/07_kesalahan_MobileNetV2.png) | ![Kesalahan EfficientNetB0](oral_output/figures/07_kesalahan_EfficientNetB0.png) |

### Pembahasan

1. **Ensemble paling akurat, tetapi keunggulannya kecil.** Ensemble menaikkan accuracy 1,4 poin dan F1 macro 1,1 poin dibanding EfficientNetB0. Ini sejalan dengan teori bahwa dua model dengan kesalahan yang tidak identik saling menutupi. Namun intervalnya tumpang tindih dengan model tunggal, sehingga kesimpulannya "cenderung lebih baik", bukan "pasti lebih baik". Harga yang dibayar: dua kali komputasi saat inferensi.
2. **Dua arsitektur setara.** EfficientNetB0 unggul tipis pada hampir semua metrik, terutama ROC-AUC (0,9925 berbanding 0,9792), tetapi uji McNemar dan bootstrap tidak menemukan perbedaan nyata. Jika sumber daya terbatas (ponsel atau server kecil), MobileNetV2 adalah pilihan yang masuk akal karena separuh ukurannya.
3. **Kelas kecil adalah titik lemah.** Dua kelas dengan F1 terendah, `caries` (180 foto unik) dan `tooth_discoloration` (164 foto unik), juga dua kelas dengan data paling sedikit. Recall `tooth_discoloration` hanya 0,625 sampai 0,708. Dengan hanya 24 foto uji untuk kelas ini, satu foto salah menurunkan recall sekitar 4 poin.
4. **Kesalahan dominan bersifat visual.** Pertukaran terbanyak adalah `tooth_discoloration` ↔ `caries` (sama-sama bercak gelap) dan `gingivitis` → `hypodontia`. Pada kasus terakhir, dugaan penyebabnya adalah foto radang gusi yang menampilkan gigi depan renggang atau tidak lengkap sehingga mirip pola hipodonsia; dugaan ini belum diuji lebih lanjut. Tidak ada kesalahan yang melibatkan `mouth_ulcer` pada EfficientNetB0 (recall dan precision 1,0), karena sariawan berupa luka jaringan lunak yang berbeda jelas dari kelas lain.
5. **Pembersihan data mengubah gambaran kinerja.** Karena 56% foto asli dibuang sebagai duplikat atau berlabel konflik, angka di atas lebih jujur dibandingkan evaluasi pada data yang tidak dibersihkan. Pada dataset publik yang menyimpan banyak foto kembar, akurasi pada data tanpa pembersihan hampir pasti tampak lebih tinggi.
6. **Pengaruh augmentasi.** Kelas kecil mendapat augmentasi hingga 3,9 kali foto aslinya. Augmentasi membantu mengisi jumlah, tetapi tidak menambah variasi klinis yang sebenarnya, dan kemungkinan ikut menyebabkan kesenjangan latih-validasi.

## Aplikasi Web dan Kreativitas

Aplikasi **GigiLens** dibuat dengan Streamlit dan memuat model hasil training secara langsung. Aplikasi memiliki empat halaman: **Beranda**, **Periksa**, **Penyakit**, dan **Tentang**.

### UI/UX

- Tampilan responsif untuk desktop dan ponsel (menu, kartu, dan slider menyesuaikan lebar layar).
- Alur periksa dibuat bertahap dengan penunjuk langkah: unggah foto, analisis dua model, hasil dan saran.
- Animasi halus (masuk bertahap, kartu muncul saat di-scroll, bar probabilitas dan cincin keyakinan tergambar) yang otomatis dimatikan bagi pengguna dengan pengaturan "kurangi gerakan".
- Aksesibilitas dasar: label ARIA pada penunjuk langkah dan pilihan, serta indikator fokus keyboard yang terlihat.

### Fitur tambahan dan XAI

| Fitur | Keterangan |
|---|---|
| Unggah atau kamera | Foto JPG, PNG, atau WEBP hingga 10 MB, atau ambil langsung dari kamera |
| Foto contoh | Tombol foto contoh per kelas agar aplikasi bisa dicoba tanpa foto sendiri |
| **Grad-CAM interaktif (XAI)** | Geser garis untuk membandingkan foto asli dengan peta panas; kekuatan overlay dapat diatur |
| Dua model dan ensemble | MobileNetV2 dan EfficientNetB0 dijalankan bersamaan, ditambah *ensemble* (rata-rata probabilitas) |
| Model utama otomatis | Model dengan F1 macro tertinggi pada data uji dipilih otomatis (pada hasil di atas: Ensemble); dapat diganti di menu Pengaturan |
| Indikator kesepakatan | Aplikasi menandai bila kedua model berbeda pendapat |
| Visualisasi probabilitas | Bar probabilitas semua kelas untuk tiap model |
| Batas keyakinan | Di bawah 60% aplikasi menjawab "Belum yakin" dan tidak memaksa menebak |
| Saran perawatan | Ciri, penyebab umum, perawatan awal, dan kapan ke dokter gigi |
| Peringatan keselamatan | Tanda yang perlu segera ke dokter ditampilkan pada setiap hasil |
| Cari dokter gigi | Tombol menuju pencarian peta "dokter gigi terdekat" |
| Laporan dan riwayat | Hasil dapat diunduh sebagai berkas HTML; riwayat pemeriksaan sesi ditampilkan |
| Halaman Tentang | Tabel perbandingan model dan efisiensi dibaca langsung dari hasil training |
| Privasi | Foto hanya diproses di memori dan tidak disimpan di server |

### Peningkatan akurasi

Sesuai butir 4c modul, peningkatan kinerja ditempuh dengan beberapa cara yang dapat dilihat pada notebook:

- **Transfer learning dua fase** dengan learning rate berbeda tiap fase dan *fine-tuning* sebagian backbone. Fase 2 menaikkan akurasi validasi MobileNetV2 dari 81,2% menjadi 89,6%.
- **Pra-pemrosesan lebih baik**: pembersihan duplikat dan pembagian data sebelum augmentasi, sehingga hasil evaluasi tidak bocor dan lebih jujur.
- **Regularisasi dan penjadwalan**: dropout, *label smoothing*, *early stopping*, dan `ReduceLROnPlateau`.
- **Ensemble** rata-rata probabilitas kedua model: accuracy naik dari 93,2% (model tunggal terbaik) menjadi 94,5%, dan F1 macro dari 0,8943 menjadi 0,9057.

## Struktur Repositori

```
.
├── app/
│   ├── app.py                  # aplikasi web Streamlit
│   ├── foto.png                # foto pembuat (ditampilkan di halaman web)
│   ├── assets/samples/         # (opsional) foto contoh per kelas untuk situs online
│   ├── requirements.txt
│   └── .streamlit/config.toml  # tema
├── notebook/
│   └── Oral_Disease_Classification_PyTorch.ipynb   # seluruh pipeline: data, augmentasi, training, evaluasi
├── oral_output/                # keluaran notebook
│   ├── models/                 # MobileNetV2_best.pt, EfficientNetB0_best.pt
│   ├── figures/                # grafik dan Grad-CAM
│   ├── tables/                 # tabel hasil (CSV)
│   └── class_names.json
├── .gitignore
└── README.md
```

Dataset (`data/`) dan hasil augmentasi (`oral_output/augmented_train/`) **tidak** disertakan di repositori karena ukurannya besar. Dataset diunduh dari tautan Kaggle di atas; hasil augmentasi dibuat ulang oleh notebook.

## Installation Steps

Kebutuhan: Python 3.10 atau lebih baru. Untuk melatih ulang model disarankan GPU NVIDIA; menjalankan aplikasi web cukup dengan CPU.

Lingkungan yang dipakai untuk hasil di atas: Python 3.10.6, PyTorch 2.11.0 (CUDA 12.8), torchvision 0.26.0, GPU NVIDIA GeForce RTX 4050 Laptop (6,4 GB VRAM).

### 1. Mengunduh proyek

```bash
git clone https://github.com/mukhamadsofyan/Oral-Disease-Classification.git
cd Oral-Disease-Classification
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

### 2. Menjalankan aplikasi web (tanpa melatih ulang)

Repositori sudah menyertakan model hasil training di `oral_output/models/`, sehingga aplikasi dapat langsung dijalankan.

```bash
pip install -r app/requirements.txt
cd app
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Model dicari berurutan di folder yang ditunjuk variabel lingkungan `MODEL_DIR` (bila diatur), `app/models`, lalu `oral_output/models`.

### 3. Melatih ulang model (opsional)

1. Unduh dataset dari [Kaggle](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) dan letakkan folder kelasnya di `data/` (satu folder per kelas). Folder `augment` dan `yolo` dilewati otomatis.
2. Pasang PyTorch **versi CUDA** dari [pytorch.org](https://pytorch.org/get-started/locally/). Di Windows, `pip install torch` biasa sering memasang versi CPU saja. Periksa dengan:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # harus True dan berakhiran +cu...
   pip install pandas scikit-learn scipy matplotlib pillow tqdm jupyterlab ipykernel streamlit
   ```
3. Buka `notebook/Oral_Disease_Classification_PyTorch.ipynb`, pilih kernel dari `.venv`, lalu *Run All*. Notebook mendeteksi `../data` sendiri dan menulis hasil ke `oral_output/`. Pada RTX 4050 (6 GB), seluruh training kedua model selesai dalam sekitar 15 menit. Bila memori GPU tidak cukup, turunkan `BATCH_SIZE` menjadi 16.

## Live Demo

- **Aplikasi web (live demo):** https://gigilens-ai.streamlit.app/
- **Repositori GitHub:** https://github.com/mukhamadsofyan/Oral-Disease-Classification

### Cara mempublikasikan di Streamlit Community Cloud

1. Dorong seluruh proyek ke GitHub. Pastikan `oral_output/models/*.pt` ikut ter-commit (total sekitar 25 MB, di bawah batas 100 MB per berkas GitHub), sedangkan `data/` tidak.
2. Di `app/requirements.txt`, gunakan PyTorch versi CPU agar instalasi ringan:

   ```text
   --extra-index-url https://download.pytorch.org/whl/cpu
   streamlit>=1.40
   torch
   torchvision
   pillow
   numpy
   pandas
   matplotlib
   ```
3. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori dan cabang, isi *Main file path* dengan `app/app.py`, lalu *Deploy*.
4. Salin alamat aplikasi dan tempelkan ke bagian Live Demo di atas.

## Keterbatasan dan Etika

- **Bukan alat diagnosis.** Hasil adalah perkiraan awal untuk edukasi. Diagnosis dan rencana perawatan tetap oleh dokter gigi.
- **Data uji kecil.** Hanya 367 foto uji (24 sampai 121 per kelas). Perbedaan kecil antar-model tidak bermakna secara statistik, dan angka per kelas pada kelas kecil mudah berubah.
- **Jumlah foto unik terbatas.** Setelah pembersihan hanya 2.442 foto unik; 2.562 gambar lain adalah hasil augmentasi. Total 5.004 memenuhi syarat jumlah modul, tetapi variasi klinis sebenarnya lebih kecil daripada angka itu.
- **Data publik, bukan data klinis.** Foto berasal dari dataset Kaggle; kualitas, alat bantu (misalnya retraktor bibir), dan kondisi pencahayaan dapat berbeda dari foto ponsel pengguna sehari-hari. Beberapa foto pada folder "asli" tampak sudah berupa hasil rotasi atau gabungan foto, sehingga mungkin sudah diproses sebelum diunggah.
- **Pelabelan tidak diverifikasi.** Label berasal dari pengunggah dataset dan tidak diaudit oleh dokter gigi dalam proyek ini. Fakta bahwa 1.554 foto muncul pada lebih dari satu kelas menunjukkan label asli tidak selalu konsisten.
- **Kelas terbatas.** Hanya enam kondisi yang dikenali. Foto dengan kondisi lain tetap akan dipaksa ke salah satu kelas, itulah sebabnya ada ambang keyakinan dan peringatan pada aplikasi.
- **Keragaman pasien tidak diketahui.** Dataset tidak menyertakan informasi usia, etnis, atau tipe kulit, sehingga performa pada kelompok tertentu tidak dapat dinilai.
- **Privasi.** Aplikasi tidak menyimpan foto pengguna.

## Pembuat 

**Mukhamad Sofyan**
NIM 202310370311135 · Universitas Muhammadiyah Malang