## Dataset

* Sumber: Oral Diseases, Kaggle (`salmansajid05/oral-diseases`), https://www.kaggle.com/datasets/salmansajid05/oral-diseases
* Kelas (6): calculus, caries, gingivitis, hypodontia, mouth_ulcer, tooth_discoloration
* Gambar asli sebelum pembersihan: 5,563; sesudah pembersihan (gambar rusak dan duplikat dibuang): 2,442
* Augmentasi: 2,562 gambar, hanya pada data latih. Rasio asli:augmentasi = 1:1.05 (maksimum modul 1:4)
* Total dataset akhir: 5,004 gambar. Split asli 70/15/15 stratified: train 1,709, val 366, test 367

## Perbandingan model (data uji)

| model | accuracy | balanced_accuracy | precision_macro | recall_macro | f1_macro | f1_weighted | roc_auc_ovr_macro | kappa | mcc | log_loss |
|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 0.9292 | 0.8661 | 0.9078 | 0.8661 | 0.8828 | 0.9266 | 0.9792 | 0.9053 | 0.9060 | 0.3428 |
| EfficientNetB0 | 0.9319 | 0.8831 | 0.9087 | 0.8831 | 0.8943 | 0.9298 | 0.9925 | 0.9092 | 0.9096 | 0.2945 |
| Ensemble | 0.9455 | 0.8943 | 0.9202 | 0.8943 | 0.9057 | 0.9434 | 0.9911 | 0.9274 | 0.9278 | 0.3028 |

## Efisiensi

| model | parameter_total | ukuran_file_MB | latensi_ms_per_gambar | waktu_training_menit |
|---|---|---|---|---|
| MobileNetV2 | 2231558.00 | 9.17 | 651.56 | 4.64 |
| EfficientNetB0 | 4015234.00 | 16.36 | 762.19 | 10.51 |

## Uji signifikansi

* McNemar MobileNetV2 vs EfficientNetB0: chi2 = 0.000, p = 1.0000