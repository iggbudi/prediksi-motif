# Batik Classifier

## Overview
- Klasifikasi 25 motif batik Indonesia menggunakan transfer learning MobileNetV2 dan fine-tuning bertahap.
- Pipeline end-to-end di `sfinal.py` mencakup analisis dataset, training, evaluasi, konversi TensorFlow Lite (INT8), dan uji inferensi.
- Hasil evaluasi terbaru (validasi 72 sampel): akurasi 0.833, macro F1 0.221, weighted F1 0.837.

## Project Structure
- `sfinal.py` - skrip utama untuk training, evaluasi, konversi TFLite, dan inferensi.
- `panduan-teknis.md` - penjelasan arsitektur, metode, dan alur kerja detail.
- `hasil-analisis.md` - ringkasan metrik evaluasi dan insight per kelas.
- `models/` - direktori artefak (model, laporan evaluasi, grafik).
- `_dataset/` - folder sumber gambar per kelas (dibuat manual).

## Requirements
- Python 3.9 atau lebih baru.
- Paket utama: `tensorflow`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `Pillow`.
- GPU opsional; skrip otomatis mengaktifkan pengaturan memory growth bila GPU tersedia.

## Setup
```bash
git clone <repo-url>
cd batik
python -m venv .venv
.venv\Scripts\activate  # Windows (gunakan source .venv/bin/activate di Linux/Mac)
pip install --upgrade pip
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow
```

## Dataset Preparation
- Struktur wajib: `_dataset/<nama_kelas>/*.jpg|*.jpeg|*.png`.
- Nama folder kelas akan diserialisasi ke `models/class_mapping.json`.
- Generator data membagi train/validasi (80/20) dan menghitung class weight saat dataset tidak seimbang.

## Training and Evaluation
```bash
python sfinal.py
```
Tahapan yang dijalankan otomatis:
1. Analisis distribusi kelas dan validasi integritas file.
2. Pembuatan `ImageDataGenerator` dengan augmentasi (rotasi, shift, shear, zoom, flip).
3. Pembangunan model MobileNetV2 (pretrained ImageNet) dengan head kustom.
4. Training transfer learning dengan base model dibekukan.
5. Fine-tuning blok atas MobileNetV2 dengan learning rate lebih kecil.
6. Visualisasi metrik training/validasi dan penyimpanan grafik.
7. Evaluasi validasi (classification report, confusion matrix) dan ekspor JSON metrik.
8. Konversi model ke TensorFlow Lite INT8 dan uji inferensi contoh.
9. Penyimpanan metadata model untuk keperluan deployment.

## Generated Artifacts
- `models/model_transfer_initial.h5` - checkpoint akhir tahap transfer learning.
- `models/model_finetuned_final.h5` - model Keras final.
- `models/batik_classifier.tflite` - model TFLite quantized.
- `models/class_mapping.json` - mapping kelas ke indeks.
- `models/evaluation_results.json` - metrik evaluasi lengkap.
- `models/training_history.png`, `models/confusion_matrix.png`, `models/dataset_distribution.png`, `models/sample_images.png`.
- `models/training_log.csv` - log epoch, loss, accuracy, dan metrik tambahan.

## Evaluation Snapshot
- Validasi saat ini hanya mencakup 9 kelas (72 sampel); 16 kelas belum memiliki data validasi sehingga macro F1 rendah.
- Performa tertinggi: `motif_ecoprint` (F1 0.963) dan `motif_shibori` (F1 0.952).
- Kelas menantang: `motif_batik_pekalongan` (recall 0.333) dan `motif_batik_lasem` (recall 0.571); pertimbangkan penambahan data atau augmentasi khusus.
- Detail lebih lanjut tersedia di `hasil-analisis.md` dan `models/evaluation_results.json`.

## Documentation
- `panduan-teknis.md` - referensi arsitektur dan strategi training.
- `hasil-analisis.md` - interpretasi hasil evaluasi dan rekomendasi tindak lanjut.

## Troubleshooting Tips
- **Kelas tidak muncul di validasi**: atur ulang split atau tambahkan sampel agar setiap kelas memiliki dukungan.
- **Out of memory GPU**: turunkan `BATCH_SIZE` atau jalankan di CPU.
- **Evaluasi menghasilkan nol**: pastikan gambar valid (format didukung, ukuran > 1 KB) di `_dataset/`.

## Next Steps
- Lengkapi dataset supaya semua kelas tampil di validasi.
- Kembangkan utilitas inferensi batch atau API untuk integrasi sistem.
- Uji deployment menggunakan `predict_with_tflite` pada perangkat target (mobile atau edge).
