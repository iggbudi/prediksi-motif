## Panduan Teknis Batik Classifier (sfinal.py)

### Gambaran Umum
- Proyek ini membangun model klasifikasi motif batik menggunakan transfer learning MobileNetV2 dengan dua tahap pelatihan: **transfer learning** (head baru) dan **fine-tuning** (unfreeze sebagian layer dasar).
- Pipeline menangani analisis dataset, generator data dengan augmentasi, pelatihan bertahap, evaluasi, konversi ke TensorFlow Lite (TFLite), serta inferensi uji.
- Skrip utama `sfinal.py` mengorkestrasi seluruh alur melalui kelas `BatikClassifier`.

### Struktur & Arsitektur
- **Konfigurasi awal**: Parameter global (`IMG_SIZE`, `BATCH_SIZE`, lr, jumlah epoch) dan path model (`models/`, `_dataset/`). Reproducibility dijaga dengan seed NumPy & TensorFlow.
- **Kelas `BatikClassifier`**:
  - *Atribut* menyimpan metadata dataset (nama kelas, mapping indeks), objek model, riwayat pelatihan, class weight, generator, dan info GPU.
  - *Metode inti* mencakup:
    - `setup_gpu` untuk mengaktifkan memory growth GPU.
    - `analyze_dataset` + `validate_dataset_integrity` guna menghitung distribusi kelas, class weight, dan mengecek file rusak.
    - `create_data_generators` membangun `ImageDataGenerator` dengan `mobilenet_v2.preprocess_input` (output range [-1,1]) serta split 80/20.
    - `create_base_model` menyusun arsitektur: MobileNetV2 (tanpa top) + pooling global + dense capas dengan dropout & batch normalization, output softmax `num_classes`.
    - `train_model` (transfer learning) melatih head baru (base model beku).
    - `fine_tune_model` membuka blok MobileNetV2 terakhir, kompilasi ulang dengan LR lebih kecil (`FINE_TUNE_LR`) untuk menyesuaikan fitur tinggi.
    - `plot_training_history` memvisualkan metrik (loss, accuracy, top-3 accuracy, lr).
    - `evaluate_model` menghitung prediksi validasi, menampilkan classification report dan confusion matrix (dengan `labels` eksplisit).
    - `convert_to_tflite` membuat model TFLite terkuantisasi INT8 menggunakan `representative_dataset`.
    - `test_tflite_inference` dan `predict_*` menguji inferensi pada file tunggal via Keras dan TFLite.
    - `save_model_info` menulis metadata hasil pelatihan ke JSON.
- **Fungsi `main()`** menjalankan metode secara berurutan: analisis dataset → generator → visualisasi sampel → konstruksi model → training → fine-tuning → plotting → evaluasi → konversi TFLite → tes inferensi → simpan info.

### Metodologi Pelatihan
- **Persiapan Data**:
  - Dataset harus berada di `_dataset/` dengan struktur folder per kelas.
  - Data dibagi otomatis oleh `flow_from_directory` (`validation_split=0.2`).
  - Augmentasi dasar: rotasi ±30°, translasi 20%, shear/zoom 20%, horizontal flip.
  - Class weight dihitung otomatis (`compute_class_weight`) bila distribusi tidak seimbang.
- **Transfer Learning**:
  - MobileNetV2 pre-trained ImageNet, layer dasar dibekukan; hanya head kustom dilatih dengan `learning_rate=1e-3`.
  - Callback: `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, `CSVLogger` memastikan training stabil dan terdokumentasi.
- **Fine-Tuning**:
  - Layer awal MobileNetV2 tetap beku; blok atas (mulai prediksi ke-100) dibuka untuk belajar ulang.
  - Model dikompilasi ulang dengan LR kecil (`1e-5`), optimizer Adam; epoch maksimum `FINE_TUNE_EPOCHS`.
- **Evaluasi**:
  - `evaluate_model` menghitung classification report & confusion matrix dengan label yang disejajarkan.
  - Metrik utama: akurasi keseluruhan, F1 macro, F1 weighted; hasil disimpan sebagai JSON.
- **Konversi & Deployment**:
  - Konversi ke TFLite dengan optimisasi default (INT8) memanfaatkan data representatif (hingga 200 sampel) dari generator validasi.
  - Hasil TFLite diuji dengan pemrosesan input menyesuaikan tipe (uint8/float), termasuk dekuantisasi output.
  - Info model (nama file, kelas, preprocessing) tersedia di `models/model_info.json`.

### Alur Kerja Operasional
1. **Persiapkan dataset** dalam `_dataset/kelas_x/...`.
2. **Jalankan skrip**: `python sfinal.py`.
3. Skrip melakukan:
   - Analisis & validasi dataset, menyimpan grafik distribusi ke `models/dataset_distribution.png`.
   - Membuat generator dan visualisasi sampel ke `models/sample_images.png`.
   - Training + fine-tuning dengan penyimpanan model (`model_transfer_initial.h5`, `model_finetuned_final.h5`) dan log CSV.
   - Plot riwayat pelatihan (`models/training_history.png`).
   - Evaluasi (laporan klasifikasi, confusion matrix `models/confusion_matrix.png`, `evaluation_results.json`).
   - Konversi TFLite (`models/batik_classifier.tflite`) dan uji inferensi cepat.
   - Simpan metadata (`models/model_info.json`).

### Ketergantungan & Lingkungan
- Python 3.9+ dengan paket utama: `tensorflow`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `Pillow`.
- GPU opsional; `setup_gpu` otomatis mengaktifkan memory growth bila tersedia.
- Pastikan folder `models/` dapat ditulis; skrip membuatnya bila belum ada.

### Best Practice & Tips
- **Konsistensi data**: gunakan format gambar `.jpg/.jpeg/.png`. Hindari file <1KB; validasi otomatis akan menandai.
- **Augmentasi**: sesuaikan parameter augmentasi bila dataset sangat kecil atau noise tinggi.
- **Monitoring**: periksa log CSV (`models/training_log.csv`) untuk audit training; gunakan EarlyStopping hasil untuk memilih checkpoint.
- **Fine-tuning**: bila overfitting muncul, kurangi jumlah layer yang dibuka atau tambahkan dropout.
- **Deployment**: gunakan fungsi `predict_with_tflite` untuk integrasi embedded/mobile; fungsi sudah menangani normalisasi input.
- **Reproducibility**: seed global sudah di-set; hindari perubahan acak lain (misal `shuffle=True` di inferensi) agar hasil evaluasi konsisten.

### Ekstensi yang Disarankan
- Tambahkan split dataset eksplisit (train/val/test) bila ingin evaluasi terpisah.
- Implementasikan data augmentation spesifik motif (mis. random brightness/contrast).
- Siapkan skrip CLI terpisah untuk inferensi batch menggunakan model TFLite.
- Integrasikan pemantauan metrik ke MLflow atau TensorBoard untuk tracking jangka panjang.
