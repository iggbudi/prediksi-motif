## Hasil Analisis Model Batik Classifier

### Ringkasan Dataset & Mapping Kelas
- Berdasarkan `models/class_mapping.json`, model dikonfigurasi untuk 25 kelas motif batik dengan indeks 0–24. Nama kelas mempertahankan kombinasi spasi dan underscore; penting untuk konsisten bila melakukan prediksi manual.
- `models/model_info.json` menegaskan kembali daftar kelas, bentuk input `[224, 224, 3]`, serta penggunaan `MobileNetV2` sebagai backbone dalam skema transfer learning + fine-tuning.
- File metadata juga mencatat lokasi artefak model (`model_finetuned_final.h5`, `batik_classifier.tflite`, `class_mapping.json`) dan tanggal pelatihan (`2025-10-22T16:36:39.555054`), membantu pelacakan versi model.

### Evaluasi Performa (models/evaluation_results.json)
- Akurasi keseluruhan validasi tercatat **0.833** dengan `weighted_avg_f1` **0.837**. Namun `macro_avg_f1` hanya **0.221**, mengindikasikan ketidakseimbangan kontribusi antar kelas.
- Hanya 9 kelas yang memiliki sampel validasi (`support > 0`), total 72 gambar. Kelas-kelas tersebut:
  - `motif_shibori`: precision 1.000, recall 0.909, f1 0.952 (22 sampel).
  - `motif_batik_lasem`: precision 0.800, recall 0.571, f1 0.667 (14 sampel).
  - `motif_ecoprint`: precision 0.929, recall 1.000, f1 0.963 (13 sampel).
  - `motif_batik_tanjungbumi`: precision 0.750, recall 0.750, f1 0.750 (8 sampel).
  - `motif_batik_semarangan`: precision 0.636, recall 1.000, f1 0.778 (7 sampel).
  - `motif_batik_kontemporer`: precision 0.833, recall 1.000, f1 0.909 (5 sampel).
  - `motif_batik_pekalongan`: precision 1.000, recall 0.333, f1 0.500 (3 sampel).
  - Dua agregat otomatis perilaku `macro avg` dan `weighted avg` masing-masing memiliki support 72.
- Sebanyak **16 kelas** sama sekali tidak muncul di set validasi (`support = 0`), menyebabkan precision/recall/f1 bernilai 0 dan menyumbang rendahnya macro average. Kelas-kelas tersebut: motif_Batik_Tirang Ampar, motif_batik _anggrek_pandanaran, motif_batik _dwipa_karpasa, motif_batik _kembang duren wijah rumaksara, motif_batik _kembang_esuk_sore, motif_batik _klaras_godong_gedang, motif_batik _ngrogosukmo, motif_batik _puspowarno_arum, motif_batik _putri_malu, motif_batik _ringin_cakra_mustika, motif_batik _suket, motif_batik _wahyuning sumulur, motif_batik_asmaradana, motif_batik_fraktal, motif_batik_johar kinasih, motif_batik_monstera, motif_batik_rimpang_asmaranala, motif_batik_sulur_iwak.
- Confusion matrix bertipe 25×25 menunjukkan mayoritas prediksi tepat berada pada diagonal untuk kelas yang memiliki data, tetapi ada indikasi mis-klasifikasi dari `motif_batik_pekalongan` ke kelas lain (recall 0.333).

### Insight & Rekomendasi
- **Validasi kurang merata**: 16 kelas tanpa sampel validasi membuat metrik macro tidak representatif. Pertimbangkan menambah stratifikasi atau menyediakan split validasi terkontrol agar semua kelas terwakili.
- **Hasil kuat pada kelas tertentu**: `motif_ecoprint` dan `motif_shibori` menonjol dengan F1 > 0.95. Dokumentasikan contoh visual untuk memastikan tidak terjadi data leakage.
- **Kelas lemah**: `motif_batik_lasem` dan `motif_batik_pekalongan` memiliki recall < 0.6; evaluasi ulang kualitas data, augmentasi, atau perbanyak sampel.
- **Pelacakan versi terjaga** berkat `model_info.json`. Jika melakukan retraining, perbarui tanggal dan path untuk menjaga audit trail.
- **Langkah lanjut**: susun ulang dataset split, jalankan kembali evaluasi, dan bandingkan `evaluation_results.json` yang baru untuk memvalidasi perbaikan macro_avg_f1 serta memastikan confusion matrix kian diagonal.
