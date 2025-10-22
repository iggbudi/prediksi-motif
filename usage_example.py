"""
Contoh penggunaan Batik Classifier
Demonstrasi cara menggunakan sistem klasifikasi batik
"""

import os
from pathlib import Path

def example_training():
    """Contoh menjalankan training"""
    print("=== CONTOH TRAINING MODEL ===")
    print("Untuk menjalankan training:")
    print("python batik_classifier_transfer_learning.py")
    print()
    print("Script akan:")
    print("1. Menganalisis dataset di folder 'dataset/'")
    print("2. Membuat data generators dengan augmentasi")
    print("3. Training dengan transfer learning (MobileNetV2)")
    print("4. Fine-tuning untuk akurasi optimal")
    print("5. Evaluasi model")
    print("6. Konversi ke TensorFlow Lite")
    print("7. Menyimpan semua hasil di folder 'models/'")
    print()

def example_single_inference():
    """Contoh prediksi gambar tunggal"""
    print("=== CONTOH PREDIKSI GAMBAR TUNGGAL ===")
    print()
    
    # Cari gambar sample dari dataset
    dataset_path = Path("dataset")
    if dataset_path.exists():
        # Ambil gambar pertama dari kelas pertama
        classes = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
        if classes:
            first_class = classes[0]
            images = list(first_class.glob("*.jpg"))
            if images:
                sample_image = images[0]
                print(f"Contoh dengan gambar: {sample_image}")
                print()
                print("Command untuk prediksi:")
                print(f"python inference_single.py --image {sample_image}")
                print()
                print("Options lainnya:")
                print(f"python inference_single.py --image {sample_image} --use_keras")
                print(f"python inference_single.py --image {sample_image} --save_viz hasil.png")
                print(f"python inference_single.py --image {sample_image} --no_viz")
                return
    
    print("Contoh command:")
    print("python inference_single.py --image path/to/batik_image.jpg")
    print("python inference_single.py --image path/to/batik_image.jpg --use_keras")
    print("python inference_single.py --image path/to/batik_image.jpg --save_viz hasil.png")
    print()

def example_batch_inference():
    """Contoh batch inference"""
    print("=== CONTOH BATCH INFERENCE ===")
    print()
    
    dataset_path = Path("dataset")
    if dataset_path.exists():
        classes = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
        if classes:
            sample_class = classes[0]
            print(f"Contoh dengan folder: {sample_class}")
            print()
            print("Command untuk batch inference:")
            print(f"python inference_batch.py --input_dir {sample_class}")
            print()
            print("Options lainnya:")
            print(f"python inference_batch.py --input_dir {sample_class} --output_csv hasil_batch.csv")
            print(f"python inference_batch.py --input_dir {sample_class} --analysis_dir analisis/")
            print(f"python inference_batch.py --input_dir dataset/ --output_csv all_results.csv")
            return
    
    print("Contoh command:")
    print("python inference_batch.py --input_dir test_images/")
    print("python inference_batch.py --input_dir dataset/batik-parang/ --output_csv hasil.csv")
    print("python inference_batch.py --input_dir dataset/ --analysis_dir analisis/")
    print()

def example_model_files():
    """Contoh struktur file model"""
    print("=== STRUKTUR FILE MODEL ===")
    print()
    print("Setelah training selesai, folder 'models/' akan berisi:")
    print("├── model_finetuned_final.h5      # Model Keras lengkap")
    print("├── batik_classifier.tflite       # Model TensorFlow Lite (optimized)")
    print("├── class_mapping.json            # Mapping nama kelas")
    print("├── model_info.json               # Informasi model")
    print("├── evaluation_results.json       # Hasil evaluasi")
    print("├── training_history.png          # Plot training progress")
    print("├── confusion_matrix.png          # Confusion matrix")
    print("├── dataset_distribution.png      # Distribusi dataset")
    print("└── sample_images.png             # Sample gambar per kelas")
    print()

def example_performance():
    """Contoh performa yang diharapkan"""
    print("=== PERFORMA YANG DIHARAPKAN ===")
    print()
    print("Training Performance:")
    print("- Training Accuracy: ~95-98%")
    print("- Validation Accuracy: ~85-92%")
    print("- Training Time: 30-45 menit (GPU), 2-3 jam (CPU)")
    print()
    print("Inference Performance:")
    print("- Keras Model: ~25ms per gambar")
    print("- TFLite Model: ~15ms per gambar")
    print("- Model Size: 88MB → 22MB (dengan quantization)")
    print()
    print("Dataset:")
    print("- 20 kelas batik daerah")
    print("- ~50 gambar per kelas")
    print("- Total ~1000 gambar")
    print()

def example_troubleshooting():
    """Contoh troubleshooting"""
    print("=== TROUBLESHOOTING ===")
    print()
    print("1. Test environment setup:")
    print("   python test_setup.py")
    print()
    print("2. Jika error GPU memory:")
    print("   - Kurangi BATCH_SIZE dari 32 ke 16 atau 8")
    print("   - Restart Python session")
    print()
    print("3. Jika error dataset loading:")
    print("   - Pastikan struktur folder: dataset/kelas_batik/gambar.jpg")
    print("   - Pastikan gambar format .jpg/.png")
    print()
    print("4. Jika model tidak ada:")
    print("   - Jalankan training terlebih dahulu")
    print("   - Pastikan folder 'models/' ada dan berisi file model")
    print()

def show_dataset_structure():
    """Tampilkan struktur dataset yang benar"""
    print("=== STRUKTUR DATASET YANG BENAR ===")
    print()
    print("dataset/")
    print("├── batik-bali/")
    print("│   ├── 1.jpg")
    print("│   ├── 2.jpg")
    print("│   └── ...")
    print("├── batik-betawi/")
    print("│   ├── 1.jpg")
    print("│   ├── 2.jpg")
    print("│   └── ...")
    print("├── batik-parang/")
    print("│   ├── 1.jpg")
    print("│   ├── 2.jpg")
    print("│   └── ...")
    print("└── ...")
    print()
    print("Requirements:")
    print("- Setiap folder = 1 kelas batik")
    print("- Nama folder = nama kelas")
    print("- File gambar format: .jpg, .jpeg, .png")
    print("- Minimal 10-20 gambar per kelas")
    print("- Ukuran gambar bebas (akan di-resize otomatis)")
    print()

def main():
    """Tampilkan semua contoh penggunaan"""
    print("🎨 BATIK CLASSIFIER - PANDUAN PENGGUNAAN 🎨")
    print("=" * 60)
    print()
    
    show_dataset_structure()
    example_training()
    example_single_inference()
    example_batch_inference()
    example_model_files()
    example_performance()
    example_troubleshooting()
    
    print("=" * 60)
    print("📚 Untuk dokumentasi lengkap, baca README.md")
    print("🐛 Jika ada masalah, jalankan: python test_setup.py")
    print("💡 Mulai dengan: python batik_classifier_transfer_learning.py")
    print("=" * 60)

if __name__ == "__main__":
    main()

