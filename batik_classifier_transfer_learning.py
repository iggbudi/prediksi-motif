"""
Script untuk Transfer Learning dan Fine-Tuning Model CNN 
untuk Klasifikasi Motif Batik Daerah dengan Optimasi TensorFlow Lite

Author: AI Assistant
Dataset: 20 kelas motif batik daerah Indonesia
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi global
DATASET_PATH = "_dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
FINE_TUNE_EPOCHS = 30
FINE_TUNE_LR = 0.0001
MODEL_SAVE_PATH = "models"
TFLITE_MODEL_PATH = "models/batik_classifier.tflite"

# Membuat direktori untuk menyimpan model
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

class BatikClassifier:
    def __init__(self, dataset_path=DATASET_PATH, img_size=IMG_SIZE):
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.class_names = None
        self.num_classes = None
        self.model = None
        self.history = None
        self.fine_tune_history = None
        
        # Setup GPU jika tersedia
        self.setup_gpu()
        
    def setup_gpu(self):
        """Konfigurasi GPU untuk training yang optimal"""
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                # Mengaktifkan memory growth untuk menghindari alokasi semua GPU memory
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"GPU tersedia: {len(gpus)} device(s)")
            except RuntimeError as e:
                print(f"Error konfigurasi GPU: {e}")
        else:
            print("GPU tidak tersedia, menggunakan CPU")
    
    def validate_dataset_integrity(self):
        """Validate dataset integrity and check for corrupted files"""
        print("\n=== VALIDASI INTEGRITAS DATASET ===")
        
        corrupted_files = []
        
        for class_name in self.class_names:
            class_path = os.path.join(self.dataset_path, class_name)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            for filename in image_files:
                file_path = os.path.join(class_path, filename)
                
                # Check file size
                if os.path.getsize(file_path) < 1024:  # Less than 1KB
                    corrupted_files.append(f"{class_name}/{filename} (too small)")
                    continue
                
                # Quick PIL validation
                try:
                    from PIL import Image
                    with Image.open(file_path) as img:
                        img.verify()
                    # Try to load again
                    with Image.open(file_path) as img:
                        img.load()
                except Exception as e:
                    corrupted_files.append(f"{class_name}/{filename} (PIL error: {str(e)[:50]})")
        
        if corrupted_files:
            print(f"⚠️  Found {len(corrupted_files)} potentially corrupted files:")
            for file in corrupted_files[:10]:  # Show first 10
                print(f"  - {file}")
            if len(corrupted_files) > 10:
                print(f"  ... and {len(corrupted_files) - 10} more")
            
            print(f"\n🔧 RECOMMENDATION:")
            print(f"Run this command to fix corrupted files:")
            print(f"python check_dataset_integrity.py")
            print(f"Choose 'quick' option to automatically backup corrupted files.")
            
            # Ask user if they want to continue
            response = input("\nContinue training anyway? (y/n): ").lower().strip()
            if response != 'y':
                print("Training stopped. Please fix dataset first.")
                exit(1)
            else:
                print("⚠️  Continuing with potentially corrupted files...")
        else:
            print("✅ All files passed basic validation")
        
        return corrupted_files
    
    def analyze_dataset(self):
        """Analisis struktur dataset dan distribusi kelas"""
        print("=== ANALISIS DATASET ===")
        
        # Mendapatkan daftar kelas dari nama folder
        self.class_names = sorted([d for d in os.listdir(self.dataset_path) 
                                  if os.path.isdir(os.path.join(self.dataset_path, d))])
        self.num_classes = len(self.class_names)
        
        print(f"Jumlah kelas: {self.num_classes}")
        print(f"Kelas batik: {self.class_names}")
        
        # Hitung jumlah gambar per kelas
        class_counts = {}
        total_images = 0
        
        for class_name in self.class_names:
            class_path = os.path.join(self.dataset_path, class_name)
            image_count = len([f for f in os.listdir(class_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[class_name] = image_count
            total_images += image_count
        
        print(f"\nTotal gambar: {total_images}")
        print("\nDistribusi per kelas:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count} gambar")
        
        # Validate dataset integrity
        self.validate_dataset_integrity()
        
        # Visualisasi distribusi kelas
        plt.figure(figsize=(15, 8))
        plt.bar(range(len(class_counts)), list(class_counts.values()))
        plt.title('Distribusi Jumlah Gambar per Kelas Batik')
        plt.xlabel('Kelas Batik')
        plt.ylabel('Jumlah Gambar')
        plt.xticks(range(len(class_counts)), self.class_names, rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{MODEL_SAVE_PATH}/dataset_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return class_counts
    
    def create_data_generators(self):
        """Membuat data generator dengan augmentasi untuk training dan validation"""
        print("\n=== MEMBUAT DATA GENERATORS ===")
        
        # Data augmentation untuk training - lebih agresif untuk dataset kecil
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,
            fill_mode='nearest',
            validation_split=0.2  # 80% untuk training, 20% untuk validation
        )
        
        # Hanya rescaling untuk validation
        validation_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Training generator
        self.train_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            seed=42
        )
        
        # Validation generator
        self.validation_generator = validation_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )
        
        print(f"Training samples: {self.train_generator.samples}")
        print(f"Validation samples: {self.validation_generator.samples}")
        print(f"Classes: {list(self.train_generator.class_indices.keys())}")
        
        # Simpan mapping kelas untuk inference nanti
        self.class_indices = self.train_generator.class_indices
        self.index_to_class = {v: k for k, v in self.class_indices.items()}
        
        with open(f'{MODEL_SAVE_PATH}/class_mapping.json', 'w') as f:
            json.dump(self.class_indices, f, indent=2)
    
    def visualize_sample_images(self):
        """Visualisasi sample gambar dari setiap kelas"""
        print("\n=== VISUALISASI SAMPLE GAMBAR ===")
        if not self.class_names:
            print("Nama kelas belum diinisialisasi. Jalankan persiapan data terlebih dahulu.")
            return
        
        num_classes = len(self.class_names)
        cols = 5
        rows = math.ceil(num_classes / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
        axes = np.atleast_1d(axes).ravel()
        
        for i, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.dataset_path, class_name)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if image_files:
                # Ambil gambar pertama sebagai sample
                sample_image_path = os.path.join(class_path, image_files[0])
                img = keras.preprocessing.image.load_img(sample_image_path, target_size=self.img_size)
                
                axes[i].imshow(img)
                axes[i].set_title(f'{class_name}', fontsize=10)
                axes[i].axis('off')
        
        # Sembunyikan axes yang tidak terpakai
        for ax in axes[num_classes:]:
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{MODEL_SAVE_PATH}/sample_images.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_base_model(self):
        """Membuat model base menggunakan MobileNetV2 pre-trained"""
        print("\n=== MEMBUAT BASE MODEL ===")
        
        # Load MobileNetV2 pre-trained pada ImageNet
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model untuk transfer learning
        base_model.trainable = False
        
        # Bangun model lengkap
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax', name='predictions')
        ])
        
        # Compile model - dengan fallback untuk compatibility
        try:
            # Try modern syntax first
            metrics = ['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
            print("Using TopKCategoricalAccuracy metric")
        except:
            # Fallback untuk TensorFlow versi lama
            try:
                metrics = ['accuracy', 'top_k_categorical_accuracy']
                print("Using legacy top_k_categorical_accuracy metric")
            except:
                # Minimal fallback
                metrics = ['accuracy']
                print("Using basic accuracy metric only")
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=metrics
        )
        
        self.model = model
        
        print(f"Base model: {base_model.name}")
        print(f"Total parameters: {model.count_params():,}")
        print(f"Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
        
        return model
    
    def train_model(self):
        """Training model dengan transfer learning"""
        print("\n=== TRAINING MODEL (TRANSFER LEARNING) ===")
        
        # Callbacks untuk training
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                f'{MODEL_SAVE_PATH}/best_model_transfer.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Training
        self.history = self.model.fit(
            self.train_generator,
            epochs=EPOCHS,
            validation_data=self.validation_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # Simpan model akhir
        self.model.save(f'{MODEL_SAVE_PATH}/model_transfer_final.h5')
        
        print("Transfer learning selesai!")
    
    def fine_tune_model(self):
        """Fine-tuning model dengan unfreeze beberapa layer terakhir"""
        print("\n=== FINE-TUNING MODEL ===")
        
        # Unfreeze top layers dari base model
        base_model = self.model.layers[0]
        base_model.trainable = True
        
        # Freeze layer awal, hanya fine-tune layer terakhir
        fine_tune_at = len(base_model.layers) - 30  # Unfreeze 30 layer terakhir
        
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Recompile dengan learning rate yang lebih kecil - dengan fallback untuk compatibility
        try:
            # Try modern syntax first
            metrics = ['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        except:
            # Fallback untuk TensorFlow versi lama
            try:
                metrics = ['accuracy', 'top_k_categorical_accuracy']
            except:
                # Minimal fallback
                metrics = ['accuracy']
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
            loss='categorical_crossentropy',
            metrics=metrics
        )
        
        print(f"Fine-tuning {len(base_model.layers) - fine_tune_at} layer terakhir")
        print(f"Total trainable parameters: {sum([tf.size(w).numpy() for w in self.model.trainable_weights]):,}")
        
        # Callbacks untuk fine-tuning
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                f'{MODEL_SAVE_PATH}/best_model_finetuned.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.3,
                patience=3,
                min_lr=1e-8,
                verbose=1
            )
        ]
        
        # Fine-tuning
        self.fine_tune_history = self.model.fit(
            self.train_generator,
            epochs=FINE_TUNE_EPOCHS,
            validation_data=self.validation_generator,
            callbacks=callbacks,
            verbose=1,
            initial_epoch=len(self.history.history['loss'])
        )
        
        # Simpan model final setelah fine-tuning
        self.model.save(f'{MODEL_SAVE_PATH}/model_finetuned_final.h5')
        
        print("Fine-tuning selesai!")
    
    def plot_training_history(self):
        """Plot history training dan fine-tuning"""
        print("\n=== PLOTTING TRAINING HISTORY ===")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Gabungkan history jika ada fine-tuning
        if self.fine_tune_history:
            # Transfer learning history
            transfer_epochs = len(self.history.history['loss'])
            
            # Fine-tuning history
            fine_tune_epochs = len(self.fine_tune_history.history['loss'])
            
            # Gabungkan
            combined_history = {}
            for key in self.history.history.keys():
                combined_history[key] = (self.history.history[key] + 
                                       self.fine_tune_history.history[key])
            
            epochs_range = range(transfer_epochs + fine_tune_epochs)
            transfer_end = transfer_epochs
        else:
            combined_history = self.history.history
            epochs_range = range(len(combined_history['loss']))
            transfer_end = None
        
        # Plot Loss
        axes[0, 0].plot(epochs_range, combined_history['loss'], label='Training Loss')
        axes[0, 0].plot(epochs_range, combined_history['val_loss'], label='Validation Loss')
        if transfer_end:
            axes[0, 0].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        # Plot Accuracy
        axes[0, 1].plot(epochs_range, combined_history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(epochs_range, combined_history['val_accuracy'], label='Validation Accuracy')
        if transfer_end:
            axes[0, 1].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        
        # Plot Top-3 Accuracy (jika tersedia)
        if 'top_3_accuracy' in combined_history:
            axes[1, 0].plot(epochs_range, combined_history['top_3_accuracy'], label='Training Top-3 Acc')
            axes[1, 0].plot(epochs_range, combined_history['val_top_3_accuracy'], label='Validation Top-3 Acc')
            if transfer_end:
                axes[1, 0].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
            axes[1, 0].set_title('Model Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
        elif 'top_k_categorical_accuracy' in combined_history:
            axes[1, 0].plot(epochs_range, combined_history['top_k_categorical_accuracy'], label='Training Top-K Acc')
            axes[1, 0].plot(epochs_range, combined_history['val_top_k_categorical_accuracy'], label='Validation Top-K Acc')
            if transfer_end:
                axes[1, 0].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
            axes[1, 0].set_title('Model Top-K Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-K Accuracy')
            axes[1, 0].legend()
        else:
            axes[1, 0].text(0.5, 0.5, 'Top-K Accuracy\nData Not Available', 
                          ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Top-K Accuracy')
        
        # Plot Learning Rate (jika tersedia)
        if 'lr' in combined_history:
            axes[1, 1].plot(epochs_range, combined_history['lr'], label='Learning Rate')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning Rate\nData Not Available', 
                          ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Learning Rate')
        
        plt.tight_layout()
        plt.savefig(f'{MODEL_SAVE_PATH}/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_model(self):
        """Evaluasi model pada validation set"""
        print("\n=== EVALUASI MODEL ===")
        
        # Prediksi pada validation set
        predictions = self.model.predict(self.validation_generator, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # True labels
        true_classes = self.validation_generator.classes
        
        # Classification report
        class_names = list(self.validation_generator.class_indices.keys())
        report = classification_report(true_classes, predicted_classes, 
                                     target_names=class_names, 
                                     output_dict=True)
        
        print("\nClassification Report:")
        print(classification_report(true_classes, predicted_classes, 
                                  target_names=class_names))
        
        # Confusion Matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        plt.figure(figsize=(16, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix - Klasifikasi Batik')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{MODEL_SAVE_PATH}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Simpan evaluation results
        eval_results = {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'overall_accuracy': report['accuracy'],
            'macro_avg_f1': report['macro avg']['f1-score'],
            'weighted_avg_f1': report['weighted avg']['f1-score']
        }
        
        with open(f'{MODEL_SAVE_PATH}/evaluation_results.json', 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        return eval_results
    
    def convert_to_tflite(self, optimize=True):
        """Konversi model ke TensorFlow Lite dengan optimasi"""
        print("\n=== KONVERSI KE TENSORFLOW LITE ===")
        
        # Converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        if optimize:
            # Optimasi untuk ukuran dan kecepatan
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Representative dataset untuk quantization
            def representative_dataset():
                for _ in range(100):
                    # Ambil batch dari validation generator
                    batch = next(iter(self.validation_generator))
                    yield [batch[0].astype(np.float32)]
            
            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
            
            print("Menggunakan INT8 quantization untuk optimasi...")
        
        # Konversi
        try:
            tflite_model = converter.convert()
            
            # Simpan model
            with open(TFLITE_MODEL_PATH, 'wb') as f:
                f.write(tflite_model)
            
            # Info ukuran file
            original_size = os.path.getsize(f'{MODEL_SAVE_PATH}/model_finetuned_final.h5')
            tflite_size = os.path.getsize(TFLITE_MODEL_PATH)
            
            print(f"Model asli (.h5): {original_size / (1024*1024):.2f} MB")
            print(f"Model TFLite: {tflite_size / (1024*1024):.2f} MB")
            print(f"Pengurangan ukuran: {((original_size - tflite_size) / original_size * 100):.1f}%")
            
            return tflite_model
            
        except Exception as e:
            print(f"Error dalam konversi TFLite: {e}")
            print("Mencoba konversi tanpa quantization...")
            
            # Fallback tanpa quantization
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_model = converter.convert()
            
            with open(TFLITE_MODEL_PATH, 'wb') as f:
                f.write(tflite_model)
            
            return tflite_model
    
    def test_tflite_inference(self, test_image_path=None):
        """Test inference menggunakan TFLite model"""
        print("\n=== TEST TFLITE INFERENCE ===")
        
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"Input shape: {input_details[0]['shape']}")
        print(f"Output shape: {output_details[0]['shape']}")
        
        # Jika tidak ada test image, ambil dari validation generator
        if test_image_path is None:
            # Ambil satu batch dari validation generator
            batch = next(iter(self.validation_generator))
            test_image = batch[0][0]  # Ambil gambar pertama
            true_label = np.argmax(batch[1][0])  # True label
        else:
            # Load image dari path
            test_image = keras.preprocessing.image.load_img(test_image_path, target_size=self.img_size)
            test_image = keras.preprocessing.image.img_to_array(test_image) / 255.0
            true_label = None
        
        # Preprocess untuk TFLite
        if input_details[0]['dtype'] == np.uint8:
            # INT8 quantized model
            input_data = (test_image * 255).astype(np.uint8)
        else:
            # Float32 model
            input_data = test_image.astype(np.float32)
        
        input_data = np.expand_dims(input_data, axis=0)
        
        # Inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        import time
        start_time = time.time()
        interpreter.invoke()
        inference_time = time.time() - start_time
        
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        # Denormalize jika quantized
        if output_details[0]['dtype'] == np.uint8:
            scale, zero_point = output_details[0]['quantization']
            output_data = scale * (output_data - zero_point)
        
        # Get predictions
        predictions = tf.nn.softmax(output_data[0]).numpy()
        predicted_class_idx = np.argmax(predictions)
        confidence = predictions[predicted_class_idx]
        
        predicted_class = self.index_to_class[predicted_class_idx]
        
        print(f"Waktu inference: {inference_time*1000:.2f} ms")
        print(f"Prediksi: {predicted_class} (confidence: {confidence:.3f})")
        
        if true_label is not None:
            true_class = self.index_to_class[true_label]
            print(f"Label sebenarnya: {true_class}")
            print(f"Prediksi {'BENAR' if predicted_class_idx == true_label else 'SALAH'}")
        
        # Top-3 predictions
        top_3_idx = np.argsort(predictions)[-3:][::-1]
        print("\nTop-3 Predictions:")
        for i, idx in enumerate(top_3_idx):
            class_name = self.index_to_class[idx]
            confidence = predictions[idx]
            print(f"  {i+1}. {class_name}: {confidence:.3f}")
        
        return predicted_class, confidence, inference_time
    
    def predict_image(self, image_path, use_tflite=True):
        """Prediksi kelas untuk gambar tunggal"""
        if use_tflite and os.path.exists(TFLITE_MODEL_PATH):
            return self.predict_with_tflite(image_path)
        else:
            return self.predict_with_keras(image_path)
    
    def predict_with_keras(self, image_path):
        """Prediksi menggunakan model Keras"""
        # Load dan preprocess image
        img = keras.preprocessing.image.load_img(image_path, target_size=self.img_size)
        img_array = keras.preprocessing.image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Prediksi
        predictions = self.model.predict(img_array, verbose=0)[0]
        predicted_class_idx = np.argmax(predictions)
        confidence = predictions[predicted_class_idx]
        predicted_class = self.index_to_class[predicted_class_idx]
        
        return predicted_class, confidence, predictions
    
    def predict_with_tflite(self, image_path):
        """Prediksi menggunakan TFLite model"""
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Load dan preprocess image
        img = keras.preprocessing.image.load_img(image_path, target_size=self.img_size)
        img_array = keras.preprocessing.image.img_to_array(img) / 255.0
        
        # Preprocess untuk TFLite
        if input_details[0]['dtype'] == np.uint8:
            input_data = (img_array * 255).astype(np.uint8)
        else:
            input_data = img_array.astype(np.float32)
        
        input_data = np.expand_dims(input_data, axis=0)
        
        # Inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        # Denormalize jika quantized
        if output_details[0]['dtype'] == np.uint8:
            scale, zero_point = output_details[0]['quantization']
            output_data = scale * (output_data - zero_point)
        
        predictions = tf.nn.softmax(output_data[0]).numpy()
        predicted_class_idx = np.argmax(predictions)
        confidence = predictions[predicted_class_idx]
        predicted_class = self.index_to_class[predicted_class_idx]
        
        return predicted_class, confidence, predictions
    
    def save_model_info(self):
        """Simpan informasi model untuk deployment"""
        model_info = {
            'model_name': 'Batik Classifier CNN',
            'model_type': 'Transfer Learning + Fine-tuning',
            'base_model': 'MobileNetV2',
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'input_shape': [*self.img_size, 3],
            'training_date': datetime.now().isoformat(),
            'model_files': {
                'keras_model': f'{MODEL_SAVE_PATH}/model_finetuned_final.h5',
                'tflite_model': TFLITE_MODEL_PATH,
                'class_mapping': f'{MODEL_SAVE_PATH}/class_mapping.json'
            },
            'preprocessing': {
                'rescale': '1./255',
                'target_size': self.img_size
            }
        }
        
        with open(f'{MODEL_SAVE_PATH}/model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"Informasi model disimpan di: {MODEL_SAVE_PATH}/model_info.json")


def main():
    """Fungsi utama untuk menjalankan pipeline training"""
    print("=== BATIK CLASSIFIER - TRANSFER LEARNING & FINE-TUNING ===")
    print("Dataset: 20 Kelas Motif Batik Daerah Indonesia")
    print("Model: MobileNetV2 + Transfer Learning + Fine-tuning")
    print("Output: TensorFlow Lite Model untuk Deployment Mobile")
    print("=" * 60)
    
    # Inisialisasi classifier
    classifier = BatikClassifier()
    
    # 1. Analisis dataset
    classifier.analyze_dataset()
    
    # 2. Buat data generators
    classifier.create_data_generators()
    
    # 3. Visualisasi sample images
    classifier.visualize_sample_images()
    
    # 4. Buat model
    classifier.create_base_model()
    
    # 5. Training dengan transfer learning
    classifier.train_model()
    
    # 6. Fine-tuning
    classifier.fine_tune_model()
    
    # 7. Plot training history
    classifier.plot_training_history()
    
    # 8. Evaluasi model
    eval_results = classifier.evaluate_model()
    
    # 9. Konversi ke TensorFlow Lite
    classifier.convert_to_tflite(optimize=True)
    
    # 10. Test TFLite inference
    classifier.test_tflite_inference()
    
    # 11. Simpan informasi model
    classifier.save_model_info()
    
    print("\n=== TRAINING SELESAI ===")
    print(f"Akurasi Final: {eval_results['overall_accuracy']:.3f}")
    print(f"Model Keras: {MODEL_SAVE_PATH}/model_finetuned_final.h5")
    print(f"Model TFLite: {TFLITE_MODEL_PATH}")
    print("\nModel siap untuk deployment!")


if __name__ == "__main__":
    main()
