"""
Transfer Learning + Fine-Tuning CNN Batik (MobileNetV2) + TFLite
Perbaikan: preprocessing tepat, BN freeze saat FT, LR logging, class weights, ds integrity non-interactive.
"""

import os, json, warnings, numpy as np
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2, mobilenet_v2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
warnings.filterwarnings('ignore')

# ---------------- Config ----------------
DATASET_PATH = "_dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
FINE_TUNE_EPOCHS = 30
FINE_TUNE_LR = 1e-5      # <- lebih kecil & stabil
MODEL_SAVE_PATH = "models"
TFLITE_MODEL_PATH = "models/batik_classifier.tflite"
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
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
        self.class_weight = None
        self.train_generator = None
        self.validation_generator = None
        self.class_indices = None
        self.index_to_class = None
        self.setup_gpu()

    def setup_gpu(self):
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"GPU tersedia: {len(gpus)} device(s)")
            except RuntimeError as e:
                print(f"Error konfigurasi GPU: {e}")
        else:
            print("GPU tidak tersedia, menggunakan CPU")

    def validate_dataset_integrity(self):
        """Quick integrity check tanpa prompt blocking."""
        print("\n=== VALIDASI INTEGRITAS DATASET ===")
        try:
            from PIL import Image
        except Exception:
            print("Pillow tidak tersedia, lewati validasi cepat.")
            return []

        corrupted_files = []
        for class_name in self.class_names:
            class_path = os.path.join(self.dataset_path, class_name)
            for filename in os.listdir(class_path):
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    continue
                file_path = os.path.join(class_path, filename)
                if os.path.getsize(file_path) < 1024:
                    corrupted_files.append(f"{class_name}/{filename} (too small)")
                    continue
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                    with Image.open(file_path) as img:
                        img.load()
                except Exception as e:
                    corrupted_files.append(f"{class_name}/{filename} (PIL error: {str(e)[:50]})")

        if corrupted_files:
            print(f"⚠️  {len(corrupted_files)} file berpotensi korup (training tetap dilanjutkan).")
        else:
            print("✅ All files passed basic validation")
        return corrupted_files

    def analyze_dataset(self):
        print("=== ANALISIS DATASET ===")
        self.class_names = sorted([d for d in os.listdir(self.dataset_path)
                                   if os.path.isdir(os.path.join(self.dataset_path, d))])
        self.num_classes = len(self.class_names)
        print(f"Jumlah kelas: {self.num_classes}")
        print(f"Kelas batik: {self.class_names}")

        class_counts, total_images = {}, 0
        for c in self.class_names:
            p = os.path.join(self.dataset_path, c)
            n = len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[c] = n
            total_images += n
        print(f"\nTotal gambar: {total_images}")
        for k, v in class_counts.items():
            print(f"  {k}: {v}")

        # class weights (imbalance handling)
        y = []
        for i, c in enumerate(self.class_names):
            y += [i] * class_counts[c]
        if len(set(y)) > 1:
            cw = compute_class_weight('balanced', classes=np.arange(self.num_classes), y=np.array(y))
            self.class_weight = {i: float(w) for i, w in enumerate(cw)}
            print("\nClass weights:", self.class_weight)

        self.validate_dataset_integrity()

        plt.figure(figsize=(15, 8))
        plt.bar(range(len(class_counts)), list(class_counts.values()))
        plt.title('Distribusi Jumlah Gambar per Kelas Batik')
        plt.xlabel('Kelas Batik'); plt.ylabel('Jumlah Gambar')
        plt.xticks(range(len(class_counts)), self.class_names, rotation=45, ha='right')
        plt.tight_layout(); plt.savefig(f'{MODEL_SAVE_PATH}/dataset_distribution.png', dpi=300, bbox_inches='tight'); plt.show()
        return class_counts

    def create_data_generators(self):
        print("\n=== MEMBUAT DATA GENERATORS ===")
        # ⚠️ MobileNetV2 butuh preprocessing [-1, 1]
        preprocess = mobilenet_v2.preprocess_input

        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess,
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        validation_datagen = ImageDataGenerator(
            preprocessing_function=preprocess,
            validation_split=0.2
        )

        self.train_generator = train_datagen.flow_from_directory(
            self.dataset_path, target_size=self.img_size, batch_size=BATCH_SIZE,
            class_mode='categorical', subset='training', shuffle=True, seed=SEED)

        self.validation_generator = validation_datagen.flow_from_directory(
            self.dataset_path, target_size=self.img_size, batch_size=BATCH_SIZE,
            class_mode='categorical', subset='validation', shuffle=False, seed=SEED)

        print(f"Training samples: {self.train_generator.samples}")
        print(f"Validation samples: {self.validation_generator.samples}")
        self.class_indices = self.train_generator.class_indices
        self.index_to_class = {v: k for k, v in self.class_indices.items()}
        with open(f'{MODEL_SAVE_PATH}/class_mapping.json', 'w') as f:
            json.dump(self.class_indices, f, indent=2)

    def visualize_sample_images(self):
        print("\n=== VISUALISASI SAMPLE GAMBAR ===")
        import itertools
        fig, axes = plt.subplots(4, 5, figsize=(20, 16)); axes = axes.ravel()
        for i, c in enumerate(itertools.islice(self.class_names, 20)):
            class_path = os.path.join(self.dataset_path, c)
            files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if files:
                img = keras.preprocessing.image.load_img(os.path.join(class_path, files[0]), target_size=self.img_size)
                axes[i].imshow(img); axes[i].set_title(c, fontsize=10); axes[i].axis('off')
        plt.tight_layout(); plt.savefig(f'{MODEL_SAVE_PATH}/sample_images.png', dpi=300, bbox_inches='tight'); plt.show()

    def create_base_model(self):
        print("\n=== MEMBUAT BASE MODEL ===")
        base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(*self.img_size, 3))
        base.trainable = False

        inputs = layers.Input(shape=(*self.img_size, 3))
        # (sudah dipreprocess di generator → tidak preprocess lagi di sini)
        x = base(inputs, training=False)  # BN tetap inference
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        model = keras.Model(inputs, outputs)

        metrics = ['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                      loss='categorical_crossentropy', metrics=metrics)
        self.model = model

        print(f"Base model: {base.name}")
        print(f"Total parameters: {model.count_params():,}")
        trainables = sum([tf.size(w).numpy() for w in model.trainable_weights])
        print(f"Trainable parameters: {trainables:,}")
        return model

    def train_model(self):
        print("\n=== TRAINING MODEL (TRANSFER LEARNING) ===")
        callbacks = [
            keras.callbacks.ModelCheckpoint(f'{MODEL_SAVE_PATH}/best_model_transfer.h5',
                                            monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
            # log LR ke history supaya panel LR tidak kosong
            keras.callbacks.LearningRateScheduler(lambda epoch, lr: lr, verbose=0)
        ]
        self.history = self.model.fit(
            self.train_generator,
            epochs=EPOCHS,
            validation_data=self.validation_generator,
            callbacks=callbacks,
            verbose=1,
            class_weight=self.class_weight
        )
        self.model.save(f'{MODEL_SAVE_PATH}/model_transfer_final.h5')
        print("Transfer learning selesai!")

    def fine_tune_model(self):
        print("\n=== FINE-TUNING MODEL ===")
        base_model = self.model.layers[1]  # MobileNetV2 dalam graph fungsional: inputs(0), base(1), ...
        base_model.trainable = True

        # Unfreeze bertahap: hanya ~30 layer terakhir
        fine_tune_at = len(base_model.layers) - 30
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        # Bekukan seluruh BatchNorm (stabilkan saat FT)
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        metrics = ['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
                           loss='categorical_crossentropy', metrics=metrics)

        print(f"Fine-tuning {len(base_model.layers) - fine_tune_at} layer terakhir (BN dibekukan)")
        print(f"Total trainable parameters: {sum([tf.size(w).numpy() for w in self.model.trainable_weights]):,}")

        callbacks = [
            keras.callbacks.ModelCheckpoint(f'{MODEL_SAVE_PATH}/best_model_finetuned.h5',
                                            monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-8, verbose=1),
            keras.callbacks.LearningRateScheduler(lambda epoch, lr: lr, verbose=0)
        ]
        self.fine_tune_history = self.model.fit(
            self.train_generator,
            epochs=EPOCHS + FINE_TUNE_EPOCHS,
            validation_data=self.validation_generator,
            callbacks=callbacks,
            verbose=1,
            initial_epoch=len(self.history.history['loss']),
            class_weight=self.class_weight
        )
        self.model.save(f'{MODEL_SAVE_PATH}/model_finetuned_final.h5')
        print("Fine-tuning selesai!")

    def plot_training_history(self):
        print("\n=== PLOTTING TRAINING HISTORY ===")
        import math
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        if self.fine_tune_history:
            transfer_epochs = len(self.history.history['loss'])
            fine_tune_epochs = len(self.fine_tune_history.history['loss'])
            keys = set(self.history.history.keys()).union(self.fine_tune_history.history.keys())
            combined_history = {}
            for k in keys:
                combined_history[k] = self.history.history.get(k, []) + self.fine_tune_history.history.get(k, [])
            epochs_range = range(transfer_epochs + fine_tune_epochs)
            transfer_end = transfer_epochs
        else:
            combined_history = self.history.history
            epochs_range = range(len(combined_history['loss']))
            transfer_end = None

        axes[0, 0].plot(epochs_range, combined_history['loss'], label='Training Loss')
        axes[0, 0].plot(epochs_range, combined_history['val_loss'], label='Validation Loss')
        if transfer_end: axes[0, 0].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
        axes[0, 0].set_title('Model Loss'); axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss'); axes[0, 0].legend()

        axes[0, 1].plot(epochs_range, combined_history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(epochs_range, combined_history['val_accuracy'], label='Validation Accuracy')
        if transfer_end: axes[0, 1].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
        axes[0, 1].set_title('Model Accuracy'); axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('Accuracy'); axes[0, 1].legend()

        if 'top_3_accuracy' in combined_history:
            axes[1, 0].plot(epochs_range, combined_history['top_3_accuracy'], label='Training Top-3 Acc')
            axes[1, 0].plot(epochs_range, combined_history['val_top_3_accuracy'], label='Validation Top-3 Acc')
            if transfer_end: axes[1, 0].axvline(x=transfer_end, color='r', linestyle='--', label='Fine-tuning Start')
            axes[1, 0].set_title('Model Top-3 Accuracy'); axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('Top-3 Accuracy'); axes[1, 0].legend()
        else:
            axes[1, 0].text(0.5, 0.5, 'Top-3 Accuracy\nData Not Available', ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Top-3 Accuracy')

        if 'lr' in combined_history:
            axes[1, 1].plot(epochs_range, combined_history['lr'], label='Learning Rate')
            axes[1, 1].set_title('Learning Rate'); axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('Learning Rate'); axes[1, 1].set_yscale('log'); axes[1, 1].legend()
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning Rate\nData Not Available', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Learning Rate')

        plt.tight_layout(); plt.savefig(f'{MODEL_SAVE_PATH}/training_history.png', dpi=300, bbox_inches='tight'); plt.show()

    def evaluate_model(self):
        print("\n=== EVALUASI MODEL ===")
        self.validation_generator.reset()
        predictions = self.model.predict(self.validation_generator, verbose=1)
        predicted = np.argmax(predictions, axis=1)
        true = self.validation_generator.classes
        sorted_classes = sorted(self.validation_generator.class_indices.items(), key=lambda x: x[1])
        class_names = [name for name, _ in sorted_classes]
        labels = [idx for _, idx in sorted_classes]

        print("\nClassification Report:")
        print(classification_report(true, predicted, labels=labels, target_names=class_names, zero_division=0))

        report = classification_report(true, predicted, labels=labels, target_names=class_names, zero_division=0, output_dict=True)
        cm = confusion_matrix(true, predicted, labels=labels)

        plt.figure(figsize=(16, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix - Klasifikasi Batik'); plt.xlabel('Predicted Label'); plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
        plt.tight_layout(); plt.savefig(f'{MODEL_SAVE_PATH}/confusion_matrix.png', dpi=300, bbox_inches='tight'); plt.show()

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
        print("\n=== KONVERSI KE TENSORFLOW LITE ===")
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        if optimize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            def representative_dataset():
                # iterate seluruh batch validasi sampai ~200 sample
                count = 0
                for x, _ in self.validation_generator:
                    yield [x.astype(np.float32)]
                    count += x.shape[0]
                    if count >= 200:
                        break

            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
            print("Menggunakan INT8 quantization untuk optimasi...")

        try:
            tflite_model = converter.convert()
            with open(TFLITE_MODEL_PATH, 'wb') as f:
                f.write(tflite_model)
            if os.path.exists(f'{MODEL_SAVE_PATH}/model_finetuned_final.h5'):
                original_size = os.path.getsize(f'{MODEL_SAVE_PATH}/model_finetuned_final.h5')
                tflite_size = os.path.getsize(TFLITE_MODEL_PATH)
                print(f"Model asli: {original_size/(1024*1024):.2f} MB | TFLite: {tflite_size/(1024*1024):.2f} MB "
                      f"(-{(1 - tflite_size/original_size)*100:.1f}%)")
            return tflite_model
        except Exception as e:
            print(f"Error INT8: {e} → fallback ke FP16.")
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
            tflite_model = converter.convert()
            with open(TFLITE_MODEL_PATH, 'wb') as f:
                f.write(tflite_model)
            return tflite_model

    def test_tflite_inference(self, test_image_path=None):
        print("\n=== TEST TFLITE INFERENCE ===")
        interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH); interpreter.allocate_tensors()
        input_details, output_details = interpreter.get_input_details(), interpreter.get_output_details()
        print(f"Input shape: {input_details[0]['shape']} | Output shape: {output_details[0]['shape']}")

        if test_image_path is None:
            batch = next(iter(self.validation_generator))
            test_image, true_label = batch[0][0], np.argmax(batch[1][0])
        else:
            img = keras.preprocessing.image.load_img(test_image_path, target_size=self.img_size)
            test_image = mobilenet_v2.preprocess_input(keras.preprocessing.image.img_to_array(img))
            true_label = None

        if input_details[0]['dtype'] == np.uint8:
            input_data = (test_image + 1.0) * 127.5   # dari [-1,1] → [0,255]
            input_data = input_data.astype(np.uint8)
        else:
            input_data = test_image.astype(np.float32)

        input_data = np.expand_dims(input_data, axis=0)
        import time; start = time.time()
        interpreter.set_tensor(input_details[0]['index'], input_data); interpreter.invoke()
        inf_ms = (time.time() - start) * 1000
        output_data = interpreter.get_tensor(output_details[0]['index'])

        if output_details[0]['dtype'] == np.uint8:
            scale, zero_point = output_details[0]['quantization']
            output_data = scale * (output_data - zero_point)

        preds = tf.nn.softmax(output_data[0]).numpy()
        top1 = np.argmax(preds); conf = preds[top1]; pred_class = self.index_to_class[top1]

        print(f"Waktu inference: {inf_ms:.2f} ms")
        print(f"Prediksi: {pred_class} (confidence: {conf:.3f})")
        if true_label is not None:
            print(f"Label sebenarnya: {self.index_to_class[true_label]} | {'BENAR' if top1 == true_label else 'SALAH'}")

        top3_idx = np.argsort(preds)[-3:][::-1]
        print("\nTop-3 Predictions:")
        for i, idx in enumerate(top3_idx):
            print(f"  {i+1}. {self.index_to_class[idx]}: {preds[idx]:.3f}")
        return pred_class, conf, inf_ms

    def predict_image(self, image_path, use_tflite=True):
        if use_tflite and os.path.exists(TFLITE_MODEL_PATH):
            return self.predict_with_tflite(image_path)
        else:
            return self.predict_with_keras(image_path)

    def predict_with_keras(self, image_path):
        img = keras.preprocessing.image.load_img(image_path, target_size=self.img_size)
        arr = mobilenet_v2.preprocess_input(keras.preprocessing.image.img_to_array(img))
        arr = np.expand_dims(arr, axis=0)
        preds = self.model.predict(arr, verbose=0)[0]
        idx = np.argmax(preds)
        return self.index_to_class[idx], preds[idx], preds

    def predict_with_tflite(self, image_path):
        interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH); interpreter.allocate_tensors()
        input_details, output_details = interpreter.get_input_details(), interpreter.get_output_details()
        img = keras.preprocessing.image.load_img(image_path, target_size=self.img_size)
        arr = mobilenet_v2.preprocess_input(keras.preprocessing.image.img_to_array(img))
        if input_details[0]['dtype'] == np.uint8:
            inp = ((arr + 1.0) * 127.5).astype(np.uint8)
        else:
            inp = arr.astype(np.float32)
        inp = np.expand_dims(inp, 0)
        interpreter.set_tensor(input_details[0]['index'], inp); interpreter.invoke()
        out = interpreter.get_tensor(output_details[0]['index'])
        if output_details[0]['dtype'] == np.uint8:
            scale, zero_point = output_details[0]['quantization']
            out = scale * (out - zero_point)
        preds = tf.nn.softmax(out[0]).numpy()
        idx = np.argmax(preds)
        return self.index_to_class[idx], preds[idx], preds

    def save_model_info(self):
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
            'preprocessing': {'mobilenet_v2.preprocess_input': True, 'target_size': self.img_size}
        }
        with open(f'{MODEL_SAVE_PATH}/model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        print(f"Informasi model disimpan di: {MODEL_SAVE_PATH}/model_info.json")


def main():
    print("=== BATIK CLASSIFIER - TRANSFER LEARNING & FINE-TUNING ===")
    classifier = BatikClassifier()
    classifier.analyze_dataset()
    classifier.create_data_generators()
    classifier.visualize_sample_images()
    classifier.create_base_model()
    classifier.train_model()
    classifier.fine_tune_model()
    classifier.plot_training_history()
    eval_results = classifier.evaluate_model()
    classifier.convert_to_tflite(optimize=True)
    classifier.test_tflite_inference()
    classifier.save_model_info()
    print("\n=== TRAINING SELESAI ===")
    print(f"Akurasi Final: {eval_results['overall_accuracy']:.3f}")
    print(f"Model Keras: {MODEL_SAVE_PATH}/model_finetuned_final.h5")
    print(f"Model TFLite: {TFLITE_MODEL_PATH}")
    print("\nModel siap untuk deployment!")

if __name__ == "__main__":
    main()
