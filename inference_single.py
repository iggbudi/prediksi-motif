"""
Script untuk inference tunggal gambar batik
Menggunakan model TensorFlow Lite yang telah dioptimasi

Usage:
    python inference_single.py --image path/to/image.jpg
    python inference_single.py --image path/to/image.jpg --use_keras
"""

import os
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from pathlib import Path
import time

class BatikInference:
    def __init__(self, model_path=None, tflite_path=None, class_mapping_path=None):
        """
        Inisialisasi inference engine
        
        Args:
            model_path: Path ke model Keras (.h5)
            tflite_path: Path ke model TFLite (.tflite)
            class_mapping_path: Path ke file mapping kelas
        """
        self.img_size = (224, 224)
        
        # Default paths
        if model_path is None:
            model_path = "models/model_finetuned_final.h5"
        if tflite_path is None:
            tflite_path = "models/batik_classifier.tflite"
        if class_mapping_path is None:
            class_mapping_path = "models/class_mapping.json"
        
        self.model_path = model_path
        self.tflite_path = tflite_path
        
        # Load class mapping
        try:
            with open(class_mapping_path, 'r') as f:
                self.class_indices = json.load(f)
            self.index_to_class = {v: k for k, v in self.class_indices.items()}
            self.num_classes = len(self.class_indices)
            print(f"Loaded {self.num_classes} classes: {list(self.class_indices.keys())}")
        except FileNotFoundError:
            print(f"Error: Class mapping file tidak ditemukan: {class_mapping_path}")
            exit(1)
        
        # Initialize models
        self.keras_model = None
        self.tflite_interpreter = None
        
    def load_keras_model(self):
        """Load model Keras"""
        try:
            self.keras_model = keras.models.load_model(self.model_path)
            print(f"Model Keras berhasil dimuat: {self.model_path}")
            return True
        except Exception as e:
            print(f"Error loading Keras model: {e}")
            return False
    
    def load_tflite_model(self):
        """Load model TensorFlow Lite"""
        try:
            self.tflite_interpreter = tf.lite.Interpreter(model_path=self.tflite_path)
            self.tflite_interpreter.allocate_tensors()
            
            # Get input/output details
            self.input_details = self.tflite_interpreter.get_input_details()
            self.output_details = self.tflite_interpreter.get_output_details()
            
            print(f"Model TFLite berhasil dimuat: {self.tflite_path}")
            print(f"Input shape: {self.input_details[0]['shape']}")
            print(f"Input dtype: {self.input_details[0]['dtype']}")
            return True
        except Exception as e:
            print(f"Error loading TFLite model: {e}")
            return False
    
    def preprocess_image(self, image_path):
        """Preprocess gambar untuk inference"""
        try:
            # Load image
            img = keras.preprocessing.image.load_img(image_path, target_size=self.img_size)
            img_array = keras.preprocessing.image.img_to_array(img)
            
            # Normalize ke [0, 1]
            img_array = img_array / 255.0
            
            return img_array, img
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None, None
    
    def predict_with_keras(self, image_path):
        """Prediksi menggunakan model Keras"""
        if self.keras_model is None:
            if not self.load_keras_model():
                return None
        
        # Preprocess
        img_array, original_img = self.preprocess_image(image_path)
        if img_array is None:
            return None
        
        # Add batch dimension
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Inference
        start_time = time.time()
        predictions = self.keras_model.predict(img_batch, verbose=0)[0]
        inference_time = time.time() - start_time
        
        # Get results
        predicted_class_idx = np.argmax(predictions)
        confidence = predictions[predicted_class_idx]
        predicted_class = self.index_to_class[predicted_class_idx]
        
        return {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'inference_time_ms': inference_time * 1000,
            'all_predictions': predictions,
            'original_image': original_img
        }
    
    def predict_with_tflite(self, image_path):
        """Prediksi menggunakan model TensorFlow Lite"""
        if self.tflite_interpreter is None:
            if not self.load_tflite_model():
                return None
        
        # Preprocess
        img_array, original_img = self.preprocess_image(image_path)
        if img_array is None:
            return None
        
        # Prepare input untuk TFLite
        if self.input_details[0]['dtype'] == np.uint8:
            # INT8 quantized model
            input_data = (img_array * 255).astype(np.uint8)
        else:
            # Float32 model
            input_data = img_array.astype(np.float32)
        
        # Add batch dimension
        input_data = np.expand_dims(input_data, axis=0)
        
        # Set input tensor
        self.tflite_interpreter.set_tensor(self.input_details[0]['index'], input_data)
        
        # Inference
        start_time = time.time()
        self.tflite_interpreter.invoke()
        inference_time = time.time() - start_time
        
        # Get output
        output_data = self.tflite_interpreter.get_tensor(self.output_details[0]['index'])
        
        # Denormalize jika quantized
        if self.output_details[0]['dtype'] == np.uint8:
            scale, zero_point = self.output_details[0]['quantization']
            output_data = scale * (output_data - zero_point)
        
        # Softmax untuk mendapatkan probabilitas
        predictions = tf.nn.softmax(output_data[0]).numpy()
        
        # Get results
        predicted_class_idx = np.argmax(predictions)
        confidence = predictions[predicted_class_idx]
        predicted_class = self.index_to_class[predicted_class_idx]
        
        return {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'inference_time_ms': inference_time * 1000,
            'all_predictions': predictions,
            'original_image': original_img
        }
    
    def get_top_predictions(self, predictions, top_k=3):
        """Mendapatkan top-k predictions"""
        top_indices = np.argsort(predictions)[-top_k:][::-1]
        top_predictions = []
        
        for i, idx in enumerate(top_indices):
            class_name = self.index_to_class[idx]
            confidence = predictions[idx]
            top_predictions.append({
                'rank': i + 1,
                'class': class_name,
                'confidence': float(confidence)
            })
        
        return top_predictions
    
    def visualize_prediction(self, result, image_path, save_path=None):
        """Visualisasi hasil prediksi"""
        if result is None:
            print("Tidak ada hasil untuk divisualisasikan")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot gambar asli
        ax1.imshow(result['original_image'])
        ax1.set_title(f"Input Image\n{Path(image_path).name}")
        ax1.axis('off')
        
        # Plot top predictions
        top_preds = self.get_top_predictions(result['all_predictions'], top_k=5)
        
        classes = [pred['class'] for pred in top_preds]
        confidences = [pred['confidence'] for pred in top_preds]
        
        bars = ax2.barh(range(len(classes)), confidences)
        ax2.set_yticks(range(len(classes)))
        ax2.set_yticklabels(classes)
        ax2.set_xlabel('Confidence Score')
        ax2.set_title(f"Top 5 Predictions\nPredicted: {result['predicted_class']}\nConfidence: {result['confidence']:.3f}\nInference Time: {result['inference_time_ms']:.1f} ms")
        ax2.set_xlim(0, 1)
        
        # Color bars - hijau untuk prediksi tertinggi
        bars[0].set_color('green')
        for bar in bars[1:]:
            bar.set_color('lightblue')
        
        # Add confidence values on bars
        for i, (bar, conf) in enumerate(zip(bars, confidences)):
            ax2.text(conf + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{conf:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualisasi disimpan: {save_path}")
        
        plt.show()
    
    def predict_image(self, image_path, use_tflite=True, visualize=True, save_viz=None):
        """
        Prediksi kelas batik untuk gambar tunggal
        
        Args:
            image_path: Path ke gambar
            use_tflite: Gunakan TFLite (True) atau Keras (False)
            visualize: Tampilkan visualisasi hasil
            save_viz: Path untuk menyimpan visualisasi
        """
        print(f"\n=== PREDIKSI GAMBAR BATIK ===")
        print(f"Image: {image_path}")
        print(f"Model: {'TensorFlow Lite' if use_tflite else 'Keras'}")
        
        # Check if image exists
        if not os.path.exists(image_path):
            print(f"Error: Gambar tidak ditemukan: {image_path}")
            return None
        
        # Predict
        if use_tflite:
            result = self.predict_with_tflite(image_path)
        else:
            result = self.predict_with_keras(image_path)
        
        if result is None:
            print("Error: Gagal melakukan prediksi")
            return None
        
        # Print results
        print(f"\nHasil Prediksi:")
        print(f"Kelas: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Waktu Inference: {result['inference_time_ms']:.1f} ms")
        
        # Top predictions
        top_preds = self.get_top_predictions(result['all_predictions'], top_k=3)
        print(f"\nTop 3 Predictions:")
        for pred in top_preds:
            print(f"  {pred['rank']}. {pred['class']}: {pred['confidence']:.3f}")
        
        # Visualize
        if visualize:
            self.visualize_prediction(result, image_path, save_viz)
        
        return result


def main():
    parser = argparse.ArgumentParser(description='Prediksi kelas batik untuk gambar tunggal')
    parser.add_argument('--image', required=True, help='Path ke gambar yang akan diprediksi')
    parser.add_argument('--use_keras', action='store_true', help='Gunakan model Keras instead of TFLite')
    parser.add_argument('--no_viz', action='store_true', help='Tidak tampilkan visualisasi')
    parser.add_argument('--save_viz', help='Path untuk menyimpan visualisasi')
    parser.add_argument('--model_dir', default='models', help='Direktori model (default: models)')
    
    args = parser.parse_args()
    
    # Setup paths
    model_path = os.path.join(args.model_dir, 'model_finetuned_final.h5')
    tflite_path = os.path.join(args.model_dir, 'batik_classifier.tflite')
    class_mapping_path = os.path.join(args.model_dir, 'class_mapping.json')
    
    # Initialize inference engine
    inference = BatikInference(model_path, tflite_path, class_mapping_path)
    
    # Predict
    result = inference.predict_image(
        image_path=args.image,
        use_tflite=not args.use_keras,
        visualize=not args.no_viz,
        save_viz=args.save_viz
    )
    
    if result:
        print("\nPrediksi selesai!")
    else:
        print("Prediksi gagal!")


if __name__ == "__main__":
    main()

