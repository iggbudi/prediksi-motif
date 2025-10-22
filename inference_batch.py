"""
Script untuk batch inference multiple gambar batik
Berguna untuk evaluasi pada test set atau prediksi massal

Usage:
    python inference_batch.py --input_dir path/to/images/
    python inference_batch.py --input_dir path/to/images/ --output_csv results.csv
"""

import os
import argparse
import json
import pandas as pd
import numpy as np
from pathlib import Path
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from inference_single import BatikInference

class BatchInference:
    def __init__(self, model_dir='models'):
        """
        Initialize batch inference engine
        
        Args:
            model_dir: Directory containing model files
        """
        self.model_dir = model_dir
        self.inference_engine = BatikInference(
            model_path=os.path.join(model_dir, 'model_finetuned_final.h5'),
            tflite_path=os.path.join(model_dir, 'batik_classifier.tflite'),
            class_mapping_path=os.path.join(model_dir, 'class_mapping.json')
        )
        
    def get_image_files(self, input_dir):
        """Get all image files from directory and subdirectories"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = []
        
        input_path = Path(input_dir)
        
        if input_path.is_file():
            # Single file
            if input_path.suffix.lower() in image_extensions:
                image_files.append(input_path)
        elif input_path.is_dir():
            # Directory - search recursively
            for ext in image_extensions:
                image_files.extend(input_path.rglob(f'*{ext}'))
                image_files.extend(input_path.rglob(f'*{ext.upper()}'))
        
        return sorted(image_files)
    
    def extract_true_label(self, image_path, use_parent_dir=True):
        """
        Extract true label from image path
        Assumes directory structure: class_name/image.jpg
        """
        path = Path(image_path)
        
        if use_parent_dir:
            # Use parent directory name as true label
            parent_dir = path.parent.name
            if parent_dir in self.inference_engine.class_indices:
                return parent_dir
        
        # Try to extract from filename
        filename = path.stem
        for class_name in self.inference_engine.class_indices:
            if class_name.lower() in filename.lower():
                return class_name
        
        return None
    
    def predict_batch(self, input_dir, use_tflite=True, extract_true_labels=True):
        """
        Predict multiple images
        
        Args:
            input_dir: Directory containing images
            use_tflite: Use TFLite model (faster)
            extract_true_labels: Try to extract true labels from path
        
        Returns:
            DataFrame with results
        """
        print(f"=== BATCH INFERENCE ===")
        print(f"Input directory: {input_dir}")
        print(f"Model: {'TensorFlow Lite' if use_tflite else 'Keras'}")
        
        # Get image files
        image_files = self.get_image_files(input_dir)
        print(f"Found {len(image_files)} image files")
        
        if len(image_files) == 0:
            print("No image files found!")
            return None
        
        # Prepare results
        results = []
        total_inference_time = 0
        
        # Process each image
        for image_path in tqdm(image_files, desc="Processing images"):
            try:
                # Predict
                if use_tflite:
                    result = self.inference_engine.predict_with_tflite(str(image_path))
                else:
                    result = self.inference_engine.predict_with_keras(str(image_path))
                
                if result is None:
                    continue
                
                # Extract true label if possible
                true_label = None
                if extract_true_labels:
                    true_label = self.extract_true_label(image_path)
                
                # Get top predictions
                top_preds = self.inference_engine.get_top_predictions(result['all_predictions'], top_k=3)
                
                # Store result
                result_row = {
                    'image_path': str(image_path),
                    'image_name': image_path.name,
                    'predicted_class': result['predicted_class'],
                    'confidence': result['confidence'],
                    'inference_time_ms': result['inference_time_ms'],
                    'true_label': true_label,
                    'correct': true_label == result['predicted_class'] if true_label else None,
                    'top2_class': top_preds[1]['class'] if len(top_preds) > 1 else None,
                    'top2_confidence': top_preds[1]['confidence'] if len(top_preds) > 1 else None,
                    'top3_class': top_preds[2]['class'] if len(top_preds) > 2 else None,
                    'top3_confidence': top_preds[2]['confidence'] if len(top_preds) > 2 else None,
                }
                
                results.append(result_row)
                total_inference_time += result['inference_time_ms']
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        if len(df) > 0:
            print(f"\nProcessed {len(df)} images successfully")
            print(f"Total inference time: {total_inference_time:.1f} ms")
            print(f"Average inference time: {total_inference_time/len(df):.1f} ms per image")
            
            # Calculate accuracy if true labels available
            if extract_true_labels and df['true_label'].notna().any():
                accuracy = df['correct'].mean()
                print(f"Accuracy: {accuracy:.3f} ({df['correct'].sum()}/{len(df)})")
        
        return df
    
    def analyze_results(self, df, save_dir=None):
        """Analyze batch prediction results"""
        if df is None or len(df) == 0:
            print("No results to analyze")
            return
        
        print("\n=== ANALISIS HASIL BATCH INFERENCE ===")
        
        # Basic statistics
        print(f"Total gambar: {len(df)}")
        print(f"Rata-rata confidence: {df['confidence'].mean():.3f}")
        print(f"Median confidence: {df['confidence'].median():.3f}")
        print(f"Min confidence: {df['confidence'].min():.3f}")
        print(f"Max confidence: {df['confidence'].max():.3f}")
        
        # Prediction distribution
        print(f"\nDistribusi Prediksi:")
        pred_counts = df['predicted_class'].value_counts()
        for class_name, count in pred_counts.head(10).items():
            print(f"  {class_name}: {count} gambar")
        
        # Accuracy analysis if true labels available
        if df['true_label'].notna().any():
            print(f"\nAnalisis Akurasi:")
            accuracy = df['correct'].mean()
            print(f"Overall Accuracy: {accuracy:.3f}")
            
            # Per-class accuracy
            class_accuracy = df.groupby('true_label')['correct'].agg(['count', 'sum', 'mean'])
            class_accuracy.columns = ['total', 'correct', 'accuracy']
            class_accuracy = class_accuracy.sort_values('accuracy', ascending=False)
            
            print(f"\nAkurasi per Kelas:")
            for class_name, row in class_accuracy.iterrows():
                print(f"  {class_name}: {row['accuracy']:.3f} ({row['correct']:.0f}/{row['total']:.0f})")
        
        # Visualization
        self.create_visualizations(df, save_dir)
    
    def create_visualizations(self, df, save_dir=None):
        """Create visualizations for batch results"""
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # 1. Confidence distribution
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.hist(df['confidence'], bins=30, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Confidence Scores')
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        
        # 2. Prediction distribution
        plt.subplot(2, 2, 2)
        pred_counts = df['predicted_class'].value_counts().head(15)
        plt.bar(range(len(pred_counts)), pred_counts.values)
        plt.title('Top 15 Predicted Classes')
        plt.xlabel('Class Index')
        plt.ylabel('Count')
        plt.xticks(range(len(pred_counts)), pred_counts.index, rotation=45, ha='right')
        
        # 3. Inference time distribution
        plt.subplot(2, 2, 3)
        plt.hist(df['inference_time_ms'], bins=30, alpha=0.7, edgecolor='black')
        plt.title('Inference Time Distribution')
        plt.xlabel('Inference Time (ms)')
        plt.ylabel('Frequency')
        
        # 4. Confidence vs Correctness (if true labels available)
        plt.subplot(2, 2, 4)
        if df['true_label'].notna().any():
            correct_conf = df[df['correct'] == True]['confidence']
            incorrect_conf = df[df['correct'] == False]['confidence']
            
            plt.hist(correct_conf, bins=20, alpha=0.7, label='Correct', color='green')
            plt.hist(incorrect_conf, bins=20, alpha=0.7, label='Incorrect', color='red')
            plt.title('Confidence Distribution by Correctness')
            plt.xlabel('Confidence')
            plt.ylabel('Frequency')
            plt.legend()
        else:
            plt.text(0.5, 0.5, 'True labels\nnot available', ha='center', va='center', 
                    transform=plt.gca().transAxes)
            plt.title('Confidence vs Correctness')
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'batch_analysis.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Confusion matrix if true labels available
        if df['true_label'].notna().any():
            self.plot_confusion_matrix(df, save_dir)
    
    def plot_confusion_matrix(self, df, save_dir=None):
        """Plot confusion matrix"""
        from sklearn.metrics import confusion_matrix
        
        # Filter rows with true labels
        df_with_labels = df[df['true_label'].notna()]
        
        if len(df_with_labels) == 0:
            return
        
        # Get unique classes
        all_classes = sorted(set(df_with_labels['true_label'].tolist() + 
                               df_with_labels['predicted_class'].tolist()))
        
        # Compute confusion matrix
        cm = confusion_matrix(df_with_labels['true_label'], 
                            df_with_labels['predicted_class'], 
                            labels=all_classes)
        
        # Plot
        plt.figure(figsize=(16, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=all_classes, yticklabels=all_classes)
        plt.title('Confusion Matrix - Batch Inference')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'confusion_matrix_batch.png'), 
                       dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, df, output_path):
        """Save results to CSV"""
        if df is None or len(df) == 0:
            print("No results to save")
            return
        
        df.to_csv(output_path, index=False)
        print(f"Results saved to: {output_path}")
        
        # Also save summary
        summary_path = output_path.replace('.csv', '_summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=== BATCH INFERENCE SUMMARY ===\n")
            f.write(f"Total images processed: {len(df)}\n")
            f.write(f"Average confidence: {df['confidence'].mean():.3f}\n")
            f.write(f"Average inference time: {df['inference_time_ms'].mean():.1f} ms\n")
            
            if df['true_label'].notna().any():
                accuracy = df['correct'].mean()
                f.write(f"Overall accuracy: {accuracy:.3f}\n")
            
            f.write(f"\nTop 10 predicted classes:\n")
            for class_name, count in df['predicted_class'].value_counts().head(10).items():
                f.write(f"  {class_name}: {count}\n")
        
        print(f"Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='Batch inference untuk multiple gambar batik')
    parser.add_argument('--input_dir', required=True, help='Directory berisi gambar untuk diprediksi')
    parser.add_argument('--output_csv', help='Path output CSV (default: results.csv)')
    parser.add_argument('--model_dir', default='models', help='Directory model')
    parser.add_argument('--use_keras', action='store_true', help='Gunakan model Keras instead of TFLite')
    parser.add_argument('--no_true_labels', action='store_true', help='Jangan extract true labels dari path')
    parser.add_argument('--analysis_dir', help='Directory untuk menyimpan visualisasi analisis')
    
    args = parser.parse_args()
    
    # Setup output path
    if args.output_csv is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        args.output_csv = f'batch_results_{timestamp}.csv'
    
    # Initialize batch inference
    batch_inference = BatchInference(args.model_dir)
    
    # Run batch prediction
    results_df = batch_inference.predict_batch(
        input_dir=args.input_dir,
        use_tflite=not args.use_keras,
        extract_true_labels=not args.no_true_labels
    )
    
    if results_df is not None:
        # Save results
        batch_inference.save_results(results_df, args.output_csv)
        
        # Analyze results
        batch_inference.analyze_results(results_df, args.analysis_dir)
        
        print(f"\nBatch inference completed successfully!")
        print(f"Results: {args.output_csv}")
        if args.analysis_dir:
            print(f"Analysis saved to: {args.analysis_dir}")
    else:
        print("Batch inference failed!")


if __name__ == "__main__":
    main()

