"""
Script untuk test setup dan validasi environment
Memastikan semua dependencies terinstall dan dataset tersedia
"""

import sys
import os
import importlib

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'tensorflow', 'keras', 'numpy', 'matplotlib', 'seaborn', 
        'sklearn', 'PIL', 'cv2', 'pandas', 'tqdm', 'pathlib'
    ]
    
    missing_packages = []
    
    print("=== CHECKING DEPENDENCIES ===")
    for package in required_packages:
        try:
            if package == 'PIL':
                importlib.import_module('PIL')
            elif package == 'cv2':
                importlib.import_module('cv2')
            elif package == 'sklearn':
                importlib.import_module('sklearn')
            else:
                importlib.import_module(package)
            print(f"✓ {package} - OK")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing_packages.append(package)
    
    return missing_packages

def check_tensorflow():
    """Check TensorFlow installation and GPU availability"""
    print("\n=== TENSORFLOW CHECK ===")
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
        
        # Check GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"GPU devices found: {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"  GPU {i}: {gpu}")
        else:
            print("No GPU devices found - will use CPU")
        
        # Test basic operation
        x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        y = tf.constant([[1.0, 1.0], [0.0, 1.0]])
        z = tf.matmul(x, y)
        print(f"TensorFlow basic operation test: PASSED")
        
        return True
    except Exception as e:
        print(f"TensorFlow error: {e}")
        return False

def check_dataset():
    """Check dataset structure"""
    print("\n=== DATASET CHECK ===")
    dataset_path = "dataset"
    
    if not os.path.exists(dataset_path):
        print(f"✗ Dataset directory not found: {dataset_path}")
        return False
    
    # Count classes and images
    classes = [d for d in os.listdir(dataset_path) 
               if os.path.isdir(os.path.join(dataset_path, d))]
    
    if len(classes) == 0:
        print(f"✗ No class directories found in {dataset_path}")
        return False
    
    print(f"✓ Found {len(classes)} classes:")
    
    total_images = 0
    for class_name in sorted(classes):
        class_path = os.path.join(dataset_path, class_name)
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        total_images += len(images)
        print(f"  {class_name}: {len(images)} images")
    
    print(f"✓ Total images: {total_images}")
    
    if total_images < 100:
        print("⚠ Warning: Very few images detected. Consider adding more data.")
    
    return True

def check_model_directory():
    """Check/create model directory"""
    print("\n=== MODEL DIRECTORY CHECK ===")
    model_dir = "models"
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        print(f"✓ Created model directory: {model_dir}")
    else:
        print(f"✓ Model directory exists: {model_dir}")
    
    return True

def run_minimal_test():
    """Run minimal functionality test"""
    print("\n=== MINIMAL FUNCTIONALITY TEST ===")
    try:
        import tensorflow as tf
        from tensorflow import keras
        import numpy as np
        
        # Create simple model
        model = keras.Sequential([
            keras.layers.Dense(10, activation='relu', input_shape=(5,)),
            keras.layers.Dense(3, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy')
        
        # Test data
        x = np.random.random((32, 5))
        y = keras.utils.to_categorical(np.random.randint(3, size=(32, 1)), 3)
        
        # Quick training test
        model.fit(x, y, epochs=1, verbose=0)
        
        # Test prediction
        pred = model.predict(x[:1], verbose=0)
        
        print("✓ Model creation and training: PASSED")
        return True
        
    except Exception as e:
        print(f"✗ Minimal test failed: {e}")
        return False

def main():
    """Main test function"""
    print("BATIK CLASSIFIER - ENVIRONMENT SETUP TEST")
    print("=" * 50)
    
    all_passed = True
    
    # Check dependencies
    missing = check_dependencies()
    if missing:
        print(f"\n⚠ Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        all_passed = False
    
    # Check TensorFlow
    if not check_tensorflow():
        all_passed = False
    
    # Check dataset
    if not check_dataset():
        print("⚠ Dataset issues detected. Make sure dataset folder contains class subdirectories with images.")
        all_passed = False
    
    # Check model directory
    check_model_directory()
    
    # Run minimal test
    if not run_minimal_test():
        all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print("Environment is ready for training.")
        print("Run: python batik_classifier_transfer_learning.py")
    else:
        print("❌ SOME TESTS FAILED!")
        print("Please fix the issues above before training.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

