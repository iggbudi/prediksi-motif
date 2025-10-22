"""
Test script untuk memverifikasi fix pada metrics error
"""

import tensorflow as tf
from tensorflow import keras

def test_metrics_compatibility():
    """Test compatibility metrics yang berbeda"""
    print("=== TESTING METRICS COMPATIBILITY ===")
    print(f"TensorFlow version: {tf.__version__}")
    
    # Test 1: Modern TopKCategoricalAccuracy
    try:
        metric = keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')
        print("✓ TopKCategoricalAccuracy - AVAILABLE")
        modern_available = True
    except Exception as e:
        print(f"✗ TopKCategoricalAccuracy - ERROR: {e}")
        modern_available = False
    
    # Test 2: Legacy top_k_categorical_accuracy
    try:
        # Create a simple model to test the metric
        model = keras.Sequential([
            keras.layers.Dense(10, input_shape=(5,)),
            keras.layers.Dense(3, activation='softmax')
        ])
        
        if modern_available:
            metrics = ['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        else:
            try:
                metrics = ['accuracy', 'top_k_categorical_accuracy']
                print("✓ top_k_categorical_accuracy - AVAILABLE")
            except:
                metrics = ['accuracy']
                print("✓ Using accuracy only - FALLBACK")
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=metrics
        )
        
        print(f"✓ Model compiled successfully with metrics: {[m.name if hasattr(m, 'name') else m for m in metrics]}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model compilation failed: {e}")
        return False

def test_simple_training():
    """Test simple training untuk memastikan tidak ada error"""
    print("\n=== TESTING SIMPLE TRAINING ===")
    
    try:
        import numpy as np
        
        # Create simple model
        model = keras.Sequential([
            keras.layers.Dense(10, activation='relu', input_shape=(5,)),
            keras.layers.Dense(3, activation='softmax')
        ])
        
        # Determine metrics to use
        try:
            metrics = ['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
            print("Using TopKCategoricalAccuracy")
        except:
            try:
                metrics = ['accuracy', 'top_k_categorical_accuracy']
                print("Using legacy top_k_categorical_accuracy")
            except:
                metrics = ['accuracy']
                print("Using accuracy only")
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=metrics
        )
        
        # Create dummy data
        x_train = np.random.random((100, 5))
        y_train = keras.utils.to_categorical(np.random.randint(3, size=(100, 1)), 3)
        
        # Test training for 1 epoch
        history = model.fit(x_train, y_train, epochs=1, verbose=0)
        
        print("✓ Training test successful!")
        print(f"Available metrics in history: {list(history.history.keys())}")
        
        return True
        
    except Exception as e:
        print(f"✗ Training test failed: {e}")
        return False

def main():
    print("BATIK CLASSIFIER - METRICS COMPATIBILITY TEST")
    print("=" * 50)
    
    # Test metrics
    metrics_ok = test_metrics_compatibility()
    
    # Test training
    training_ok = test_simple_training()
    
    print("\n" + "=" * 50)
    if metrics_ok and training_ok:
        print("🎉 ALL TESTS PASSED!")
        print("The error should be fixed. You can now run:")
        print("python batik_classifier_transfer_learning.py")
    else:
        print("❌ SOME TESTS FAILED!")
        print("There might still be compatibility issues.")
    
    return metrics_ok and training_ok

if __name__ == "__main__":
    main()

