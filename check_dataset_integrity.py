"""
Script untuk memeriksa integritas dataset dan menghapus file yang bermasalah
Mendeteksi file yang corrupted atau bukan gambar valid
"""

import os
import shutil
from PIL import Image
from pathlib import Path
import cv2
import numpy as np

def check_image_with_pil(image_path):
    """Check image using PIL"""
    try:
        with Image.open(image_path) as img:
            img.verify()  # Verify the image
        
        # Try to load again for actual reading
        with Image.open(image_path) as img:
            img.load()  # Load the image data
        return True, "OK"
    except Exception as e:
        return False, f"PIL Error: {str(e)}"

def check_image_with_opencv(image_path):
    """Check image using OpenCV"""
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return False, "OpenCV: Cannot read image"
        if img.size == 0:
            return False, "OpenCV: Empty image"
        return True, "OK"
    except Exception as e:
        return False, f"OpenCV Error: {str(e)}"

def get_file_info(image_path):
    """Get basic file information"""
    try:
        stat = os.stat(image_path)
        size_mb = stat.st_size / (1024 * 1024)
        return {
            'size_bytes': stat.st_size,
            'size_mb': size_mb,
            'exists': True
        }
    except:
        return {
            'size_bytes': 0,
            'size_mb': 0,
            'exists': False
        }

def check_dataset_integrity(dataset_path="dataset", create_backup=True):
    """
    Check integrity of all images in dataset
    
    Args:
        dataset_path: Path to dataset directory
        create_backup: Whether to create backup of problematic files
    """
    print("=== DATASET INTEGRITY CHECK ===")
    print(f"Dataset path: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset directory not found: {dataset_path}")
        return
    
    # Create backup directory if needed
    if create_backup:
        backup_dir = "dataset_backup_corrupted"
        os.makedirs(backup_dir, exist_ok=True)
        print(f"Backup directory: {backup_dir}")
    
    # Image extensions to check
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Statistics
    total_files = 0
    valid_files = 0
    corrupted_files = 0
    non_image_files = 0
    
    # Track problematic files
    problematic_files = []
    
    # Check each class directory
    class_dirs = [d for d in os.listdir(dataset_path) 
                  if os.path.isdir(os.path.join(dataset_path, d))]
    
    print(f"\nFound {len(class_dirs)} class directories")
    print("Checking each image file...")
    
    for class_name in sorted(class_dirs):
        class_path = os.path.join(dataset_path, class_name)
        print(f"\n📁 Checking class: {class_name}")
        
        class_valid = 0
        class_corrupted = 0
        
        # Get all files in class directory
        files = os.listdir(class_path)
        
        for filename in files:
            file_path = os.path.join(class_path, filename)
            
            # Skip directories
            if os.path.isdir(file_path):
                continue
            
            file_ext = Path(filename).suffix.lower()
            
            # Check if it's an image file by extension
            if file_ext not in image_extensions:
                print(f"  ⚠️  Non-image file: {filename}")
                non_image_files += 1
                continue
            
            total_files += 1
            
            # Get file info
            file_info = get_file_info(file_path)
            
            # Check if file is too small (likely corrupted)
            if file_info['size_bytes'] < 1024:  # Less than 1KB
                print(f"  ❌ Too small ({file_info['size_bytes']} bytes): {filename}")
                problematic_files.append({
                    'path': file_path,
                    'class': class_name,
                    'filename': filename,
                    'issue': f"File too small ({file_info['size_bytes']} bytes)",
                    'pil_ok': False,
                    'opencv_ok': False
                })
                corrupted_files += 1
                class_corrupted += 1
                continue
            
            # Check with PIL
            pil_ok, pil_msg = check_image_with_pil(file_path)
            
            # Check with OpenCV
            opencv_ok, opencv_msg = check_image_with_opencv(file_path)
            
            if pil_ok and opencv_ok:
                valid_files += 1
                class_valid += 1
                print(f"  ✅ {filename} ({file_info['size_mb']:.2f} MB)")
            else:
                corrupted_files += 1
                class_corrupted += 1
                issue_details = []
                if not pil_ok:
                    issue_details.append(pil_msg)
                if not opencv_ok:
                    issue_details.append(opencv_msg)
                
                issue_str = "; ".join(issue_details)
                print(f"  ❌ {filename}: {issue_str}")
                
                problematic_files.append({
                    'path': file_path,
                    'class': class_name,
                    'filename': filename,
                    'issue': issue_str,
                    'pil_ok': pil_ok,
                    'opencv_ok': opencv_ok,
                    'size_mb': file_info['size_mb']
                })
        
        print(f"  Class summary: {class_valid} valid, {class_corrupted} corrupted")
    
    # Print overall summary
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print(f"Total image files checked: {total_files}")
    print(f"Valid files: {valid_files}")
    print(f"Corrupted files: {corrupted_files}")
    print(f"Non-image files: {non_image_files}")
    print(f"Success rate: {(valid_files/total_files*100):.1f}%" if total_files > 0 else "No files")
    
    # Handle problematic files
    if problematic_files:
        print(f"\n❌ Found {len(problematic_files)} problematic files:")
        
        for i, file_info in enumerate(problematic_files, 1):
            print(f"  {i}. {file_info['class']}/{file_info['filename']}")
            print(f"     Issue: {file_info['issue']}")
        
        # Ask user what to do
        print(f"\n🔧 RECOMMENDED ACTIONS:")
        print("1. backup - Move corrupted files to backup directory")
        print("2. delete - Delete corrupted files permanently")
        print("3. ignore - Keep files as-is (training will fail)")
        
        while True:
            action = input("\nChoose action (backup/delete/ignore): ").lower().strip()
            
            if action in ['backup', 'delete', 'ignore']:
                break
            else:
                print("Please enter 'backup', 'delete', or 'ignore'")
        
        if action == 'backup':
            backup_corrupted_files(problematic_files, backup_dir)
        elif action == 'delete':
            delete_corrupted_files(problematic_files)
        else:
            print("Files left as-is. Training may fail on these files.")
    
    else:
        print("\n🎉 All files are valid! Dataset is ready for training.")
    
    return problematic_files

def backup_corrupted_files(problematic_files, backup_dir):
    """Move corrupted files to backup directory"""
    print(f"\n📦 Moving {len(problematic_files)} files to backup...")
    
    for file_info in problematic_files:
        src_path = file_info['path']
        
        # Create class subdirectory in backup
        backup_class_dir = os.path.join(backup_dir, file_info['class'])
        os.makedirs(backup_class_dir, exist_ok=True)
        
        # Move file
        dst_path = os.path.join(backup_class_dir, file_info['filename'])
        try:
            shutil.move(src_path, dst_path)
            print(f"  ✅ Moved: {file_info['class']}/{file_info['filename']}")
        except Exception as e:
            print(f"  ❌ Failed to move {file_info['filename']}: {e}")
    
    print(f"✅ Backup completed. Files moved to: {backup_dir}")

def delete_corrupted_files(problematic_files):
    """Delete corrupted files permanently"""
    print(f"\n🗑️  Deleting {len(problematic_files)} files...")
    
    # Double confirmation for deletion
    confirm = input("⚠️  Are you sure you want to DELETE these files permanently? (yes/no): ")
    
    if confirm.lower() != 'yes':
        print("Deletion cancelled.")
        return
    
    for file_info in problematic_files:
        try:
            os.remove(file_info['path'])
            print(f"  ✅ Deleted: {file_info['class']}/{file_info['filename']}")
        except Exception as e:
            print(f"  ❌ Failed to delete {file_info['filename']}: {e}")
    
    print("✅ Deletion completed.")

def quick_fix_dataset(dataset_path="dataset"):
    """Quick automatic fix - backup corrupted files"""
    print("🚀 QUICK FIX: Automatically backing up corrupted files...")
    
    problematic_files = []
    
    # Quick check without user interaction
    class_dirs = [d for d in os.listdir(dataset_path) 
                  if os.path.isdir(os.path.join(dataset_path, d))]
    
    for class_name in class_dirs:
        class_path = os.path.join(dataset_path, class_name)
        files = [f for f in os.listdir(class_path) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for filename in files:
            file_path = os.path.join(class_path, filename)
            
            # Quick PIL check
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    img.load()
            except:
                problematic_files.append({
                    'path': file_path,
                    'class': class_name,
                    'filename': filename,
                    'issue': 'PIL verification failed'
                })
    
    if problematic_files:
        backup_dir = "dataset_backup_corrupted"
        backup_corrupted_files(problematic_files, backup_dir)
        print(f"✅ Fixed {len(problematic_files)} corrupted files")
    else:
        print("✅ No corrupted files found")
    
    return len(problematic_files)

def main():
    print("🔍 DATASET INTEGRITY CHECKER")
    print("This tool will scan your dataset for corrupted or invalid image files")
    print("=" * 60)
    
    # Check if dataset exists
    if not os.path.exists("dataset"):
        print("❌ Dataset directory not found!")
        print("Make sure you have a 'dataset' folder with your images.")
        return
    
    print("Choose an option:")
    print("1. full  - Full integrity check with options")
    print("2. quick - Quick fix (auto-backup corrupted files)")
    
    while True:
        choice = input("\nEnter choice (full/quick): ").lower().strip()
        if choice in ['full', 'quick']:
            break
        print("Please enter 'full' or 'quick'")
    
    if choice == 'quick':
        corrupted_count = quick_fix_dataset()
        if corrupted_count == 0:
            print("\n🎉 Dataset is clean! You can now run training:")
            print("python batik_classifier_transfer_learning.py")
        else:
            print(f"\n✅ Fixed {corrupted_count} files. You can now run training:")
            print("python batik_classifier_transfer_learning.py")
    else:
        check_dataset_integrity()

if __name__ == "__main__":
    main()

