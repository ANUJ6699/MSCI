"""Simple script to check if the checkpoint file is valid"""
import os
import torch

MODEL_PATH = "camera_model_cnn.pth"

if not os.path.exists(MODEL_PATH):
    print(f"❌ File '{MODEL_PATH}' not found")
    exit(1)

file_size = os.path.getsize(MODEL_PATH)
print(f"File size: {file_size / (1024*1024):.2f} MB")

try:
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    print("✅ File loaded successfully")
    
    if isinstance(checkpoint, dict):
        print(f"✅ Valid checkpoint format (dictionary)")
        print(f"Keys: {list(checkpoint.keys())}")
        
        if 'class_names' in checkpoint:
            class_names = checkpoint['class_names']
            print(f"✅ Found {len(class_names)} camera classes:")
            for i, name in enumerate(class_names):
                print(f"   {i+1}. {name}")
        else:
            print("⚠️  Missing 'class_names' in checkpoint")
        
        if 'model_state' in checkpoint:
            print("✅ Found 'model_state' in checkpoint")
        else:
            print("⚠️  Missing 'model_state' in checkpoint")
    else:
        print("❌ Invalid checkpoint format")
        
except Exception as e:
    print(f"❌ Error loading file: {e}")
    print("\nThe file is corrupted. Please delete it and retrain:")
    print(f"  del {MODEL_PATH}")
    print("  python train.py")

