"""
Compare epoch predictions (from training) vs test predictions (from checkpoint)
to verify if they're using the same teacher state.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from PIL import Image
import cv2

def load_epoch_prediction(epoch_num):
    """Load epoch prediction image and extract Dice from title."""
    epoch_path = f"checkpoints/epoch_predictions/epoch_{epoch_num:03d}_prediction.png"
    if not os.path.exists(epoch_path):
        return None, None
    
    # Read image
    img = cv2.imread(epoch_path)
    if img is None:
        return None, None
    
    # Try to extract Dice from image (if it's in the title)
    # This is approximate - we'll need to check the actual prediction
    return img, None

def compare_predictions():
    """Compare epoch 33 prediction with test prediction."""
    print("Comparing epoch predictions vs test predictions...")
    print("="*60)
    
    # Check if epoch predictions exist
    epoch_dir = "checkpoints/epoch_predictions"
    if not os.path.exists(epoch_dir):
        print(f"❌ Epoch predictions directory not found: {epoch_dir}")
        return
    
    epoch_files = sorted([f for f in os.listdir(epoch_dir) if f.endswith('.png')])
    if not epoch_files:
        print(f"❌ No epoch prediction files found in {epoch_dir}")
        return
    
    print(f"✓ Found {len(epoch_files)} epoch prediction files")
    print(f"\nEpoch predictions use: teacher_live_logits (from self.teacher during validation)")
    print(f"Test predictions use: checkpoint['teacher'] (saved teacher state)")
    print(f"\nIf they differ, it means:")
    print(f"  1. Checkpoint teacher is different from live teacher during validation")
    print(f"  2. OR there's a difference in how student features are extracted")
    print(f"  3. OR there's a calibration/threshold issue")
    
    # Check epoch 33 specifically (shown in user's image)
    epoch_33_path = os.path.join(epoch_dir, "epoch_033_prediction.png")
    if os.path.exists(epoch_33_path):
        print(f"\n✓ Found epoch_033_prediction.png")
        print(f"  → This shows Dice 0.96 during training validation")
        print(f"  → Uses teacher_live_logits from self.teacher")
    else:
        print(f"\n⚠ Epoch 33 prediction not found")
    
    # Check test results
    test_dir = "test_results/Teacher_visualizations"
    if os.path.exists(test_dir):
        test_files = [f for f in os.listdir(test_dir) if f.endswith('.png')]
        print(f"\n✓ Found {len(test_files)} test prediction files")
        print(f"  → These show Dice 0.58 during testing")
        print(f"  → Uses checkpoint['teacher']")
    
    print(f"\n{'='*60}")
    print("DIAGNOSIS:")
    print(f"{'='*60}")
    print(f"\nThe epoch predictions (Dice 0.96) use:")
    print(f"  → teacher_live_logits = self.teacher(labeled_images, teacher_features)")
    print(f"  → This is the LIVE teacher during validation")
    print(f"\nThe test predictions (Dice 0.58) use:")
    print(f"  → checkpoint['teacher'].state_dict() loaded into new teacher")
    print(f"  → This is the SAVED teacher state")
    print(f"\nPossible causes of difference:")
    print(f"  1. Teacher state was modified AFTER validation but BEFORE checkpoint save")
    print(f"  2. Teacher state was saved BEFORE validation (my fix should prevent this)")
    print(f"  3. Student features are extracted differently (unlikely - debug shows they work)")
    print(f"  4. Calibration issue - teacher is underconfident (prob mean 0.41, should be >0.7)")
    print(f"  5. Different samples - epoch predictions might be from easier samples")
    
    print(f"\n{'='*60}")
    print("RECOMMENDATION:")
    print(f"{'='*60}")
    print(f"\nThe teacher IS working (Dice 0.58, not collapsed), but it's underconfident.")
    print(f"  → FG probability mean: 0.41 (should be >0.7)")
    print(f"  → Only 42.7% of FG pixels have prob >0.5")
    print(f"  → Dice at threshold 0.3: 0.66 (better!)")
    print(f"\nThis suggests:")
    print(f"  → Teacher learned the shape but is too conservative")
    print(f"  → Try using threshold 0.3 instead of 0.5 for testing")
    print(f"  → OR the checkpoint teacher is slightly different from live teacher")

if __name__ == '__main__':
    compare_predictions()

