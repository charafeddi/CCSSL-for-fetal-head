"""
Analyze epoch prediction images to find which epochs had good Dice scores.
This helps identify working teachers when checkpoints are collapsed.
"""

import os
import re
import glob
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import image as mpimg

def extract_dice_from_title(image_path):
    """Try to extract Dice score from image title (if it's visible in the image)."""
    try:
        # Read image
        img = mpimg.imread(image_path)
        
        # For now, we'll just check if the file exists
        # In a full implementation, you could use OCR to read the title
        return None
    except Exception as e:
        return None

def analyze_epoch_predictions(pred_dir="checkpoints/epoch_predictions"):
    """Analyze epoch predictions to find good epochs."""
    if not os.path.exists(pred_dir):
        print(f"❌ Prediction directory not found: {pred_dir}")
        return []
    
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "epoch_*.png")))
    
    if not pred_files:
        print(f"❌ No epoch prediction files found in {pred_dir}")
        return []
    
    print(f"Analyzing {len(pred_files)} epoch prediction files...")
    print("="*60)
    print("MANUAL CHECK REQUIRED:")
    print("="*60)
    print("\nPlease visually inspect the epoch prediction images to find:")
    print("  → Which epochs show good predictions (smooth, complete masks)")
    print("  → Which epochs show collapsed predictions (all black or fragmented)")
    print("\nBased on your earlier reports:")
    print("  → Epoch 33 had Dice 0.96 (GOOD)")
    print("  → Epoch 1-35 all have predictions saved")
    print("\n💡 RECOMMENDATION:")
    print("  → Check epochs 1-10 (early training)")
    print("  → Check epochs 30-35 (late training)")
    print("  → Find which epochs show good visual predictions")
    print("  → Then we can modify checkpoint saving to save those specific epochs")
    
    return pred_files

if __name__ == '__main__':
    analyze_epoch_predictions()

