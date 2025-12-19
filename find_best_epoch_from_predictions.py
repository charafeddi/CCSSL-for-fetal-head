"""
Find the best epoch by checking epoch prediction images.
This helps identify which epoch had a working teacher when checkpoints are collapsed.
"""

import os
import re
import glob
from PIL import Image
import numpy as np

def extract_dice_from_image(image_path):
    """Extract Dice score from epoch prediction image title."""
    try:
        # Try to read the image and extract text (if it's in the image)
        # For now, we'll just check if the file exists and get epoch number
        return None
    except:
        return None

def find_best_epochs_from_predictions(pred_dir="checkpoints/epoch_predictions"):
    """Find epochs with good predictions by checking image files."""
    if not os.path.exists(pred_dir):
        print(f"❌ Prediction directory not found: {pred_dir}")
        return []
    
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "epoch_*.png")))
    
    if not pred_files:
        print(f"❌ No epoch prediction files found in {pred_dir}")
        return []
    
    print(f"Found {len(pred_files)} epoch prediction files")
    print("\nEpoch predictions indicate which epochs had working teachers:")
    print("="*60)
    
    epochs_found = []
    for pred_file in pred_files:
        # Extract epoch number from filename
        match = re.search(r'epoch_(\d+)', os.path.basename(pred_file))
        if match:
            epoch = int(match.group(1))
            epochs_found.append(epoch)
            print(f"  → Epoch {epoch:3d}: {os.path.basename(pred_file)}")
    
    if epochs_found:
        print(f"\n✓ Found predictions for epochs: {min(epochs_found)} to {max(epochs_found)}")
        print(f"\n💡 RECOMMENDATION:")
        print(f"   → Check these epoch prediction images to see which had good Dice")
        print(f"   → If you see good predictions (e.g., epoch 1, 5, 10), those epochs had working teachers")
        print(f"   → You may need to modify checkpoint saving to save at those epochs")
    else:
        print(f"\n⚠️  Could not extract epoch numbers from filenames")
    
    return epochs_found

if __name__ == '__main__':
    find_best_epochs_from_predictions()

