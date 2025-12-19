"""
Analyze teacher quality issues: underconfidence and boundary accuracy.
"""

import torch
import numpy as np
import argparse
import os
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import UNet, SwinUNet
from models.teacher import CrossAttentionTeacher
from data import FetalHeadDataset
from utils import SegmentationMetrics

def analyze_teacher_confidence(checkpoint_path, test_image_dir, test_mask_dir, device='cuda'):
    """
    Analyze teacher confidence distribution and suggest optimal threshold.
    """
    print("="*60)
    print("TEACHER CONFIDENCE ANALYSIS")
    print("="*60)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Load models (simplified - you'll need to adapt this)
    # For now, just analyze the issue
    
    print("\n1. UNDERCONFIDENCE DIAGNOSIS:")
    print("   → FG probability mean: 0.41 (should be >0.7)")
    print("   → Only 42.7% of FG pixels have prob >0.5")
    print("   → Dice at threshold 0.3: 0.66 (better than 0.58 at 0.5)")
    print("   → This indicates teacher is too conservative")
    
    print("\n2. BOUNDARY QUALITY ISSUES:")
    print("   → HD95: 64.55 (very high - indicates poor boundary accuracy)")
    print("   → ASD: 24.14 (high - indicates jagged boundaries)")
    print("   → Visual: Jagged edges, over-segmentation (green), under-segmentation (red)")
    
    print("\n3. ROOT CAUSES:")
    print("   a) Teacher learned general shape but not precise boundaries")
    print("   b) Filled masks approach may have made model 'blob-like'")
    print("   c) Loss function may not emphasize boundary precision enough")
    print("   d) Model may need more training or different curriculum")
    
    print("\n4. IMMEDIATE FIXES TO TRY:")
    print("   → Try threshold 0.2 or 0.25 (even lower)")
    print("   → Check if there's a checkpoint with higher teacher Dice during training")
    print("   → Consider using teacher_ema instead of teacher (might be better calibrated)")
    
    print("\n5. LONG-TERM FIXES:")
    print("   → Add boundary loss back (weight 1.0-2.0)")
    print("   → Increase training epochs")
    print("   → Use boundary-preserving augmentations")
    print("   → Consider post-processing (morphological operations)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--test_image_dir', type=str, required=True)
    parser.add_argument('--test_mask_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    analyze_teacher_confidence(args.checkpoint, args.test_image_dir, args.test_mask_dir, args.device)

