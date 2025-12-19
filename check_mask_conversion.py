"""
Quick diagnostic script to check if masks were converted correctly.
Shows before/after comparison for a few sample masks.
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
import matplotlib.pyplot as plt


def compare_masks(original_dir, filled_dir, num_samples=5):
    """
    Compare original and filled masks side by side.
    
    Args:
        original_dir: Directory with original masks
        filled_dir: Directory with filled masks
        num_samples: Number of samples to show
    """
    orig_path = Path(original_dir)
    filled_path = Path(filled_dir)
    
    if not orig_path.exists():
        print(f"❌ Error: Original directory does not exist: {original_dir}")
        return
    
    if not filled_path.exists():
        print(f"❌ Error: Filled directory does not exist: {filled_dir}")
        return
    
    # Find mask files
    image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
    mask_files = [f for f in orig_path.iterdir() 
                  if f.suffix.lower() in image_extensions]
    
    if len(mask_files) == 0:
        print(f"⚠️  No mask files found in {original_dir}")
        return
    
    print(f"📊 Comparing {min(num_samples, len(mask_files))} masks...")
    print("=" * 60)
    
    for i, mask_file in enumerate(mask_files[:num_samples]):
        orig_mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        filled_file = filled_path / mask_file.name
        filled_mask = cv2.imread(str(filled_file), cv2.IMREAD_GRAYSCALE) if filled_file.exists() else None
        
        if orig_mask is None:
            continue
        
        orig_fg = np.sum(orig_mask > 127)
        orig_ratio = orig_fg / orig_mask.size
        
        if filled_mask is not None:
            filled_fg = np.sum(filled_mask > 127)
            filled_ratio = filled_fg / filled_mask.size
            increase = filled_fg - orig_fg
            increase_ratio = filled_ratio / orig_ratio if orig_ratio > 0 else 0
            
            print(f"\n📄 {mask_file.name}:")
            print(f"   Original: {orig_fg} FG pixels ({orig_ratio:.2%})")
            print(f"   Filled:   {filled_fg} FG pixels ({filled_ratio:.2%})")
            print(f"   Increase: +{increase} pixels ({increase_ratio:.1f}x)")
            
            if increase_ratio < 1.1:
                print(f"   ⚠️  WARNING: Very small increase - mask might already be filled!")
        else:
            print(f"\n📄 {mask_file.name}:")
            print(f"   Original: {orig_fg} FG pixels ({orig_ratio:.2%})")
            print(f"   ❌ Filled mask not found!")
    
    print("\n" + "=" * 60)
    print("💡 Tip: If increases are small (<1.5x), masks might already be filled.")
    print("   Try using --method contour for more aggressive filling.")


def main():
    parser = argparse.ArgumentParser(
        description="Check mask conversion results"
    )
    parser.add_argument(
        '--original_dir',
        type=str,
        required=True,
        help='Directory with original masks'
    )
    parser.add_argument(
        '--filled_dir',
        type=str,
        required=True,
        help='Directory with filled masks'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=5,
        help='Number of samples to check'
    )
    
    args = parser.parse_args()
    
    compare_masks(args.original_dir, args.filled_dir, args.num_samples)


if __name__ == '__main__':
    main()

