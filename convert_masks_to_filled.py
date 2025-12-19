"""
Convert thin boundary masks to filled masks (Option A).

This script converts 1-pixel ellipse boundaries into filled regions,
making segmentation much easier to learn.

Usage:
    python convert_masks_to_filled.py --input_dir dataset/training/masks_raw --output_dir dataset/training/masks
    python convert_masks_to_filled.py --input_dir dataset/validation/masks_raw --output_dir dataset/validation/masks
    python convert_masks_to_filled.py --input_dir dataset/test/masks_raw --output_dir dataset/test/masks
"""

import cv2
import numpy as np
import os
import argparse
from pathlib import Path


def fill_mask(mask, method='contour'):
    """
    Convert thin boundary mask to filled mask.
    
    Args:
        mask: Binary mask (0-255) with thin boundaries
        method: 'morphology' (fast) or 'contour' (precise, recommended)
    
    Returns:
        Filled binary mask (0-255)
    """
    # Ensure binary
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    
    # Threshold to ensure binary
    _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    if method == 'morphology':
        # Fast method: morphological closing to fill gaps
        # Use larger kernel and more iterations for thin boundaries
        kernel = np.ones((7, 7), np.uint8)
        filled = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        # Fill holes inside using floodFill
        h, w = filled.shape
        mask_flood = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(filled.copy(), mask_flood, (0, 0), 255)
        filled = cv2.bitwise_not(mask_flood[1:-1, 1:-1])
        # Combine with original
        filled = cv2.bitwise_or(filled, mask_binary)
    else:
        # Precise method: find contours and fill (RECOMMENDED)
        # This works best for thin boundaries
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask_binary)
        if len(contours) > 0:
            # Fill all contours (in case there are multiple)
            cv2.drawContours(filled, contours, -1, 255, -1)
            # If multiple contours, also fill the largest one more aggressively
            if len(contours) > 1:
                largest_contour = max(contours, key=cv2.contourArea)
                cv2.drawContours(filled, [largest_contour], -1, 255, -1)
        else:
            # If no contours found, return original (might already be filled)
            filled = mask_binary
    
    return filled


def convert_directory(input_dir, output_dir, method='morphology', dry_run=False):
    """
    Convert all masks in a directory.
    
    Args:
        input_dir: Directory containing input masks
        output_dir: Directory to save filled masks
        method: 'morphology' or 'contour'
        dry_run: If True, only print what would be done
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"❌ Error: Input directory does not exist: {input_dir}")
        return
    
    # Find all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
    mask_files = [f for f in input_path.iterdir() 
                  if f.suffix.lower() in image_extensions]
    
    if len(mask_files) == 0:
        print(f"⚠️  Warning: No image files found in {input_dir}")
        return
    
    print(f"📁 Found {len(mask_files)} mask files in {input_dir}")
    
    if not dry_run:
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"📁 Output directory: {output_dir}")
    
    converted = 0
    failed = 0
    
    for mask_file in mask_files:
        try:
            mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"⚠️  Warning: Could not read {mask_file.name}")
                failed += 1
                continue
            
            # Check original mask stats
            original_fg_ratio = np.sum(mask > 127) / mask.size
            original_fg_pixels = np.sum(mask > 127)
            
            # Convert to filled
            filled_mask = fill_mask(mask, method=method)
            
            # Check if conversion actually filled something
            filled_fg_ratio = np.sum(filled_mask > 127) / filled_mask.size
            filled_fg_pixels = np.sum(filled_mask > 127)
            fg_increase = filled_fg_pixels - original_fg_pixels
            fg_increase_ratio = filled_fg_ratio / original_fg_ratio if original_fg_ratio > 0 else 0
            
            # Warn if mask appears already filled (FG ratio > 10%)
            if original_fg_ratio > 0.10:
                if not dry_run and converted == 0:
                    print(f"  ⚠️  WARNING: Mask {mask_file.name} has FG ratio {original_fg_ratio:.2%} - might already be filled!")
            
            if not dry_run:
                output_file = output_path / mask_file.name
                cv2.imwrite(str(output_file), filled_mask)
                converted += 1
                # Show stats for first few and every 50th
                if converted <= 3 or converted % 50 == 0:
                    print(f"  ✓ Converted {converted}/{len(mask_files)}: {mask_file.name}")
                    print(f"    FG: {original_fg_ratio:.2%} → {filled_fg_ratio:.2%} (+{fg_increase} pixels, {fg_increase_ratio:.1f}x)")
                elif converted % 10 == 0:
                    print(f"  ✓ Converted {converted}/{len(mask_files)}...")
            else:
                print(f"  Would convert: {mask_file.name}")
                print(f"    FG ratio: {original_fg_ratio:.4f} → {filled_fg_ratio:.4f} (+{fg_increase} pixels, {fg_increase_ratio:.1f}x)")
                converted += 1
                
        except Exception as e:
            print(f"❌ Error processing {mask_file.name}: {e}")
            failed += 1
    
    print(f"\n✅ Conversion complete!")
    print(f"   Converted: {converted}")
    print(f"   Failed: {failed}")
    if not dry_run:
        print(f"   Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert thin boundary masks to filled masks (Option A)"
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Input directory containing thin boundary masks'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for filled masks'
    )
    parser.add_argument(
        '--method',
        type=str,
        choices=['morphology', 'contour'],
        default='contour',  # Changed default to contour (more reliable)
        help='Filling method: morphology (fast) or contour (precise, recommended)'
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Dry run: show what would be converted without actually converting'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Mask Conversion: Thin Boundaries → Filled Masks (Option A)")
    print("=" * 60)
    print(f"Input:  {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Method: {args.method}")
    print("=" * 60)
    
    convert_directory(
        args.input_dir,
        args.output_dir,
        method=args.method,
        dry_run=args.dry_run
    )


if __name__ == '__main__':
    main()

