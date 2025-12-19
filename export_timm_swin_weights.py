"""
Helper script to export timm pretrained SwinV2 weights for offline use.

Usage:
    python export_timm_swin_weights.py [--output_path OUTPUT_PATH]

This will download timm's pretrained swinv2_tiny_window8_256 weights and save them
as a local .pth file that can be used with --swin_pretrained_path.
"""

import torch
import timm
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description='Export timm SwinV2 pretrained weights')
    parser.add_argument('--output_path', type=str, 
                       default='swinv2_tiny_timm_pretrained.pth',
                       help='Output path for the checkpoint file (default: swinv2_tiny_timm_pretrained.pth)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Exporting timm SwinV2 Pretrained Weights")
    print("="*80)
    print(f"Model: swinv2_tiny_window8_256")
    print(f"Output: {args.output_path}")
    print("="*80)
    
    print("\n[1/3] Creating model with pretrained weights...")
    try:
        model = timm.create_model(
            'swinv2_tiny_window8_256',
            pretrained=True,
            features_only=True
        )
        print("✓ Model created successfully")
    except Exception as e:
        print(f"✗ ERROR: Could not create model: {e}")
        print("\nThis usually means:")
        print("  1. Internet connection is required to download pretrained weights")
        print("  2. timm package is not installed correctly")
        print("  3. The model name is incorrect")
        return
    
    print("\n[2/3] Extracting encoder weights (excluding head/classifier)...")
    state_dict = {}
    for k, v in model.state_dict().items():
        if not k.startswith('head') and not k.startswith('classifier'):
            state_dict[k] = v
    
    print(f"✓ Extracted {len(state_dict)} encoder parameters")
    
    print("\n[3/3] Saving checkpoint...")
    try:
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(args.output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        torch.save(state_dict, args.output_path)
        file_size = os.path.getsize(args.output_path) / (1024 * 1024)  # MB
        print(f"✓ Checkpoint saved to: {args.output_path}")
        print(f"✓ File size: {file_size:.2f} MB")
        
        print("\n" + "="*80)
        print("SUCCESS!")
        print("="*80)
        print(f"\nYou can now use this checkpoint with:")
        print(f"  --swin_pretrained_path {args.output_path}")
        print("\nExample:")
        print(f"  python train_cc_ssl.py --swin_pretrained_path {args.output_path} ...")
        print("="*80)
        
    except Exception as e:
        print(f"✗ ERROR: Could not save checkpoint: {e}")
        return


if __name__ == '__main__':
    main()

