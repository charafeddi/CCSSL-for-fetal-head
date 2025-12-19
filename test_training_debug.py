"""
Minimal test script to debug a single training batch.
Uses the same CLI as train_cc_ssl.py so flags stay in sync.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trainer import load_config_from_args, CCSSLTrainer
from train_cc_ssl import parse_args as training_parse_args


def main():
    args = training_parse_args()
    args.num_epochs = 1
    args.batch_size = getattr(args, "batch_size", 2)
    args.num_workers = min(getattr(args, "num_workers", 4), 2)
    args.debug_mode = True
    args.save_freq = max(1, getattr(args, "save_freq", 10))
    cfg = load_config_from_args(args)

    print("=" * 80)
    print("Single-Batch Training Debug Test")
    print("=" * 80)
    print(f"Labeled images: {cfg.labeled_image_dir}")
    print(f"Labeled masks: {cfg.labeled_mask_dir}")
    print(f"Unlabeled images: {cfg.unlabeled_image_dir}")
    print(f"Device override: {cfg.device or 'auto'}")
    print("=" * 80)

    print("\n[1/4] Initializing trainer...")
    trainer = CCSSLTrainer(cfg)
    trainer.current_epoch = 0
    
    # Fetch one batch from labeled loader
    print("\n[2/4] Fetching labeled batch...")
    try:
        labeled_images, labeled_masks = next(iter(trainer.train_loader))
        print(f"  ✓ Labeled batch shape: images={labeled_images.shape}, masks={labeled_masks.shape}")
    except StopIteration:
        print("  ✗ ERROR: No labeled batches available!")
        return
    
    # Fetch one batch from unlabeled loader if exists
    print("\n[3/4] Fetching unlabeled batch...")
    if trainer.unlabeled_loader:
        try:
            unlabeled_images = next(iter(trainer.unlabeled_loader))
            print(f"  ✓ Unlabeled batch shape: images={unlabeled_images.shape}")
        except StopIteration:
            print("  ⚠ Warning: No unlabeled batches available!")
            unlabeled_images = None
    else:
        print("  ⚠ Warning: No unlabeled loader available!")
        unlabeled_images = None
    
    # Run single training epoch with debug prints
    # The train_epoch() method will process all batches, but with debug_mode enabled,
    # it will print debug information for the first batch and periodically
    print("\n[4/4] Running training epoch with debug prints...")
    print("="*80)
    print("DEBUG OUTPUT (from train_epoch):")
    print("="*80)
    
    # Initialize validation losses (required for adaptive competitive learning)
    trainer.last_val_losses = {
        'teacher': float('inf'),
        'student_a': float('inf'),
        'student_b': float('inf'),
        'student_c': float('inf')
    }
    
    # Run one epoch - this will show all the debug prints we want
    trainer.train_epoch()
    
    print("\n" + "="*80)
    print("Debug test completed!")
    print("="*80)
    print("\nNote: This test ran one full epoch. To see debug prints for just the first batch,")
    print("      check the output above. Debug prints appear for batch_idx=0 and periodically.")


if __name__ == '__main__':
    main()

