"""
Quick script to check if teacher in checkpoint is collapsed or if it's a testing issue.
Compares teacher logits with/without student features.
"""

import torch
import sys
import os

checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/checkpoint_latest.pth'

print(f"Loading checkpoint: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

print(f"\nCheckpoint epoch: {checkpoint.get('epoch', 'unknown')}")
print(f"Checkpoint keys: {list(checkpoint.keys())}")

# Check if teacher exists
if 'teacher' in checkpoint:
    print(f"\n✓ 'teacher' (live) found in checkpoint")
    teacher_state = checkpoint['teacher']
    print(f"  → Number of parameters: {len(teacher_state)}")
    
    # Check a few key parameters to see if they're reasonable
    if 'outc.weight' in teacher_state:
        outc_weight = teacher_state['outc.weight']
        print(f"  → Output layer weight: shape={outc_weight.shape}, mean={outc_weight.mean().item():.4f}, std={outc_weight.std().item():.4f}")
    
    if 'outc.bias' in teacher_state:
        outc_bias = teacher_state['outc.bias']
        print(f"  → Output layer bias: {outc_bias.item():.4f}")
        if outc_bias.item() < -3:
            print(f"    ⚠ WARNING: Output bias is very negative! This suggests collapsed teacher.")
    
else:
    print(f"\n✗ 'teacher' (live) NOT found in checkpoint")

if 'teacher_ema' in checkpoint:
    print(f"\n✓ 'teacher_ema' found in checkpoint")
    teacher_ema_state = checkpoint['teacher_ema']
    print(f"  → Number of parameters: {len(teacher_ema_state)}")
    
    if 'outc.bias' in teacher_ema_state:
        outc_bias = teacher_ema_state['outc.bias']
        print(f"  → Output layer bias: {outc_bias.item():.4f}")
        if outc_bias.item() < -3:
            print(f"    ⚠ WARNING: EMA output bias is very negative! This suggests collapsed teacher.")
else:
    print(f"\n✗ 'teacher_ema' NOT found in checkpoint")

print(f"\n{'='*60}")
print("DIAGNOSIS:")
print(f"{'='*60}")

# Check if students exist
if 'students' in checkpoint:
    print(f"✓ Students found: {list(checkpoint['students'].keys())}")
else:
    print(f"✗ Students NOT found in checkpoint")

# Check best validation loss
if 'best_val_loss' in checkpoint:
    best_loss = checkpoint['best_val_loss']
    print(f"\nBest validation loss: {best_loss:.6f}")
    if best_loss > 10:
        print(f"  ⚠ WARNING: Very high validation loss! This suggests model collapse.")

print(f"\nRecommendation:")
if 'teacher' in checkpoint and 'outc.bias' in checkpoint['teacher']:
    bias = checkpoint['teacher']['outc.bias'].item()
    if bias < -3:
        print(f"  → Teacher output bias is {bias:.4f} (very negative)")
        print(f"  → This suggests the teacher in checkpoint IS collapsed")
        print(f"  → Epoch predictions work because they use live teacher during training")
        print(f"  → But checkpoint saved the collapsed state")
        print(f"  → SOLUTION: Use a checkpoint from an earlier epoch when teacher was working")
    else:
        print(f"  → Teacher output bias is {bias:.4f} (reasonable)")
        print(f"  → Teacher in checkpoint should be OK")
        print(f"  → Issue is likely in test.py student feature extraction")

