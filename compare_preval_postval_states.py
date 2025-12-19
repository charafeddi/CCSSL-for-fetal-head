"""
Compare pre-validation vs post-validation teacher states in a checkpoint.
This helps diagnose why checkpoints might be collapsed.
"""

import torch
import sys
import os
from models.teacher import CrossAttentionTeacher

def compare_states(checkpoint_path, device='cuda'):
    """Compare pre-validation and post-validation teacher states."""
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if 'teacher' not in checkpoint:
        print("  ✗ No 'teacher' key in checkpoint")
        return
    
    if 'teacher_preval' not in checkpoint:
        print("  ✗ No 'teacher_preval' key in checkpoint (pre-validation state not saved)")
        print("  → This checkpoint was saved before the diagnostic feature was added")
        return
    
    print(f"  ✓ Found both 'teacher' (post-validation) and 'teacher_preval' (pre-validation) states")
    
    # Build teacher model
    teacher = CrossAttentionTeacher(
        in_channels=3,
        num_classes=1,
        base_channels=64,
        num_students=2,
        student_channels=64,
        proj_channels=64,
        num_heads=4,
        num_fusion_blocks=2,
        bilinear=False
    ).to(device)
    
    # Test pre-validation state
    print("\n" + "="*80)
    print("TESTING PRE-VALIDATION STATE (teacher_preval)")
    print("="*80)
    teacher.load_state_dict(checkpoint['teacher_preval'], strict=False)
    teacher.eval()
    
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        dummy_feats = [torch.randn(1, 64, 64, 64).to(device), torch.randn(1, 64, 16, 16).to(device)]
        out_preval = teacher(dummy_input, dummy_feats)
        
        logit_min_preval = out_preval.min().item()
        logit_max_preval = out_preval.max().item()
        logit_mean_preval = out_preval.mean().item()
        logit_std_preval = out_preval.std().item()
        
        is_collapsed_preval = logit_max_preval < 0 or logit_mean_preval < -3
        
        print(f"  Logit range: [{logit_min_preval:.2f}, {logit_max_preval:.2f}]")
        print(f"  Logit mean: {logit_mean_preval:.2f}, std: {logit_std_preval:.2f}")
        print(f"  Status: {'COLLAPSED' if is_collapsed_preval else 'WORKING ✓'}")
    
    # Test post-validation state
    print("\n" + "="*80)
    print("TESTING POST-VALIDATION STATE (teacher)")
    print("="*80)
    teacher.load_state_dict(checkpoint['teacher'], strict=False)
    teacher.eval()
    
    with torch.no_grad():
        out_postval = teacher(dummy_input, dummy_feats)
        
        logit_min_postval = out_postval.min().item()
        logit_max_postval = out_postval.max().item()
        logit_mean_postval = out_postval.mean().item()
        logit_std_postval = out_postval.std().item()
        
        is_collapsed_postval = logit_max_postval < 0 or logit_mean_postval < -3
        
        print(f"  Logit range: [{logit_min_postval:.2f}, {logit_max_postval:.2f}]")
        print(f"  Logit mean: {logit_mean_postval:.2f}, std: {logit_std_postval:.2f}")
        print(f"  Status: {'COLLAPSED' if is_collapsed_postval else 'WORKING ✓'}")
    
    # Compare parameter differences
    print("\n" + "="*80)
    print("PARAMETER DIFFERENCES (preval vs postval)")
    print("="*80)
    
    diff_count = 0
    max_diff = 0.0
    total_diff = 0.0
    changed_layers = []
    bn_stats_changed = []
    weight_changes = []
    
    for k in checkpoint['teacher_preval'].keys():
        if k in checkpoint['teacher']:
            if isinstance(checkpoint['teacher_preval'][k], torch.Tensor) and isinstance(checkpoint['teacher'][k], torch.Tensor):
                # Ensure both tensors are on the same device and have the same shape
                prev_tensor = checkpoint['teacher_preval'][k]
                post_tensor = checkpoint['teacher'][k]
                
                # Handle device mismatch
                if prev_tensor.device != post_tensor.device:
                    post_tensor = post_tensor.to(prev_tensor.device)
                
                # Handle shape mismatch (shouldn't happen, but be safe)
                if prev_tensor.shape != post_tensor.shape:
                    print(f"  ⚠️  Shape mismatch for {k}: {prev_tensor.shape} vs {post_tensor.shape}")
                    continue
                
                # Compute difference
                diff = (prev_tensor - post_tensor).abs()
                
                # Handle empty tensors
                if diff.numel() == 0:
                    continue
                
                # Handle integer tensors (e.g., num_batches_tracked)
                # Convert to float for mean calculation, or use sum/count for integers
                if diff.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.long):
                    # For integer tensors, compute mean as sum/count
                    max_diff_val = diff.max().item()
                    mean_diff_val = diff.sum().item() / diff.numel() if diff.numel() > 0 else 0.0
                else:
                    # For float tensors, use mean() directly
                    max_diff_val = diff.max().item()
                    mean_diff_val = diff.mean().item()
                
                if max_diff_val > 1e-6:
                    diff_count += 1
                    max_diff = max(max_diff, max_diff_val)
                    total_diff += mean_diff_val
                    
                    # Categorize changes
                    if 'running_mean' in k or 'running_var' in k or 'num_batches_tracked' in k:
                        bn_stats_changed.append((k, max_diff_val, mean_diff_val))
                    else:
                        weight_changes.append((k, max_diff_val, mean_diff_val))
                    
                    if len(changed_layers) < 10:
                        changed_layers.append((k, max_diff_val, mean_diff_val))
    
    print(f"  Parameters changed: {diff_count} / {len(checkpoint['teacher_preval'])}")
    print(f"  Max difference: {max_diff:.6f}")
    print(f"  Average difference: {total_diff / max(diff_count, 1):.6f}")
    
    # CRITICAL DIAGNOSIS: Categorize changes
    if bn_stats_changed:
        print(f"\n  ⚠️  BATCHNORM STATS CHANGED ({len(bn_stats_changed)} layers):")
        print(f"     → This indicates BatchNorm running stats mutated during validation")
        print(f"     → Fix: Freeze BatchNorm (track_running_stats=False)")
        for k, max_d, mean_d in bn_stats_changed[:5]:
            print(f"       {k[:60]:<60} max_diff: {max_d:.6f}")
    
    if weight_changes:
        print(f"\n  ⚠️  WEIGHT PARAMETERS CHANGED ({len(weight_changes)} layers):")
        print(f"     → This indicates in-place mutation bug")
        print(f"     → Fix: Search for .data, .mul_, .add_, .div_ in code")
        for k, max_d, mean_d in weight_changes[:5]:
            print(f"       {k[:60]:<60} max_diff: {max_d:.6f}")
    
    if changed_layers and not bn_stats_changed and not weight_changes:
        print(f"\n  Top {len(changed_layers)} changed layers:")
        for k, max_d, mean_d in changed_layers[:5]:
            print(f"    {k[:60]:<60} max_diff: {max_d:.6f}, mean_diff: {mean_d:.6f}")
    
    # Summary
    print("\n" + "="*80)
    print("DIAGNOSIS SUMMARY")
    print("="*80)
    
    if is_collapsed_preval and is_collapsed_postval:
        print("  → Both states are COLLAPSED")
        print("  → Teacher was collapsed BEFORE validation")
        print("  → Problem: Teacher collapsed during training, not during checkpoint saving")
    elif is_collapsed_preval and not is_collapsed_postval:
        print("  → Pre-validation state is COLLAPSED, post-validation is WORKING")
        print("  → This is IMPOSSIBLE - validation should not fix a collapsed teacher")
        print("  → Problem: State corruption or mode mismatch (train vs eval)")
    elif not is_collapsed_preval and is_collapsed_postval:
        print("  → Pre-validation state is WORKING, post-validation is COLLAPSED")
        print("  → Problem: Teacher collapsed DURING validation")
        print("  → Solution: Check validation code for in-place operations or state mutations")
    else:
        print("  → Both states are WORKING")
        if diff_count > 0:
            print(f"  → But {diff_count} parameters changed during validation")
            print("  → This is normal if validation updates BatchNorm running stats")
        else:
            print("  → States are identical (no changes during validation)")
    
    print("\n" + "="*80)

def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_preval_postval_states.py <checkpoint_path>")
        print("Example: python compare_preval_postval_states.py checkpoints/checkpoint_latest.pth")
        return
    
    checkpoint_path = sys.argv[1]
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    compare_states(checkpoint_path, device)

if __name__ == '__main__':
    main()

