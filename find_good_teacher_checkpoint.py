"""
Find a checkpoint where the teacher is NOT collapsed.
Tests teacher backbone logits to find working checkpoints.
"""

import torch
import os
import sys
import glob
from models.teacher import CrossAttentionTeacher

def test_teacher_backbone(checkpoint_path, device, teacher_base_channels=64, teacher_proj_channels=64, 
                          teacher_student_channels=64, teacher_cross_heads=4, teacher_num_fusion_blocks=2):
    """Test if teacher in checkpoint is collapsed. Tests both pre- and post-validation states if available."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        if 'teacher' not in checkpoint:
            return None, "No 'teacher' key in checkpoint"
        
        # Build teacher
        teacher = CrossAttentionTeacher(
            in_channels=3,
            num_classes=1,
            base_channels=teacher_base_channels,
            num_students=2,
            student_channels=teacher_student_channels,
            proj_channels=teacher_proj_channels,
            num_heads=teacher_cross_heads,
            num_fusion_blocks=teacher_num_fusion_blocks,
            bilinear=False
        ).to(device)
        
        # Test post-validation state (main teacher state)
        teacher.load_state_dict(checkpoint['teacher'], strict=False)
        teacher.eval()
        
        # Test with dummy input (no student features)
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 256, 256).to(device)
            dummy_output = teacher(dummy_input, student_features=None)
            
            if dummy_output is None:
                return None, "Teacher returned None"
            
            logit_min = dummy_output.min().item()
            logit_max = dummy_output.max().item()
            logit_mean = dummy_output.mean().item()
            
            # Check if collapsed
            is_collapsed = logit_max < 0 or logit_mean < -3
            
            # Test pre-validation state if available
            has_preval = 'teacher_preval' in checkpoint
            preval_collapsed = None
            if has_preval:
                teacher.load_state_dict(checkpoint['teacher_preval'], strict=False)
                teacher.eval()
                with torch.no_grad():
                    dummy_output_preval = teacher(dummy_input, student_features=None)
                    if dummy_output_preval is not None:
                        logit_mean_preval = dummy_output_preval.mean().item()
                        logit_max_preval = dummy_output_preval.max().item()
                        preval_collapsed = logit_max_preval < 0 or logit_mean_preval < -3
            
            epoch = checkpoint.get('epoch', 'unknown')
            best_val_loss = checkpoint.get('best_val_loss', 'unknown')
            
            return {
                'epoch': epoch,
                'best_val_loss': best_val_loss,
                'logit_min': logit_min,
                'logit_max': logit_max,
                'logit_mean': logit_mean,
                'is_collapsed': is_collapsed,
                'has_preval': has_preval,
                'preval_collapsed': preval_collapsed
            }, None
    except Exception as e:
        return None, str(e)

def main():
    checkpoint_dir = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Searching for working teacher checkpoints in: {checkpoint_dir}")
    print(f"Using device: {device}\n")
    
    # Find all checkpoints
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, '*.pth'))
    checkpoint_files.sort(key=os.path.getmtime, reverse=True)  # Most recent first
    
    if not checkpoint_files:
        print(f"No checkpoints found in {checkpoint_dir}")
        return
    
    print(f"Found {len(checkpoint_files)} checkpoints\n")
    print("="*80)
    print(f"{'Checkpoint':<50} {'Epoch':<8} {'Logit Range':<20} {'Status':<15} {'PreVal':<10}")
    print("="*80)
    
    working_checkpoints = []
    
    for ckpt_path in checkpoint_files:
        ckpt_name = os.path.basename(ckpt_path)
        result, error = test_teacher_backbone(ckpt_path, device)
        
        if error:
            print(f"{ckpt_name:<50} {'ERROR':<8} {error}")
            continue
        
        epoch = result['epoch']
        logit_range = f"[{result['logit_min']:.2f}, {result['logit_max']:.2f}]"
        status = "COLLAPSED" if result['is_collapsed'] else "WORKING ✓"
        
        # Pre-validation status
        if result.get('has_preval', False):
            preval_status = "COLLAPSED" if result.get('preval_collapsed', True) else "OK"
        else:
            preval_status = "N/A"
        
        print(f"{ckpt_name:<50} {epoch:<8} {logit_range:<20} {status:<15} {preval_status:<10}")
        
        if not result['is_collapsed']:
            working_checkpoints.append((ckpt_path, result))
    
    print("="*80)
    
    if working_checkpoints:
        print(f"\n✓ Found {len(working_checkpoints)} working checkpoints:")
        for ckpt_path, result in working_checkpoints:
            print(f"  → {os.path.basename(ckpt_path)} (epoch {result['epoch']}, mean logit: {result['logit_mean']:.2f})")
        print(f"\nRecommendation: Use {os.path.basename(working_checkpoints[0][0])}")
    else:
        print(f"\n✗ No working checkpoints found!")
        print(f"  → All checkpoints contain collapsed teachers")
        print(f"  → Check epoch_predictions/ folder to find which epoch had good Dice")
        print(f"  → Or re-train from scratch")

if __name__ == '__main__':
    main()

