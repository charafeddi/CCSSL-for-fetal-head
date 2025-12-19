"""
Test script for CC-SSL models
Tests all students and teacher, generates predictions and visualizations
"""

import torch
import argparse
import os
import sys
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import gc

from models import UNet, SwinUNet
from models.teacher import CrossAttentionTeacher
from data import FetalHeadDataset
from utils import SegmentationMetrics


def teacher_health_check(logits: torch.Tensor, clamp_val: float = 4.0):
    """
    Hard health gate for teacher logits (should be run on fusion outputs with student features).
    Criteria:
      - variance > 1e-4
      - p10 < p50 < p90
      - clamp occupancy < 0.3
      - not all-negative and not all-positive (require polarity mix)
      - positive fraction in [5%, 95%] to avoid all-BG/all-FG
    """
    if logits is None:
        return False, {"reason": "logits_none"}
    flat = logits.detach().float().view(-1)
    if flat.numel() == 0 or torch.isnan(flat).any():
        return False, {"reason": "logits_empty_or_nan"}
    var = float(flat.var(unbiased=False).item())
    p10, p50, p90 = torch.quantile(flat, torch.tensor([0.1, 0.5, 0.9], device=flat.device)).tolist()
    clamp_frac = float((flat.abs() >= (clamp_val - 1e-4)).float().mean().item())
    pos_frac = float((flat > 0).float().mean().item())
    # Require some positives and some negatives, and p99 above a small floor
    p99 = float(torch.quantile(flat, torch.tensor(0.99, device=flat.device)).item())
    p01 = float(torch.quantile(flat, torch.tensor(0.01, device=flat.device)).item())
    ok = (
        (var > 1e-4)
        and (p10 < p50 < p90)
        and (clamp_frac < 0.3)
        and (0.05 < pos_frac < 0.95)
        and (p99 > -0.5)  # avoid all-negative
        and (p01 < 0.5)   # avoid all-positive
    )
    info = {"var": var, "p10": p10, "p50": p50, "p90": p90, "p99": p99, "p01": p01, "clamp_frac": clamp_frac, "pos_frac": pos_frac}
    return bool(ok), info


def visualize_predictions(model, test_loader, device, save_dir, num_samples=10, model_name="model"):
    """
    Visualize predictions and save them
    
    Args:
        model: Model to test
        test_loader: Test data loader
        device: Device to run on
        save_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        model_name: Name of the model for saving
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    sample_count = 0
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc=f"Visualizing {model_name}"):
            if sample_count >= num_samples:
                break
                
            images = images.to(device)
            masks = masks.to(device)
            
            # Models output logits, convert to probabilities
            predictions_logits = model(images)
            predictions = torch.sigmoid(predictions_logits)
            
            for i in range(images.shape[0]):
                if sample_count >= num_samples:
                    break
                
                # Get tensors
                img = images[i].cpu()
                mask = masks[i].cpu()
                pred = predictions[i].cpu()
                
                # Convert image from RGB to grayscale for display
                if img.shape[0] == 3:
                    img_display = img.permute(1, 2, 0).numpy()
                    # Denormalize if normalized
                    if img_display.min() < 0:
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        img_display = img_display * std + mean
                    img_display = np.clip(img_display, 0, 1)
                    # Convert to grayscale
                    img_display = 0.299 * img_display[:, :, 0] + 0.587 * img_display[:, :, 1] + 0.114 * img_display[:, :, 2]
                else:
                    img_display = img.squeeze().numpy()
                
                # Convert mask and prediction to numpy
                mask_np = mask.squeeze().numpy()
                pred_np = (pred.squeeze().numpy() > 0.5).astype(np.float32)
                
                # Create visualization
                fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                
                # Original image
                axes[0].imshow(img_display, cmap='gray')
                axes[0].set_title('Input Image')
                axes[0].axis('off')
                
                # Ground truth mask
                axes[1].imshow(mask_np, cmap='gray')
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')
                
                # Prediction
                axes[2].imshow(pred_np, cmap='gray')
                axes[2].set_title('Prediction')
                axes[2].axis('off')
                
                # Overlay
                overlay = img_display.copy()
                overlay = np.stack([overlay, overlay, overlay], axis=-1)
                # Red for ground truth
                overlay[mask_np > 0.5, 0] = 1.0
                overlay[mask_np > 0.5, 1] = 0.0
                overlay[mask_np > 0.5, 2] = 0.0
                # Green for prediction
                overlay[pred_np > 0.5, 0] = 0.0
                overlay[pred_np > 0.5, 1] = 1.0
                overlay[pred_np > 0.5, 2] = 0.0
                # Yellow for intersection
                intersection = (mask_np > 0.5) & (pred_np > 0.5)
                overlay[intersection, 0] = 1.0
                overlay[intersection, 1] = 1.0
                overlay[intersection, 2] = 0.0
                
                axes[3].imshow(overlay)
                axes[3].set_title('Overlay (Red=GT, Green=Pred, Yellow=Intersection)')
                axes[3].axis('off')
                
                # Compute metrics
                metrics_calc = SegmentationMetrics(voxel_spacing=None)
                metrics = metrics_calc.compute_all_metrics(
                    pred.unsqueeze(0), 
                    mask.unsqueeze(0)
                )
                
                title = f'{model_name} - Dice: {metrics["dice"]:.4f}, IoU: {metrics["iou"]:.4f}'
                if not np.isnan(metrics['hd95']):
                    title += f', HD95: {metrics["hd95"]:.2f}'
                if not np.isnan(metrics['asd']):
                    title += f', ASD: {metrics["asd"]:.2f}'
                
                plt.suptitle(title, fontsize=12)
                plt.tight_layout()
                
                # Save
                save_path = os.path.join(save_dir, f'{model_name}_sample_{sample_count:03d}.png')
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                sample_count += 1


def extract_student_feature(student, images):
    """Extract decoder features from student model (similar to trainer)."""
    # Run forward pass to populate last_decoder_features
    _ = student(images)
    feat = getattr(student, "last_decoder_features", None)
    if feat is None:
        # Fallback: try to get features from the model's decoder
        # This is a workaround if last_decoder_features isn't set
        print(f"  ⚠ Warning: Student {student.__class__.__name__} has no last_decoder_features")
        return None
    return feat.detach()


def test_model_with_students(teacher, students, test_loader, device, model_name="teacher", threshold=0.25, temperature=1.0, morph_close=3):
    """
    Test teacher model with student features (like during training).
    
    Args:
        teacher: Teacher model
        students: Dict of student models {'A': student_a, 'B': student_b}
        test_loader: Test data loader
        device: Device to run on
        model_name: Name of the model
        threshold: Threshold for binary segmentation (default: 0.5)
        temperature: Temperature scaling for logits (default: 1.0, lower = more confident)
    
    Returns:
        dict: Dictionary with all metrics (Dice, IoU, HD95, ASD)
    """
    teacher.eval()
    for student in students.values():
        student.eval()
    
    # Store temperature for use in forward pass
    test_model_with_students._temperature = temperature
    
    metrics_calc = SegmentationMetrics(voxel_spacing=None, threshold=threshold)
    all_metrics = {
        'dice': [],
        'iou': [],
        'hd95': [],
        'asd': []
    }
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc=f"Testing {model_name}"):
            images = images.to(device)
            masks = masks.to(device)
            
            # CRITICAL: Extract student features EXACTLY like trainer does
            # Trainer does: 
            #   1. preds = {name: model(labeled_images) for name, model in self.students.items()}
            #   2. student_feats = {name: self._extract_student_feature(self.students[name]) for name in self.students}
            #   3. teacher_features = self._build_feature_list(student_feats)
            # 
            # We need to match this exactly:
            #   1. Run forward pass on students (populates last_decoder_features)
            #   2. Extract features
            #   3. Build feature list in correct order
            
            # Step 1: Run forward pass on students (this populates last_decoder_features)
            student_preds = {name: student(images) for name, student in students.items()}
            
            # Step 2: Extract features (trainer does: getattr(student, "last_decoder_features", None))
            student_feats = {}
            for name, student in students.items():
                feat = getattr(student, "last_decoder_features", None)
                if feat is None:
                    if not hasattr(test_model_with_students, '_warned_no_feat_' + name):
                        print(f"  ⚠ CRITICAL: Student {name} has no last_decoder_features after forward pass!")
                        print(f"  → This means student forward pass didn't set the feature attribute")
                        test_model_with_students.__dict__['_warned_no_feat_' + name] = True
                else:
                    feat = feat.detach()  # Trainer does: return feat.detach()
                student_feats[name] = feat
            
            # Step 3: Build feature list in correct order (trainer uses self.student_names = ['A', 'B'])
            feature_list = [student_feats.get('A'), student_feats.get('B')]
            
            # CRITICAL DEBUG: Verify features are being passed (only first batch)
            if not hasattr(test_model_with_students, '_debug_features_checked'):
                valid_count = sum(1 for f in feature_list if f is not None)
                print(f"\n[DEBUG] Student features verification:")
                print(f"  → Passing {valid_count}/{len(feature_list)} student features to teacher")
                for i, (name, feat) in enumerate(zip(['A', 'B'], feature_list)):
                    if feat is not None:
                        print(f"  → Feature {i} ({name}): shape={feat.shape}, mean={feat.mean().item():.4f}, std={feat.std().item():.4f}")
                    else:
                        print(f"  → Feature {i} ({name}): None (teacher will use backbone only)")
                if valid_count == 0:
                    print(f"  ⚠ CRITICAL: No student features! Teacher will collapse.")
                test_model_with_students._debug_features_checked = True
            
            # Debug: Check if features are valid
            valid_count = sum(1 for f in feature_list if f is not None)
            if valid_count == 0 and len(test_loader) > 0:
                # Only print once per test run
                if not hasattr(test_model_with_students, '_warned_no_features'):
                    print(f"  ⚠ Warning: No valid student features extracted! Teacher will use backbone only.")
                    test_model_with_students._warned_no_features = True
            
            # Teacher forward with student features
            predictions_logits = teacher(images, student_features=feature_list)
            
            # Clamp logits to match training-time stabilization
            predictions_logits = predictions_logits.clamp(-4.0, 4.0)
            
            # CRITICAL FIX: Apply temperature scaling if available from checkpoint
            # Temperature scaling: logits = logits / T (makes predictions more/less confident)
            if not hasattr(test_model_with_students, '_temperature_applied'):
                # Get temperature from checkpoint (set during training)
                test_model_with_students._temperature = getattr(test_model_with_students, '_temperature', 1.0)
                if test_model_with_students._temperature != 1.0:
                    print(f"\n[DEBUG] Applying temperature scaling: T={test_model_with_students._temperature:.3f}")
                test_model_with_students._temperature_applied = True
            
            # Apply temperature scaling
            if hasattr(test_model_with_students, '_temperature') and test_model_with_students._temperature != 1.0:
                predictions_logits = predictions_logits / test_model_with_students._temperature
            
            # CRITICAL DEBUG: Check logit statistics and diagnose (only first batch)
            if not hasattr(test_model_with_students, '_checked_logits'):
                logit_min = predictions_logits.min().item()
                logit_max = predictions_logits.max().item()
                logit_mean = predictions_logits.mean().item()
                logit_std = predictions_logits.std().item()
                print(f"\n[DEBUG] Teacher logits after forward pass:")
                print(f"  → min={logit_min:.3f}, max={logit_max:.3f}, mean={logit_mean:.3f}, std={logit_std:.3f}")
                # Enforce health on fusion logits (with student features); abort if unhealthy
                health_ok, health_info = teacher_health_check(predictions_logits, clamp_val=4.0)
                if not health_ok:
                    print(f"  ❌ Teacher health check failed on fusion logits: "
                          f"var={health_info.get('var', 0.0):.4e}, "
                          f"p10={health_info.get('p10', 0.0):.2f}, "
                          f"p50={health_info.get('p50', 0.0):.2f}, "
                          f"p90={health_info.get('p90', 0.0):.2f}, "
                          f"p99={health_info.get('p99', 0.0):.2f}, "
                          f"clamp={health_info.get('clamp_frac', 0.0):.3f}, "
                          f"pos_frac={health_info.get('pos_frac', 0.0):.3f}")
                    print(f"  → This checkpoint is invalid (collapsed) even with student features. Use an earlier healthy epoch.")
                    sys.exit(1)
                
                # Check if teacher received student features
                valid_feat_count = sum(1 for f in feature_list if f is not None)
                if valid_feat_count == 0:
                    print(f"  ⚠ CRITICAL: Teacher received NO student features!")
                    print(f"  → Teacher is using backbone only (no fusion)")
                    print(f"  → This causes collapse (all negative logits)")
                elif valid_feat_count < len(feature_list):
                    print(f"  ⚠ WARNING: Teacher received only {valid_feat_count}/{len(feature_list)} student features")
                    print(f"  → Partial fusion may cause poor performance")
                
                if logit_max < 0:
                    print(f"  ⚠ CRITICAL: All logits are negative! Sigmoid will give all zeros.")
                    print(f"  → Teacher is completely collapsed")
                elif logit_mean < -3:
                    print(f"  ⚠ WARNING: Mean logit very negative ({logit_mean:.3f})")
                    print(f"  → Teacher is biased toward background")
                    print(f"  → Even with positive max ({logit_max:.3f}), most pixels are background")
                elif logit_mean > 0 and logit_mean < 1.0:
                    print(f"  ⚠ WARNING: Mean logit positive but low ({logit_mean:.3f})")
                    print(f"  → Teacher is underconfident (sigmoid({logit_mean:.3f}) = {torch.sigmoid(torch.tensor(logit_mean)).item():.3f})")
                    print(f"  → Try lower threshold (e.g., 0.3-0.4) or temperature scaling")
                else:
                    print(f"  ✓ Logits look reasonable")
                test_model_with_students._checked_logits = True
            
            predictions = torch.sigmoid(predictions_logits)
            
            # Apply morphological smoothing if requested
            if morph_close > 0:
                try:
                    from skimage.morphology import closing, square
                    pred_np = predictions.cpu().numpy()
                    for i in range(pred_np.shape[0]):
                        for j in range(pred_np.shape[1]):
                            pred_bin = (pred_np[i, j] > threshold).astype(np.uint8)
                            pred_smooth = closing(pred_bin, square(morph_close))
                            predictions[i, j] = torch.from_numpy(pred_smooth.astype(np.float32)).to(predictions.device)
                except ImportError:
                    if not hasattr(test_model_with_students, '_warned_morph'):
                        print(f"  ⚠ Warning: skimage not available, skipping morphological smoothing")
                        test_model_with_students._warned_morph = True
            
            # Compute all metrics
            batch_metrics = metrics_calc.compute_all_metrics(predictions, masks)
            all_metrics['dice'].append(batch_metrics['dice'])
            all_metrics['iou'].append(batch_metrics['iou'])
            if not np.isnan(batch_metrics['hd95']):
                all_metrics['hd95'].append(batch_metrics['hd95'])
            if not np.isnan(batch_metrics['asd']):
                all_metrics['asd'].append(batch_metrics['asd'])
    
    return {
        'dice': np.mean(all_metrics['dice']),
        'iou': np.mean(all_metrics['iou']),
        'hd95': np.mean(all_metrics['hd95']) if all_metrics['hd95'] else float('nan'),
        'asd': np.mean(all_metrics['asd']) if all_metrics['asd'] else float('nan'),
        'model_name': model_name
    }


def visualize_predictions_with_students(teacher, students, test_loader, device, save_dir, num_samples=10, model_name="teacher", threshold=0.5, temperature=1.0):
    """Visualize teacher predictions with student features."""
    os.makedirs(save_dir, exist_ok=True)
    
    teacher.eval()
    for student in students.values():
        student.eval()
    
    sample_count = 0
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc=f"Visualizing {model_name}"):
            if sample_count >= num_samples:
                break
                
            images = images.to(device)
            masks = masks.to(device)
            
            # CRITICAL: Extract student features EXACTLY like trainer does
            # Step 1: Run forward pass on students (populates last_decoder_features)
            student_preds = {name: student(images) for name, student in students.items()}
            
            # Step 2: Extract features
            student_feats = {}
            for name, student in students.items():
                feat = getattr(student, "last_decoder_features", None)
                if feat is not None:
                    feat = feat.detach()
                student_feats[name] = feat
            
            # Step 3: Build feature list in correct order
            feature_list = [student_feats.get('A'), student_feats.get('B')]
            
            # Teacher forward with student features
            predictions_logits = teacher(images, student_features=feature_list)
            
            # Apply temperature scaling if provided
            if temperature != 1.0:
                predictions_logits = predictions_logits / temperature
            
            predictions = torch.sigmoid(predictions_logits)
            
            for i in range(images.shape[0]):
                if sample_count >= num_samples:
                    break
                
                # Get tensors (same as visualize_predictions)
                img = images[i].cpu()
                mask = masks[i].cpu()
                pred = predictions[i].cpu()
                
                # Convert image from RGB to grayscale for display
                if img.shape[0] == 3:
                    img_display = img.permute(1, 2, 0).numpy()
                    # Denormalize if normalized
                    if img_display.min() < 0:
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        img_display = img_display * std + mean
                    img_display = np.clip(img_display, 0, 1)
                    # Convert to grayscale
                    img_display = 0.299 * img_display[:, :, 0] + 0.587 * img_display[:, :, 1] + 0.114 * img_display[:, :, 2]
                else:
                    img_display = img.squeeze().numpy()
                
                # Convert mask and prediction to numpy
                mask_np = mask.squeeze().numpy()
                pred_probs = pred.squeeze().numpy()
                
                # CRITICAL FIX: Use the same threshold as metrics (not hardcoded 0.5)
                # This fixes visualization showing all black when teacher is underconfident
                pred_np = (pred_probs > threshold).astype(np.float32)
                
                # Create visualization (same as visualize_predictions)
                fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                
                # Original image
                axes[0].imshow(img_display, cmap='gray')
                axes[0].set_title('Input Image')
                axes[0].axis('off')
                
                # Ground truth mask
                axes[1].imshow(mask_np, cmap='gray')
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')
                
                # Prediction (use thresholded binary for consistency with metrics)
                axes[2].imshow(pred_np, cmap='gray')
                axes[2].set_title(f'Prediction (thresh={threshold:.2f})')
                axes[2].axis('off')
                
                # Overlay
                overlay = img_display.copy()
                overlay = np.stack([overlay, overlay, overlay], axis=-1)
                # Red for ground truth
                overlay[mask_np > 0.5, 0] = 1.0
                overlay[mask_np > 0.5, 1] = 0.0
                overlay[mask_np > 0.5, 2] = 0.0
                # Green for prediction (use thresholded)
                overlay[pred_np > 0.5, 0] = 0.0
                overlay[pred_np > 0.5, 1] = 1.0
                overlay[pred_np > 0.5, 2] = 0.0
                # Yellow for intersection
                intersection = (mask_np > 0.5) & (pred_np > 0.5)
                overlay[intersection, 0] = 1.0
                overlay[intersection, 1] = 1.0
                overlay[intersection, 2] = 0.0
                
                axes[3].imshow(overlay)
                axes[3].set_title('Overlay (Red=GT, Green=Pred, Yellow=Intersection)')
                axes[3].axis('off')
                
                # Compute metrics
                metrics_calc = SegmentationMetrics(voxel_spacing=None)
                metrics = metrics_calc.compute_all_metrics(
                    pred.unsqueeze(0), 
                    mask.unsqueeze(0)
                )
                
                title = f'{model_name} - Dice: {metrics["dice"]:.4f}, IoU: {metrics["iou"]:.4f}'
                if not np.isnan(metrics['hd95']):
                    title += f', HD95: {metrics["hd95"]:.2f}'
                if not np.isnan(metrics['asd']):
                    title += f', ASD: {metrics["asd"]:.2f}'
                
                plt.suptitle(title, fontsize=12)
                plt.tight_layout()
                
                # Save
                save_path = os.path.join(save_dir, f'{model_name}_sample_{sample_count:03d}.png')
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                sample_count += 1


def test_model(model, test_loader, device, model_name="model", threshold=0.5):
    """
    Test model and return comprehensive metrics
    
    Args:
        model: Model to test
        test_loader: Test data loader
        device: Device to run on
        model_name: Name of the model
        threshold: Threshold for binary segmentation (default: 0.5)
    
    Returns:
        dict: Dictionary with all metrics (Dice, IoU, HD95, ASD)
    """
    model.eval()
    
    metrics_calc = SegmentationMetrics(voxel_spacing=None, threshold=threshold)  # Use pixel units
    all_metrics = {
        'dice': [],
        'iou': [],
        'hd95': [],
        'asd': []
    }
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc=f"Testing {model_name}"):
            images = images.to(device)
            masks = masks.to(device)
            
            # Models output logits, convert to probabilities for metrics
            predictions_logits = model(images)
            predictions = torch.sigmoid(predictions_logits)
            
            # Compute all metrics (expects probabilities)
            batch_metrics = metrics_calc.compute_all_metrics(predictions, masks)
            all_metrics['dice'].append(batch_metrics['dice'])
            all_metrics['iou'].append(batch_metrics['iou'])
            if not np.isnan(batch_metrics['hd95']):
                all_metrics['hd95'].append(batch_metrics['hd95'])
            if not np.isnan(batch_metrics['asd']):
                all_metrics['asd'].append(batch_metrics['asd'])
    
    return {
        'dice': np.mean(all_metrics['dice']),
        'iou': np.mean(all_metrics['iou']),
        'hd95': np.mean(all_metrics['hd95']) if all_metrics['hd95'] else float('nan'),
        'asd': np.mean(all_metrics['asd']) if all_metrics['asd'] else float('nan'),
        'model_name': model_name
    }


def build_teacher_from_checkpoint(args, device, checkpoint):
    # Map teacher_variant to checkpoint key
    variant_map = {
        'live': 'teacher',  # Training state (pre-validation)
        'preval': 'teacher_preval',  # Pre-validation state
        'ema': 'teacher_ema',  # EMA state
        'postval': 'teacher'  # Post-validation state (default, same as 'teacher')
    }
    key = variant_map.get(args.teacher_variant, 'teacher')
    
    # Fallback: if requested key not found, try alternatives
    if key not in checkpoint:
        if args.teacher_variant == 'postval' and 'teacher' in checkpoint:
            key = 'teacher'  # Use default teacher (postval)
            print(f"  → Note: 'teacher_postval' not found, using 'teacher' (post-validation state)")
        elif args.teacher_variant == 'preval' and 'teacher_preval' not in checkpoint:
            if 'teacher' in checkpoint:
                key = 'teacher'  # Fallback to default
                print(f"  → Note: 'teacher_preval' not found, using 'teacher'")
            else:
                raise KeyError(f"Checkpoint does not contain '{variant_map[args.teacher_variant]}' or 'teacher' weights.")
        else:
            raise KeyError(f"Checkpoint does not contain '{key}' weights.")
    
    print(f"Loading {key} weights (variant: {args.teacher_variant})")
    
    teacher = CrossAttentionTeacher(
        in_channels=3,
        num_classes=1,
        base_channels=args.teacher_base_channels,
        num_students=2,
        student_channels=args.teacher_student_channels,
        proj_channels=args.teacher_proj_channels,
        num_heads=args.teacher_cross_heads,
        num_fusion_blocks=args.teacher_num_fusion_blocks,
        bilinear=False
    ).to(device)
    
    # Load with error reporting
    missing_keys, unexpected_keys = teacher.load_state_dict(checkpoint[key], strict=False)
    if missing_keys:
        print(f"  ⚠ Warning: Missing keys in teacher: {len(missing_keys)} keys")
        if len(missing_keys) <= 10:
            print(f"    Missing: {missing_keys}")
    if unexpected_keys:
        print(f"  ⚠ Warning: Unexpected keys in teacher: {len(unexpected_keys)} keys")
        if len(unexpected_keys) <= 10:
            print(f"    Unexpected: {unexpected_keys[:10]}")
    
    teacher.eval()
    
    # CRITICAL: Sanity check - test teacher with and without student features
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        
        # Test 1: Without student features (backbone only)
        dummy_output_no_feat = teacher(dummy_input, student_features=None)
        if dummy_output_no_feat is not None:
            logit_min = dummy_output_no_feat.min().item()
            logit_max = dummy_output_no_feat.max().item()
            logit_mean = dummy_output_no_feat.mean().item()
            print(f"  ✓ Teacher backbone test (no student features):")
            print(f"    → Output shape: {dummy_output_no_feat.shape}")
            print(f"    → Logit range: [{logit_min:.2f}, {logit_max:.2f}], mean={logit_mean:.2f}")
            
            # Backbone-only health is advisory; fusion health will be enforced later
            health_ok, health_info = teacher_health_check(dummy_output_no_feat, clamp_val=4.0)
            if not health_ok:
                print(f"    ⚠ Backbone-only health warning: "
                      f"var={health_info.get('var', 0.0):.4e}, "
                      f"p10={health_info.get('p10', 0.0):.2f}, "
                      f"p50={health_info.get('p50', 0.0):.2f}, "
                      f"p90={health_info.get('p90', 0.0):.2f}, "
                      f"p99={health_info.get('p99', 0.0):.2f}, "
                      f"clamp={health_info.get('clamp_frac', 0.0):.3f}, "
                      f"pos_frac={health_info.get('pos_frac', 0.0):.3f}")
                print(f"    → Proceeding to fusion check with student features (required for this teacher).")

            # CRITICAL: Check if teacher is collapsed
            if logit_max < 0:
                print(f"    ⚠ CRITICAL: All logits negative! Teacher in checkpoint IS COLLAPSED.")
                print(f"    → This checkpoint contains a broken teacher (all background predictions)")
                print(f"    → Even with student features, teacher will fail")
                print(f"    → SOLUTION: Use a checkpoint from an earlier epoch when teacher was working")
                print(f"    → Check epoch_predictions/ folder to find which epoch had good Dice")
            elif logit_mean < -3:
                print(f"    ⚠ WARNING: Mean logit very negative ({logit_mean:.2f})")
                print(f"    → Teacher is heavily biased toward background")
                print(f"    → May still work with student features, but performance will be poor")
        else:
            print(f"  ⚠ Warning: Teacher returned None output!")
    
    return teacher


def find_latest_checkpoint(checkpoint_dir='checkpoints'):
    """
    Find the latest checkpoint file in the checkpoint directory.
    Returns the path to checkpoint_latest.pth if it exists, otherwise None.
    """
    if not os.path.exists(checkpoint_dir):
        return None
    
    latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    if os.path.exists(latest_path):
        return latest_path
    
    # Fallback: find the most recently modified .pth file
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
    if not checkpoint_files:
        return None
    
    checkpoint_files.sort(key=lambda f: os.path.getmtime(os.path.join(checkpoint_dir, f)), reverse=True)
    return os.path.join(checkpoint_dir, checkpoint_files[0])


def list_available_checkpoints(checkpoint_dir='checkpoints'):
    """List all available checkpoint files."""
    if not os.path.exists(checkpoint_dir):
        return []
    
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
    checkpoint_files.sort(key=lambda f: os.path.getmtime(os.path.join(checkpoint_dir, f)), reverse=True)
    return checkpoint_files


def suggest_test_directories():
    """Suggest common test directory paths."""
    common_paths = [
        'dataset/test/images',
        'dataset/test/masks',
        'dataset-10-90/test/images',
        'dataset-10-90/test/masks',
        'dataset/testing/images',
        'dataset/testing/masks',
    ]
    
    suggestions = []
    for path in common_paths:
        if os.path.exists(path):
            suggestions.append(path)
    
    return suggestions


def main():
    # Use conflict_handler='resolve' to avoid argparse duplicate-option errors
    parser = argparse.ArgumentParser(description='Test CC-SSL Models', conflict_handler='resolve')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint (e.g., checkpoints/checkpoint_best.pth). If not specified, will use latest checkpoint.')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                       help='Directory containing checkpoints (default: checkpoints)')
    parser.add_argument('--test_image_dir', type=str, required=True, help='Test images directory')
    parser.add_argument('--test_mask_dir', type=str, required=True, help='Test masks directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--img_size', type=int, nargs='+', default=[256, 256], 
                       help='Image size [height, width] (default: [256, 256])')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--save_dir', type=str, default='test_results', help='Directory to save results')
    parser.add_argument('--num_visualizations', type=int, default=10, help='Number of samples to visualize')
    parser.add_argument('--test_all', action='store_true', help='Test all models (students + teacher)')
    parser.add_argument('--swin_pretrained', action='store_true', 
                       help='Use pretrained weights for Swin-UNet')
    parser.add_argument('--swin_pretrained_path', type=str, default=None,
                       help='Path to local pretrained weights for Swin-UNet')
    parser.add_argument('--teacher_base_channels', type=int, default=64)
    parser.add_argument('--teacher_proj_channels', type=int, default=64)
    parser.add_argument('--teacher_student_channels', type=int, default=64)
    parser.add_argument('--teacher_cross_heads', type=int, default=4)
    parser.add_argument('--teacher_num_fusion_blocks', type=int, default=2)
    parser.add_argument('--threshold', type=float, default=0.25,
                       help='Threshold for binary segmentation (default: 0.25, tuned for underconfident logits).')
    parser.add_argument('--apply_calib', action='store_true',
                       help='Apply calibration (temperature + bias) from checkpoint if available')
    parser.add_argument('--morph_close', type=int, default=3,
                       help='Apply morphological closing with kernel size N (default: 3) to smooth edges.')
    parser.add_argument('--teacher_variant', type=str, default='postval', choices=['live', 'preval', 'ema', 'postval'],
                       help='Teacher variant to load: live (training), preval (pre-validation), ema (EMA), postval (post-validation, default)')
    
    args = parser.parse_args()
    
    # Convert img_size to tuple
    if isinstance(args.img_size, list):
        if len(args.img_size) == 1:
            args.img_size = (args.img_size[0], args.img_size[0])
        else:
            args.img_size = tuple(args.img_size)
    elif isinstance(args.img_size, int):
        args.img_size = (args.img_size, args.img_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # CRITICAL: Clear caches before loading models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print("  → Cleared CUDA cache and Python garbage")
    
    # Validate test directories exist
    if not os.path.exists(args.test_image_dir):
        print(f"Error: Test image directory not found: {args.test_image_dir}")
        print(f"\nPlease provide a valid test image directory.")
        suggestions = suggest_test_directories()
        if suggestions:
            print(f"\nFound these potential test directories:")
            for path in suggestions:
                print(f"  - {path}")
        else:
            print(f"\nCommon paths to check:")
            print(f"  - dataset/test/images")
            print(f"  - dataset-10-90/test/images")
            print(f"  - dataset/testing/images")
        print(f"\nUsage: --test_image_dir <path_to_test_images>")
        sys.exit(1)
    
    if not os.path.exists(args.test_mask_dir):
        print(f"Error: Test mask directory not found: {args.test_mask_dir}")
        print(f"\nPlease provide a valid test mask directory.")
        suggestions = suggest_test_directories()
        if suggestions:
            print(f"\nFound these potential test directories:")
            for path in suggestions:
                print(f"  - {path}")
        else:
            print(f"\nCommon paths to check:")
            print(f"  - dataset/test/masks")
            print(f"  - dataset-10-90/test/masks")
            print(f"  - dataset/testing/masks")
        print(f"\nUsage: --test_mask_dir <path_to_test_masks>")
        sys.exit(1)
    
    # Check if directories have files
    image_files = [f for f in os.listdir(args.test_image_dir) if f.endswith('.png')]
    if not image_files:
        print(f"Warning: No .png files found in {args.test_image_dir}")
        print(f"Please ensure your test images are in PNG format.")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Create test dataset
    try:
        test_dataset = FetalHeadDataset(
            image_dir=args.test_image_dir,
            mask_dir=args.test_mask_dir,
            transform=FetalHeadDataset.get_transforms(is_training=False, img_size=args.img_size),
            is_labeled=True
        )
        
        if len(test_dataset) == 0:
            print(f"Error: No valid image-mask pairs found in test directories.")
            print(f"Image directory: {args.test_image_dir} ({len(image_files)} PNG files found)")
            print(f"Mask directory: {args.test_mask_dir}")
            print(f"\nPlease ensure:")
            print(f"  1. Images and masks have matching filenames")
            print(f"  2. Masks exist for each image (or have '_Annotation' suffix)")
            sys.exit(1)
        
        print(f"Loaded {len(test_dataset)} test samples")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error creating test dataset: {e}")
        sys.exit(1)
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Resolve checkpoint path
    if args.checkpoint is None:
        # Try to find latest checkpoint automatically
        latest_checkpoint = find_latest_checkpoint(args.checkpoint_dir)
        if latest_checkpoint:
            args.checkpoint = latest_checkpoint
            print(f"Auto-detected latest checkpoint: {args.checkpoint}")
        else:
            print(f"Error: No checkpoint specified and none found in {args.checkpoint_dir}/")
            print(f"Available checkpoints:")
            available = list_available_checkpoints(args.checkpoint_dir)
            if available:
                for f in available:
                    print(f"  - {args.checkpoint_dir}/{f}")
            else:
                print(f"  (none found)")
            print(f"\nUsage: python test.py --checkpoint <path_to_checkpoint> --test_image_dir <dir> --test_mask_dir <dir>")
            sys.exit(1)
    
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        print(f"\nAvailable checkpoints in {args.checkpoint_dir}/ directory:")
        available = list_available_checkpoints(args.checkpoint_dir)
        if available:
            for f in available:
                full_path = os.path.join(args.checkpoint_dir, f)
                mtime = os.path.getmtime(full_path)
                mtime_str = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
                print(f"  - {args.checkpoint_dir}/{f} (modified: {mtime_str})")
        else:
            print(f"  (none found)")
        sys.exit(1)
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    # weights_only=False needed for PyTorch 2.6+ (checkpoint contains numpy objects)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Auto-detect best threshold/temperature from checkpoint if available
    checkpoint_best_threshold = checkpoint.get('best_threshold', None)
    checkpoint_best_temp = checkpoint.get('best_temperature', 1.0)  # Default: no scaling
    
    if checkpoint_best_threshold is not None and args.threshold == 0.5:
        print(f"  → Found best threshold in checkpoint: {checkpoint_best_threshold:.3f}")
        print(f"  → Using checkpoint threshold instead of default 0.5")
        args.threshold = checkpoint_best_threshold
    
    if checkpoint_best_temp != 1.0:
        print(f"  → Found best temperature in checkpoint: {checkpoint_best_temp:.3f}")
        print(f"  → Applying temperature scaling to logits")
    
    # Clear cache after loading checkpoint
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    gc.collect()
    
    # Display checkpoint info
    if 'epoch' in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    if 'best_val_loss' in checkpoint:
        print(f"Best validation loss: {checkpoint['best_val_loss']:.6f}")
    
    results = {}
    
    if args.test_all:
        # Test all models
        # Check for local pretrained weights
        swin_pretrained_path = getattr(args, 'swin_pretrained_path', None)
        swin_pretrained = getattr(args, 'swin_pretrained', False)
        teacher_model = build_teacher_from_checkpoint(args, device, checkpoint)
        
        # Build students first (needed for teacher inference)
        student_a = UNet(n_channels=3, n_classes=1).to(device)
        student_b = SwinUNet(in_channels=3, num_classes=1, 
                             pretrained=swin_pretrained,
                             pretrained_path=swin_pretrained_path).to(device)
        
        # Load student weights
        state_dict_a = checkpoint['students']['A']
        missing_keys_a, unexpected_keys_a = student_a.load_state_dict(state_dict_a, strict=False)
        if missing_keys_a:
            print(f"  ⚠ Warning Student_A: Missing keys: {missing_keys_a[:5]}..." if len(missing_keys_a) > 5 else f"  ⚠ Warning Student_A: Missing keys: {missing_keys_a}")
        
        state_dict_b = checkpoint['students']['B']
        if 'patch_embed_proj.weight' in state_dict_b and student_b.patch_embed_proj is None:
            state_dict_b = {k: v for k, v in state_dict_b.items() if not k.startswith('patch_embed_proj')}
            print(f"  Note: Removed patch_embed_proj from Student_B checkpoint")
        missing_keys_b, unexpected_keys_b = student_b.load_state_dict(state_dict_b, strict=False)
        if missing_keys_b:
            print(f"  ⚠ Warning Student_B: Missing keys: {missing_keys_b[:5]}..." if len(missing_keys_b) > 5 else f"  ⚠ Warning Student_B: Missing keys: {missing_keys_b}")
        
        students = {'A': student_a, 'B': student_b}
        
        models_to_test = {
            'Student_A': (student_a, 'A'),
            'Student_B': (student_b, 'B'),
            'Teacher': (teacher_model, None)
        }
        
        for model_name, (model, key) in models_to_test.items():
            print(f"\n{'='*60}")
            print(f"Testing {model_name}")
            print(f"{'='*60}")
            
            # Test
            if model_name == 'Teacher':
                # Teacher needs student features during inference (like during training)
                metrics = test_model_with_students(
                    model, students, test_loader, device, model_name,
                    threshold=args.threshold, temperature=checkpoint_best_temp, morph_close=args.morph_close
                )
            else:
                metrics = test_model(model, test_loader, device, model_name, threshold=args.threshold)
            results[model_name] = metrics
            
            # Visualize
            vis_dir = os.path.join(args.save_dir, f'{model_name}_visualizations')
            if model_name == 'Teacher':
                visualize_predictions_with_students(model, students, test_loader, device, vis_dir, 
                                                   args.num_visualizations, model_name, threshold=args.threshold, temperature=checkpoint_best_temp)
            else:
                visualize_predictions(model, test_loader, device, vis_dir, 
                                   args.num_visualizations, model_name)
            
            print(f"{model_name} - Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}", end='')
            if 'hd95' in metrics and not np.isnan(metrics['hd95']):
                print(f", HD95: {metrics['hd95']:.4f}", end='')
            if 'asd' in metrics and not np.isnan(metrics['asd']):
                print(f", ASD: {metrics['asd']:.4f}", end='')
            print()
    else:
        # Test only teacher - need to build students for feature extraction
        teacher = build_teacher_from_checkpoint(args, device, checkpoint)
        
        # Build students for feature extraction
        swin_pretrained_path = getattr(args, 'swin_pretrained_path', None)
        swin_pretrained = getattr(args, 'swin_pretrained', False)
        student_a = UNet(n_channels=3, n_classes=1).to(device)
        student_b = SwinUNet(in_channels=3, num_classes=1, 
                             pretrained=swin_pretrained,
                             pretrained_path=swin_pretrained_path).to(device)
        
        # Load student weights
        state_dict_a = checkpoint['students']['A']
        student_a.load_state_dict(state_dict_a, strict=False)
        state_dict_b = checkpoint['students']['B']
        if 'patch_embed_proj.weight' in state_dict_b and student_b.patch_embed_proj is None:
            state_dict_b = {k: v for k, v in state_dict_b.items() if not k.startswith('patch_embed_proj')}
        student_b.load_state_dict(state_dict_b, strict=False)
        
        students = {'A': student_a, 'B': student_b}
        
        print(f"\n{'='*60}")
        print(f"Testing Teacher (with student features)")
        print(f"{'='*60}")
        
        metrics = test_model_with_students(
            teacher, students, test_loader, device, "Teacher",
            threshold=args.threshold, temperature=checkpoint_best_temp, morph_close=args.morph_close
        )
        results['Teacher'] = metrics
        
        vis_dir = os.path.join(args.save_dir, 'Teacher_visualizations')
        visualize_predictions_with_students(teacher, students, test_loader, device, vis_dir, 
                                           args.num_visualizations, "Teacher", threshold=args.threshold, temperature=checkpoint_best_temp)
        
        print(f"Teacher - Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}", end='')
        if 'hd95' in metrics and not np.isnan(metrics['hd95']):
            print(f", HD95: {metrics['hd95']:.4f}", end='')
        if 'asd' in metrics and not np.isnan(metrics['asd']):
            print(f", ASD: {metrics['asd']:.4f}", end='')
        print()
    
    # Save results summary
    results_file = os.path.join(args.save_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("Test Results Summary\n")
        f.write("="*60 + "\n\n")
        for model_name, metrics in results.items():
            f.write(f"{model_name}:\n")
            f.write(f"  Dice Coefficient: {metrics['dice']:.4f}\n")
            f.write(f"  IoU: {metrics['iou']:.4f}\n")
            if 'hd95' in metrics and not np.isnan(metrics['hd95']):
                f.write(f"  HD95: {metrics['hd95']:.4f}\n")
            if 'asd' in metrics and not np.isnan(metrics['asd']):
                f.write(f"  ASD: {metrics['asd']:.4f}\n")
            f.write("\n")
    
    print(f"\nResults saved to {args.save_dir}")
    print(f"Visualizations saved to {os.path.join(args.save_dir, '*_visualizations')}")


if __name__ == '__main__':
    main()

