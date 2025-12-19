"""
Quick Diagnosis: Boundary Issues vs Global Segmentation
Investigates why Dice is high (0.96) but quality is low, and logit stats are weird.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import sys
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2
from scipy import ndimage

from models import UNet, SwinUNet
from models.teacher import CrossAttentionTeacher
from data import FetalHeadDataset
from utils import SegmentationMetrics


def extract_student_feature(student, images):
    """Extract decoder features from student model."""
    _ = student(images)
    feat = getattr(student, "last_decoder_features", None)
    if feat is None:
        return None
    return feat.detach()


def compute_boundary_mask(mask, dilation=3):
    """Extract boundary pixels from mask."""
    mask_binary = (mask > 0.5).astype(np.uint8)
    dilated = cv2.dilate(mask_binary, np.ones((dilation, dilation), np.uint8), iterations=1)
    eroded = cv2.erode(mask_binary, np.ones((dilation, dilation), np.uint8), iterations=1)
    boundary = dilated - eroded
    return boundary > 0


def analyze_logit_calibration(logits, probs, masks, save_dir, sample_idx=0):
    """Analyze logit-to-probability calibration and thresholding effects."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Get first sample
    logits_sample = logits[sample_idx].cpu().numpy()
    probs_sample = probs[sample_idx].cpu().numpy()
    mask_sample = masks[sample_idx].cpu().numpy()
    
    # Flatten for analysis
    logits_flat = logits_sample.flatten()
    probs_flat = probs_sample.flatten()
    mask_flat = mask_sample.flatten()
    
    # Separate foreground and background
    fg_mask = mask_flat > 0.5
    bg_mask = ~fg_mask
    
    # Statistics
    print("\n" + "="*60)
    print("LOGIT & PROBABILITY ANALYSIS")
    print("="*60)
    print(f"Logit stats (all pixels):")
    print(f"  min={logits_flat.min():.3f}, max={logits_flat.max():.3f}")
    print(f"  mean={logits_flat.mean():.3f}, std={logits_flat.std():.3f}")
    print(f"  median={np.median(logits_flat):.3f}")
    print(f"  p1={np.percentile(logits_flat, 1):.3f}, p99={np.percentile(logits_flat, 99):.3f}")
    
    print(f"\nLogit stats (foreground pixels, n={fg_mask.sum()}):")
    if fg_mask.sum() > 0:
        fg_logits = logits_flat[fg_mask]
        print(f"  min={fg_logits.min():.3f}, max={fg_logits.max():.3f}")
        print(f"  mean={fg_logits.mean():.3f}, std={fg_logits.std():.3f}")
        print(f"  median={np.median(fg_logits):.3f}")
        print(f"  p1={np.percentile(fg_logits, 1):.3f}, p99={np.percentile(fg_logits, 99):.3f}")
    
    print(f"\nLogit stats (background pixels, n={bg_mask.sum()}):")
    if bg_mask.sum() > 0:
        bg_logits = logits_flat[bg_mask]
        print(f"  min={bg_logits.min():.3f}, max={bg_logits.max():.3f}")
        print(f"  mean={bg_logits.mean():.3f}, std={bg_logits.std():.3f}")
        print(f"  median={np.median(bg_logits):.3f}")
        print(f"  p1={np.percentile(bg_logits, 1):.3f}, p99={np.percentile(bg_logits, 99):.3f}")
    
    print(f"\nProbability stats (all pixels):")
    print(f"  min={probs_flat.min():.4f}, max={probs_flat.max():.4f}")
    print(f"  mean={probs_flat.mean():.4f}, std={probs_flat.std():.4f}")
    print(f"  median={np.median(probs_flat):.4f}")
    
    print(f"\nProbability stats (foreground pixels):")
    if fg_mask.sum() > 0:
        fg_probs = probs_flat[fg_mask]
        print(f"  min={fg_probs.min():.4f}, max={fg_probs.max():.4f}")
        print(f"  mean={fg_probs.mean():.4f}, std={fg_probs.std():.4f}")
        print(f"  median={np.median(fg_probs):.4f}")
        print(f"  % > 0.5: {(fg_probs > 0.5).sum() / len(fg_probs) * 100:.1f}%")
        print(f"  % > 0.7: {(fg_probs > 0.7).sum() / len(fg_probs) * 100:.1f}%")
        print(f"  % > 0.9: {(fg_probs > 0.9).sum() / len(fg_probs) * 100:.1f}%")
    
    print(f"\nProbability stats (background pixels):")
    if bg_mask.sum() > 0:
        bg_probs = probs_flat[bg_mask]
        print(f"  min={bg_probs.min():.4f}, max={bg_probs.max():.4f}")
        print(f"  mean={bg_probs.mean():.4f}, std={bg_probs.std():.4f}")
        print(f"  median={np.median(bg_probs):.4f}")
        print(f"  % < 0.5: {(bg_probs < 0.5).sum() / len(bg_probs) * 100:.1f}%")
        print(f"  % < 0.3: {(bg_probs < 0.3).sum() / len(bg_probs) * 100:.1f}%")
        print(f"  % < 0.1: {(bg_probs < 0.1).sum() / len(bg_probs) * 100:.1f}%")
    
    # Calibration analysis
    print(f"\n" + "="*60)
    print("CALIBRATION ANALYSIS")
    print("="*60)
    
    # Check if probabilities are well-calibrated
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    print(f"\nThreshold analysis:")
    for thresh in thresholds:
        pred_binary = probs_flat > thresh
        tp = ((pred_binary) & (mask_flat > 0.5)).sum()
        fp = ((pred_binary) & (mask_flat <= 0.5)).sum()
        fn = ((~pred_binary) & (mask_flat > 0.5)).sum()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        print(f"  Threshold {thresh:.1f}: Dice={dice:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Row 1: Spatial views
    axes[0, 0].imshow(mask_sample.squeeze(), cmap='gray')
    axes[0, 0].set_title('Ground Truth Mask')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(probs_sample.squeeze(), cmap='hot', vmin=0, vmax=1)
    axes[0, 1].set_title('Probability Map')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow((probs_sample > 0.5).astype(float).squeeze(), cmap='gray')
    axes[0, 2].set_title('Thresholded (0.5)')
    axes[0, 2].axis('off')
    
    diff = np.abs(probs_sample.squeeze() - mask_sample.squeeze())
    axes[0, 3].imshow(diff, cmap='hot')
    axes[0, 3].set_title('|Prob - GT| Error')
    axes[0, 3].axis('off')
    
    # Row 2: Histograms and distributions
    axes[1, 0].hist(logits_flat[bg_mask], bins=50, alpha=0.5, label='Background', density=True)
    if fg_mask.sum() > 0:
        axes[1, 0].hist(logits_flat[fg_mask], bins=50, alpha=0.5, label='Foreground', density=True)
    axes[1, 0].set_xlabel('Logits')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title('Logit Distribution')
    axes[1, 0].legend()
    axes[1, 0].axvline(0, color='red', linestyle='--', alpha=0.5)
    
    axes[1, 1].hist(probs_flat[bg_mask], bins=50, alpha=0.5, label='Background', density=True, range=(0, 1))
    if fg_mask.sum() > 0:
        axes[1, 1].hist(probs_flat[fg_mask], bins=50, alpha=0.5, label='Foreground', density=True, range=(0, 1))
    axes[1, 1].set_xlabel('Probabilities')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Probability Distribution')
    axes[1, 1].legend()
    axes[1, 1].axvline(0.5, color='red', linestyle='--', alpha=0.5)
    
    # Logit vs Probability scatter
    sample_indices = np.random.choice(len(logits_flat), min(10000, len(logits_flat)), replace=False)
    axes[1, 2].scatter(logits_flat[sample_indices], probs_flat[sample_indices], 
                       alpha=0.1, s=1, c=mask_flat[sample_indices], cmap='coolwarm')
    axes[1, 2].set_xlabel('Logits')
    axes[1, 2].set_ylabel('Probabilities (sigmoid)')
    axes[1, 2].set_title('Logit → Probability Mapping')
    axes[1, 2].axvline(0, color='red', linestyle='--', alpha=0.5)
    axes[1, 2].axhline(0.5, color='red', linestyle='--', alpha=0.5)
    
    # ROC-like: probability distribution by class
    if fg_mask.sum() > 0 and bg_mask.sum() > 0:
        axes[1, 3].hist(probs_flat[bg_mask], bins=50, alpha=0.5, label='Background', 
                       density=True, range=(0, 1), color='blue')
        axes[1, 3].hist(probs_flat[fg_mask], bins=50, alpha=0.5, label='Foreground', 
                       density=True, range=(0, 1), color='red')
        axes[1, 3].set_xlabel('Probability')
        axes[1, 3].set_ylabel('Density')
        axes[1, 3].set_title('Class Separation')
        axes[1, 3].legend()
        axes[1, 3].axvline(0.5, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'logit_calibration_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {
        'logit_mean': logits_flat.mean(),
        'logit_median': np.median(logits_flat),
        'logit_std': logits_flat.std(),
        'prob_mean': probs_flat.mean(),
        'prob_median': np.median(probs_flat),
        'fg_prob_mean': fg_probs.mean() if fg_mask.sum() > 0 else 0,
        'bg_prob_mean': bg_probs.mean() if bg_mask.sum() > 0 else 0,
    }


def analyze_boundary_regions(logits, probs, masks, save_dir, sample_idx=0, boundary_dilation=3):
    """Analyze what's happening specifically at boundary regions."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Get first sample
    logits_sample = logits[sample_idx].cpu().numpy().squeeze()
    probs_sample = probs[sample_idx].cpu().numpy().squeeze()
    mask_sample = masks[sample_idx].cpu().numpy().squeeze()
    
    # Extract boundary regions
    gt_boundary = compute_boundary_mask(mask_sample, dilation=boundary_dilation)
    
    # Get boundary pixels
    boundary_logits = logits_sample[gt_boundary]
    boundary_probs = probs_sample[gt_boundary]
    boundary_mask = mask_sample[gt_boundary]
    
    # Get interior (foreground away from boundary)
    interior_mask = (mask_sample > 0.5) & (~gt_boundary)
    if interior_mask.sum() > 0:
        interior_logits = logits_sample[interior_mask]
        interior_probs = probs_sample[interior_mask]
    else:
        interior_logits = np.array([])
        interior_probs = np.array([])
    
    # Get exterior (background away from boundary)
    exterior_mask = (mask_sample <= 0.5) & (~gt_boundary)
    if exterior_mask.sum() > 0:
        exterior_logits = logits_sample[exterior_mask]
        exterior_probs = probs_sample[exterior_mask]
    else:
        exterior_logits = np.array([])
        exterior_probs = np.array([])
    
    print("\n" + "="*60)
    print("BOUNDARY REGION ANALYSIS")
    print("="*60)
    print(f"Boundary pixels: {gt_boundary.sum()}")
    print(f"Interior pixels: {interior_mask.sum() if interior_mask.sum() > 0 else 0}")
    print(f"Exterior pixels: {exterior_mask.sum() if exterior_mask.sum() > 0 else 0}")
    
    print(f"\nBoundary logits:")
    if len(boundary_logits) > 0:
        print(f"  mean={boundary_logits.mean():.3f}, std={boundary_logits.std():.3f}")
        print(f"  median={np.median(boundary_logits):.3f}")
        print(f"  min={boundary_logits.min():.3f}, max={boundary_logits.max():.3f}")
    
    print(f"\nBoundary probabilities:")
    if len(boundary_probs) > 0:
        print(f"  mean={boundary_probs.mean():.4f}, std={boundary_probs.std():.4f}")
        print(f"  median={np.median(boundary_probs):.4f}")
        print(f"  % > 0.5: {(boundary_probs > 0.5).sum() / len(boundary_probs) * 100:.1f}%")
        print(f"  % > 0.7: {(boundary_probs > 0.7).sum() / len(boundary_probs) * 100:.1f}%")
    
    if len(interior_logits) > 0:
        print(f"\nInterior (FG away from boundary) logits:")
        print(f"  mean={interior_logits.mean():.3f}, std={interior_logits.std():.3f}")
        print(f"  median={np.median(interior_logits):.3f}")
    
    if len(exterior_logits) > 0:
        print(f"\nExterior (BG away from boundary) logits:")
        print(f"  mean={exterior_logits.mean():.3f}, std={exterior_logits.std():.3f}")
        print(f"  median={np.median(exterior_logits):.3f}")
    
    # Compute gradient magnitude at boundaries
    prob_grad_x = np.gradient(probs_sample, axis=1)
    prob_grad_y = np.gradient(probs_sample, axis=0)
    prob_grad_mag = np.sqrt(prob_grad_x**2 + prob_grad_y**2)
    
    boundary_grad = prob_grad_mag[gt_boundary]
    print(f"\nBoundary gradient magnitude:")
    if len(boundary_grad) > 0:
        print(f"  mean={boundary_grad.mean():.4f}, std={boundary_grad.std():.4f}")
        print(f"  median={np.median(boundary_grad):.4f}")
        print(f"  max={boundary_grad.max():.4f}")
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: Spatial analysis
    axes[0, 0].imshow(mask_sample, cmap='gray')
    axes[0, 0].set_title('Ground Truth')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(gt_boundary, cmap='hot')
    axes[0, 1].set_title(f'Boundary Region (dilation={boundary_dilation})')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(probs_sample, cmap='hot', vmin=0, vmax=1)
    axes[0, 2].set_title('Probability Map')
    axes[0, 2].axis('off')
    
    # Row 2: Boundary-specific analysis
    overlay = np.stack([mask_sample, mask_sample, mask_sample], axis=-1)
    overlay[gt_boundary, 0] = 1.0  # Red for boundary
    overlay[gt_boundary, 1] = 0.0
    overlay[gt_boundary, 2] = 0.0
    axes[1, 0].imshow(overlay)
    axes[1, 0].set_title('GT with Boundary Highlighted')
    axes[1, 0].axis('off')
    
    pred_binary = (probs_sample > 0.5).astype(float)
    pred_boundary = compute_boundary_mask(pred_binary, dilation=boundary_dilation)
    overlay2 = np.stack([pred_binary, pred_binary, pred_binary], axis=-1)
    overlay2[pred_boundary, 0] = 1.0  # Red for predicted boundary
    overlay2[pred_boundary, 1] = 0.0
    overlay2[pred_boundary, 2] = 0.0
    axes[1, 1].imshow(overlay2)
    axes[1, 1].set_title('Prediction with Boundary Highlighted')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(prob_grad_mag, cmap='hot')
    axes[1, 2].set_title('Probability Gradient Magnitude')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'boundary_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {
        'boundary_logit_mean': boundary_logits.mean() if len(boundary_logits) > 0 else 0,
        'boundary_prob_mean': boundary_probs.mean() if len(boundary_probs) > 0 else 0,
        'boundary_grad_mean': boundary_grad.mean() if len(boundary_grad) > 0 else 0,
    }


def compare_metrics_on_probabilities_vs_thresholded(probs, masks, metrics_calc):
    """Compare metrics computed on probabilities vs thresholded binary masks."""
    print("\n" + "="*60)
    print("METRICS COMPARISON: Probabilities vs Thresholded")
    print("="*60)
    
    # Metrics on probabilities (soft)
    metrics_soft = metrics_calc.compute_all_metrics(probs, masks)
    print(f"\nMetrics on PROBABILITIES (soft):")
    print(f"  Dice: {metrics_soft['dice']:.4f}")
    print(f"  IoU: {metrics_soft['iou']:.4f}")
    if not np.isnan(metrics_soft['hd95']):
        print(f"  HD95: {metrics_soft['hd95']:.4f}")
    if not np.isnan(metrics_soft['asd']):
        print(f"  ASD: {metrics_soft['asd']:.4f}")
    
    # Metrics on thresholded binary (hard)
    probs_thresholded = (probs > 0.5).float()
    metrics_hard = metrics_calc.compute_all_metrics(probs_thresholded, masks)
    print(f"\nMetrics on THRESHOLDED (0.5) binary masks:")
    print(f"  Dice: {metrics_hard['dice']:.4f}")
    print(f"  IoU: {metrics_hard['iou']:.4f}")
    if not np.isnan(metrics_hard['hd95']):
        print(f"  HD95: {metrics_hard['hd95']:.4f}")
    if not np.isnan(metrics_hard['asd']):
        print(f"  ASD: {metrics_hard['asd']:.4f}")
    
    # Try different thresholds
    print(f"\nDice at different thresholds:")
    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        probs_t = (probs > thresh).float()
        metrics_t = metrics_calc.compute_all_metrics(probs_t, masks)
        print(f"  Threshold {thresh:.1f}: Dice={metrics_t['dice']:.4f}, IoU={metrics_t['iou']:.4f}")
    
    return {
        'dice_soft': metrics_soft['dice'],
        'dice_hard': metrics_hard['dice'],
        'iou_soft': metrics_soft['iou'],
        'iou_hard': metrics_hard['iou'],
    }


def find_latest_checkpoint(checkpoint_dir='checkpoints'):
    """Find the latest checkpoint file."""
    if not os.path.exists(checkpoint_dir):
        return None
    latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    if os.path.exists(latest_path):
        return latest_path
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
    if not checkpoint_files:
        return None
    checkpoint_files.sort(key=lambda f: os.path.getmtime(os.path.join(checkpoint_dir, f)), reverse=True)
    return os.path.join(checkpoint_dir, checkpoint_files[0])


def main():
    parser = argparse.ArgumentParser(description='Diagnose Boundary Issues')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint (auto-detects latest if not specified)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory for auto-detection')
    parser.add_argument('--test_image_dir', type=str, required=True, help='Test images directory')
    parser.add_argument('--test_mask_dir', type=str, required=True, help='Test masks directory')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--img_size', type=int, nargs='+', default=[256, 256])
    parser.add_argument('--num_samples', type=int, default=5, help='Number of samples to analyze')
    parser.add_argument('--save_dir', type=str, default='diagnosis_results', help='Save directory')
    parser.add_argument('--teacher_base_channels', type=int, default=64)
    parser.add_argument('--teacher_proj_channels', type=int, default=64)
    parser.add_argument('--teacher_student_channels', type=int, default=64)
    parser.add_argument('--teacher_cross_heads', type=int, default=4)
    parser.add_argument('--teacher_num_fusion_blocks', type=int, default=2)
    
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
    
    # Auto-detect checkpoint if not specified
    if args.checkpoint is None:
        args.checkpoint = find_latest_checkpoint(args.checkpoint_dir)
        if args.checkpoint:
            print(f"Auto-detected latest checkpoint: {args.checkpoint}")
        else:
            print(f"Error: No checkpoint specified and none found in {args.checkpoint_dir}/")
            sys.exit(1)
    
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load dataset
    test_dataset = FetalHeadDataset(
        image_dir=args.test_image_dir,
        mask_dir=args.test_mask_dir,
        transform=FetalHeadDataset.get_transforms(is_training=False, img_size=args.img_size),
        is_labeled=True
    )
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    print(f"Loaded {len(test_dataset)} test samples")
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Build teacher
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
    
    # CRITICAL: Check which teacher variant is available
    has_teacher = 'teacher' in checkpoint
    has_teacher_ema = 'teacher_ema' in checkpoint
    
    print(f"\n[DEBUG] Checkpoint contents:")
    print(f"  → Has 'teacher' (live): {has_teacher}")
    print(f"  → Has 'teacher_ema': {has_teacher_ema}")
    
    # Use live teacher if available (same as training epoch predictions)
    if has_teacher:
        key = 'teacher'
        print(f"  → Loading 'teacher' (live) weights (same as epoch predictions)")
    elif has_teacher_ema:
        key = 'teacher_ema'
        print(f"  → Loading 'teacher_ema' weights (WARNING: might be from collapsed state)")
    else:
        raise KeyError("Checkpoint has neither 'teacher' nor 'teacher_ema' keys")
    
    teacher.load_state_dict(checkpoint[key], strict=False)
    teacher.eval()
    
    # Build students
    student_a = UNet(n_channels=3, n_classes=1).to(device)
    student_b = SwinUNet(in_channels=3, num_classes=1).to(device)
    student_a.load_state_dict(checkpoint['students']['A'], strict=False)
    state_dict_b = checkpoint['students']['B']
    if 'patch_embed_proj.weight' in state_dict_b:
        state_dict_b = {k: v for k, v in state_dict_b.items() if not k.startswith('patch_embed_proj')}
    student_b.load_state_dict(state_dict_b, strict=False)
    students = {'A': student_a, 'B': student_b}
    for s in students.values():
        s.eval()
    
    # Metrics calculator
    metrics_calc = SegmentationMetrics(voxel_spacing=None)
    
    # Collect all predictions
    all_logits = []
    all_probs = []
    all_masks = []
    
    print("\n" + "="*60)
    print("RUNNING INFERENCE")
    print("="*60)
    
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(tqdm(test_loader, desc="Inference")):
            if batch_idx * args.batch_size >= args.num_samples:
                break
            
            images = images.to(device)
            masks = masks.to(device)
            
            # Extract student features
            student_feats = {}
            for name, student in students.items():
                feat = extract_student_feature(student, images)
                student_feats[name] = feat
                # DEBUG: Check if features are extracted
                if feat is None:
                    print(f"  ⚠ CRITICAL: Student {name} returned None features!")
                else:
                    print(f"  ✓ Student {name} features: shape={feat.shape}, mean={feat.mean().item():.4f}, std={feat.std().item():.4f}")
            
            feature_list = [student_feats.get('A'), student_feats.get('B')]
            
            # DEBUG: Check feature list (only first batch)
            if batch_idx == 0:
                valid_feats = sum(1 for f in feature_list if f is not None)
                print(f"\n[DEBUG] Student features check:")
                print(f"  → Passing {valid_feats}/{len(feature_list)} student features to teacher")
                for i, feat in enumerate(feature_list):
                    if feat is not None:
                        print(f"  → Feature {i}: shape={feat.shape}, mean={feat.mean().item():.4f}, std={feat.std().item():.4f}")
                    else:
                        print(f"  → Feature {i}: None (teacher will use backbone only)")
            
            # Teacher forward
            logits = teacher(images, student_features=feature_list)
            
            # DEBUG: Check teacher output (only first batch)
            if batch_idx == 0:
                print(f"\n[DEBUG] Teacher output check:")
                print(f"  → Logits: min={logits.min().item():.3f}, max={logits.max().item():.3f}, mean={logits.mean().item():.3f}")
                if logits.max().item() < 0:
                    print(f"  ⚠ CRITICAL: All teacher logits are negative! Model is collapsed.")
                    print(f"  → This suggests teacher is not receiving student features OR wrong checkpoint loaded")
            
            probs = torch.sigmoid(logits)
            
            all_logits.append(logits.cpu())
            all_probs.append(probs.cpu())
            all_masks.append(masks.cpu())
    
    # Concatenate all batches
    all_logits = torch.cat(all_logits, dim=0)
    all_probs = torch.cat(all_probs, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    
    print(f"\nCollected {len(all_logits)} samples for analysis")
    
    # Run analyses
    print("\n" + "="*60)
    print("RUNNING DIAGNOSTICS")
    print("="*60)
    
    # 1. Logit calibration analysis
    calib_stats = analyze_logit_calibration(all_logits, all_probs, all_masks, args.save_dir, sample_idx=0)
    
    # 2. Boundary region analysis
    boundary_stats = analyze_boundary_regions(all_logits, all_probs, all_masks, args.save_dir, sample_idx=0)
    
    # 3. Metrics comparison
    metrics_comparison = compare_metrics_on_probabilities_vs_thresholded(all_probs, all_masks, metrics_calc)
    
    # Summary
    print("\n" + "="*60)
    print("DIAGNOSIS SUMMARY")
    print("="*60)
    print(f"\nKey Findings:")
    print(f"1. Logit median: {calib_stats['logit_median']:.3f}")
    print(f"   → If negative, model is biased toward background")
    print(f"2. FG probability mean: {calib_stats['fg_prob_mean']:.4f}")
    print(f"   → Should be > 0.7 for good segmentation")
    print(f"3. BG probability mean: {calib_stats['bg_prob_mean']:.4f}")
    print(f"   → Should be < 0.3 for good segmentation")
    print(f"4. Boundary logit mean: {boundary_stats['boundary_logit_mean']:.3f}")
    print(f"   → Low values indicate weak boundary gradients")
    print(f"5. Boundary gradient: {boundary_stats['boundary_grad_mean']:.4f}")
    print(f"   → Low values indicate smooth/noisy boundaries")
    print(f"6. Dice (soft): {metrics_comparison['dice_soft']:.4f}")
    print(f"   Dice (hard): {metrics_comparison['dice_hard']:.4f}")
    print(f"   → Large gap indicates thresholding/calibration issues")
    
    print(f"\nDiagnostics saved to: {args.save_dir}/")
    print(f"  - logit_calibration_analysis.png")
    print(f"  - boundary_analysis.png")


if __name__ == '__main__':
    main()

