"""
Evaluation metrics for 2D binary segmentation, including geometric metrics
relevant to Fetal Head Segmentation (FHS).

Metrics included:
1. Dice Coefficient (DSC)
2. Intersection over Union (IoU)
3. 95% Hausdorff Distance (HD95)
4. Average Surface Distance (ASD)
"""

import torch
import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    binary_erosion,
    binary_dilation,
    gaussian_filter
)

# --- Utility Functions for Surface Distance Metrics ---

def _prepare_numpy_masks(prediction, target, threshold=0.5):
    """
    Convert tensors to numpy arrays with consistent shape (B, H, W).
    Applies light Gaussian smoothing before binarisation to preserve
    sub-pixel boundary information.
    """
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()

    masks_pred = []
    masks_target = []

    for pred_b, target_b in zip(prediction, target):
        # Ensure shape (H, W)
        if pred_b.ndim == 3:
            pred_b = pred_b[0]
        if target_b.ndim == 3:
            target_b = target_b[0]

        # Light smoothing before thresholding stabilises the contour
        pred_smoothed = gaussian_filter(pred_b.astype(np.float32), sigma=0.5)
        target_smoothed = gaussian_filter(target_b.astype(np.float32), sigma=0.5)

        masks_pred.append(pred_smoothed >= threshold)
        masks_target.append(target_smoothed >= 0.5)  # GT always uses 0.5

    return masks_pred, masks_target


def _get_surface_distances(mask_a, mask_b, voxel_spacing=None):
    """
    Computes the surface distances between two binary masks.
    Returns:
        surface_distances_a_to_b, surface_distances_b_to_a, status
    status can be 'both_empty', 'one_empty', or 'valid'.
    """
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    if not mask_a.any() and not mask_b.any():
        return np.array([0.0]), np.array([0.0]), 'both_empty'
    if (not mask_a.any()) or (not mask_b.any()):
        return np.array([np.inf]), np.array([np.inf]), 'one_empty'

    structure = np.ones((3, 3), dtype=bool)
    boundary_a = binary_dilation(mask_a, structure=structure) ^ binary_erosion(mask_a, structure=structure)
    boundary_b = binary_dilation(mask_b, structure=structure) ^ binary_erosion(mask_b, structure=structure)

    # Fallback if morphological gradient removes entire boundary
    if not boundary_a.any():
        boundary_a = mask_a
    if not boundary_b.any():
        boundary_b = mask_b

    voxel_spacing = voxel_spacing or (1.0, 1.0)
    dt_a = distance_transform_edt(~boundary_a, sampling=voxel_spacing)
    dt_b = distance_transform_edt(~boundary_b, sampling=voxel_spacing)

    surface_distances_b_to_a = dt_a[boundary_b]
    surface_distances_a_to_b = dt_b[boundary_a]

    return surface_distances_a_to_b, surface_distances_b_to_a, 'valid'


def compute_hd95(prediction, target, voxel_spacing=None, threshold=0.5):
    """
    Compute 95th percentile Hausdorff Distance (HD95).
    Returns np.inf when one mask is empty and the other is not.
    """
    masks_pred, masks_target = _prepare_numpy_masks(prediction, target, threshold=threshold)
    batch_hd95 = []

    for pred_b, target_b in zip(masks_pred, masks_target):
        dist_a_to_b, dist_b_to_a, status = _get_surface_distances(pred_b, target_b, voxel_spacing)

        if status == 'both_empty':
            batch_hd95.append(0.0)
            continue
        if status == 'one_empty':
            batch_hd95.append(float('inf'))
            continue

        max_a_to_b = np.percentile(dist_a_to_b, 95)
        max_b_to_a = np.percentile(dist_b_to_a, 95)
        batch_hd95.append(max(max_a_to_b, max_b_to_a))

    return float(np.mean(batch_hd95))


def compute_asd(prediction, target, voxel_spacing=None, threshold=0.5):
    """
    Compute Average Surface Distance (ASD).
    Returns np.inf when one mask is empty and the other is not.
    """
    masks_pred, masks_target = _prepare_numpy_masks(prediction, target, threshold=threshold)
    batch_asd = []

    for pred_b, target_b in zip(masks_pred, masks_target):
        dist_a_to_b, dist_b_to_a, status = _get_surface_distances(pred_b, target_b, voxel_spacing)

        if status == 'both_empty':
            batch_asd.append(0.0)
            continue
        if status == 'one_empty':
            batch_asd.append(float('inf'))
            continue

        asd = np.mean(np.concatenate([dist_a_to_b, dist_b_to_a]))
        batch_asd.append(asd)

    return float(np.mean(batch_asd))


# --- Overlap Metrics ---

def compute_dice(prediction, target, smooth=1e-6, threshold=0.5):
    """
    Compute Dice coefficient (DSC).
    """
    # Squeeze channel dim if necessary
    if len(prediction.shape) == 4 and prediction.shape[1] == 1:
        prediction = prediction.squeeze(1)
    if len(target.shape) == 4 and target.shape[1] == 1:
        target = target.squeeze(1)
    
    # Binarize and ensure float type
    prediction = (prediction > threshold).float()
    target = (target > 0.5).float()  # GT always uses 0.5
    
    # Calculate intersection and union for each item in the batch
    intersection = (prediction * target).sum(dim=(1, 2))
    union = prediction.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()


def compute_iou(prediction, target, smooth=1e-6, threshold=0.5):
    """
    Compute Intersection over Union (IoU).
    """
    # Squeeze channel dim if necessary
    if len(prediction.shape) == 4 and prediction.shape[1] == 1:
        prediction = prediction.squeeze(1)
    if len(target.shape) == 4 and target.shape[1] == 1:
        target = target.squeeze(1)
    
    # Binarize and ensure float type
    prediction = (prediction > threshold).float()
    target = (target > 0.5).float()  # GT always uses 0.5
    
    # Calculate intersection and union for each item in the batch
    intersection = (prediction * target).sum(dim=(1, 2))
    union = prediction.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou.mean().item()


# --- Main Class for Metrics ---

class SegmentationMetrics:
    """
    A class to compute all relevant segmentation evaluation metrics.
    """
    def __init__(self, voxel_spacing=None, threshold=0.5):
        """
        Args:
            voxel_spacing (tuple or list): Spacing (e.g., [x, y]) in physical units
                                            for distance metrics (HD95, ASD). 
                                            If None, pixel units are used.
            threshold (float): Threshold for binary segmentation (default: 0.5)
        """
        self.voxel_spacing = voxel_spacing
        self.threshold = threshold

    def compute_all_metrics(self, prediction, target, threshold=None):
        """
        Compute all metrics for a given batch of predictions and targets.
        
        Args:
            prediction: (B, H, W) or (B, 1, H, W) tensor of probability maps (float)
            target: (B, H, W) or (B, 1, H, W) tensor of ground truth labels (float/int)
            threshold: Optional threshold override (if None, uses self.threshold)
            
        Returns:
            dict: Dictionary with all computed metrics.
        """
        # Use provided threshold or default
        use_threshold = threshold if threshold is not None else self.threshold
        
        # Overlap Metrics
        dice = compute_dice(prediction, target, threshold=use_threshold)
        iou = compute_iou(prediction, target, threshold=use_threshold)
        
        # Surface Distance Metrics (requires CPU/Numpy conversion)
        # We only compute these if we have enough dimensions (B, H, W)
        try:
            hd95 = compute_hd95(prediction, target, self.voxel_spacing, threshold=use_threshold)
            asd = compute_asd(prediction, target, self.voxel_spacing, threshold=use_threshold)
        except Exception as e:
            print(f"Warning: Failed to compute surface distance metrics (HD95/ASD). Error: {e}")
            hd95 = float('nan')
            asd = float('nan')

        return {
            'dice': dice,
            'iou': iou,
            'hd95': hd95,
            'asd': asd
        }

if __name__ == '__main__':
    # Example usage:
    print("Running Segmentation Metrics Example:")
    
    # Create mock data (B=2, H=32, W=32)
    B, H, W = 2, 32, 32
    
    # Perfect prediction
    target_perfect = torch.zeros((B, 1, H, W), dtype=torch.float32)
    target_perfect[0, 0, 10:20, 10:20] = 1.0
    target_perfect[1, 0, 5:25, 5:25] = 1.0
    
    pred_perfect = target_perfect.clone()
    
    # Poor prediction (shifted and slightly smaller)
    pred_poor = torch.zeros((B, 1, H, W), dtype=torch.float32)
    pred_poor[0, 0, 11:21, 11:19] = 0.9 
    pred_poor[1, 0, 7:27, 7:23] = 0.8
    
    # Initialize metrics calculator
    metrics_calc = SegmentationMetrics(voxel_spacing=[1.0, 1.0]) # Use pixel units

    # Test 1: Perfect Case
    metrics_perfect = metrics_calc.compute_all_metrics(pred_perfect, target_perfect)
    print("\n--- Perfect Match Test ---")
    print(metrics_perfect)
    
    # Test 2: Poor Case (Expected lower Dice/IoU, higher HD95/ASD)
    metrics_poor = metrics_calc.compute_all_metrics(pred_poor, target_perfect)
    print("\n--- Poor Match Test ---")
    print(metrics_poor)