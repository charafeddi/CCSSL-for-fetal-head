"""
Loss functions for CC-SSL framework:
1. Supervised Loss: Dice + BCE + Shape-Aware Losses (Boundary, Contour, Shape)
2. Consistency Loss: L2 loss for unlabeled data (mutual learning)

CRITICAL: Added shape-aware losses to align with quality-based judge:
- Boundary Loss: Encourages alignment with image edges
- Total Variation Loss: Prevents over-smoothing
- Shape/Compactness Loss: Encourages anatomically plausible shapes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


class DiceLoss(nn.Module):
    """Dice Loss for segmentation"""
    
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W)
            targets: (B, 1, H, W) or (B, H, W)
        """
        # Squeeze the channel dimension if present (B, 1, H, W) -> (B, H, W)
        if len(predictions.shape) == 4 and predictions.shape[1] == 1:
            predictions = predictions.squeeze(1)
        if len(targets.shape) == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        # Flatten tensors
        predictions = predictions.contiguous().view(-1)
        targets = targets.contiguous().view(-1)
        
        intersection = (predictions * targets).sum()
        # Ensure targets.sum() and predictions.sum() are calculated correctly
        dice = (2. * intersection + self.smooth) / (predictions.sum() + targets.sum() + self.smooth)
        
        return 1 - dice


class TverskyLoss(nn.Module):
    """
    Tversky Loss for segmentation - handles class imbalance and thin boundaries.
    
    Tversky = TP / (TP + alpha*FN + beta*FP)
    - alpha: penalty for false negatives (missing foreground) - higher = more penalty
    - beta: penalty for false positives (extra foreground) - lower = less penalty
    - gamma: focal effect (focus on hard examples) - gamma=1.0 = standard (no focal)
    
    Stabilized hyperparameters for preventing collapse:
    - alpha=0.6: moderate FN penalty (less extreme than 0.7)
    - beta=0.4: balanced FP penalty
    - gamma=1.0: standard Tversky (no focal exponent - more stable gradients)
    """
    
    def __init__(self, alpha=0.6, beta=0.4, gamma=1.0, smooth=1e-6, reduction='mean'):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W) - LOGITS (will apply sigmoid)
            targets: (B, 1, H, W) or (B, H, W) in [0, 1]
        """
        # Squeeze the channel dimension if present (B, 1, H, W) -> (B, H, W)
        if len(predictions.shape) == 4 and predictions.shape[1] == 1:
            predictions = predictions.squeeze(1)
        if len(targets.shape) == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        # Apply sigmoid if logits (predictions are logits)
        pred_probs = torch.sigmoid(predictions)
        
        # Flatten tensors (per sample for batch processing)
        B = pred_probs.size(0)
        pred_flat = pred_probs.contiguous().view(B, -1)
        target_flat = targets.contiguous().view(B, -1).float()
        
        # Compute TP, FP, FN per sample
        TP = (pred_flat * target_flat).sum(dim=1)
        FP = (pred_flat * (1 - target_flat)).sum(dim=1)
        FN = ((1 - pred_flat) * target_flat).sum(dim=1)
        
        # Tversky coefficient per sample
        tversky = (TP + self.smooth) / (
            TP + self.alpha * FN + self.beta * FP + self.smooth
        )
        
        # Tversky loss (with optional focal exponent)
        loss = (1 - tversky) ** self.gamma
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class DistanceWeightedPixelLoss(nn.Module):
    """
    GPU-only Distance-Weighted Pixel Loss (DWFP):
    - Chamfer-style signed distance transform on GPU (approximate EDT).
    - Builds a cost map: far from GT = expensive, inside/near = cheap.
    - Applies weighted BCE-with-logits using that cost map.
    """
    def __init__(self, alpha=5.0):
        super().__init__()
        self.alpha = alpha
        # 3x3 chamfer kernel (standard approximation)
        self.register_buffer(
            "kernel",
            torch.tensor([[3., 2., 3.],
                          [2., 0., 2.],
                          [3., 2., 3.]], dtype=torch.float32).view(1, 1, 3, 3)
        )

    @torch.no_grad()
    def _chamfer_distance(self, mask: torch.Tensor) -> torch.Tensor:
        """
        mask: (B,1,H,W) binary {0,1}
        Returns signed distance map (B,1,H,W), normalized.
        """
        big = 1e6
        inv = 1 - mask
        dist_fg = torch.where(mask > 0.5, torch.zeros_like(mask), torch.full_like(mask, big))
        dist_bg = torch.where(inv > 0.5, torch.zeros_like(mask), torch.full_like(mask, big))
        k = self.kernel.to(mask.device, dtype=mask.dtype)

        # forward sweeps
        for _ in range(2):
            dist_fg = torch.min(dist_fg, F.conv2d(dist_fg, k, padding=1))
            dist_bg = torch.min(dist_bg, F.conv2d(dist_bg, k, padding=1))
        # backward sweeps
        for _ in range(2):
            dist_fg = torch.min(dist_fg, F.conv2d(dist_fg, k, padding=1))
            dist_bg = torch.min(dist_bg, F.conv2d(dist_bg, k, padding=1))

        signed = dist_bg - dist_fg  # negative inside FG, positive outside
        mean = signed.mean().clamp_min(1e-6)
        return signed / mean

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        logits: (B,1,H,W), target: (B,1,H,W) binary {0,1}
        """
        target = target.float()
        with torch.no_grad():
            dist = self._chamfer_distance(target)
            cost = 1.0 + self.alpha * torch.abs(dist)
            cost = cost / cost.mean().clamp_min(1e-6)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return (cost * bce).mean()


class SoftBoundaryLoss(nn.Module):
    """
    Soft Boundary Matching Loss for thin boundaries (1-2px wide) - Option D.
    
    Uses:
    1. Distance transform for soft spatial alignment (tolerant to 1-3px shifts)
    2. Focal BCE for FP tolerance (model not afraid to predict FG)
    3. Dice on thickened edges only (balanced, not tiny)
    
    This is the correct solution for thin boundary segmentation.
    """
    
    def __init__(self, edge_dilation=3, focal_alpha=0.75, focal_gamma=2.0, smooth=1e-6):
        """
        Args:
            edge_dilation: Pixels to dilate boundary for Dice computation (3-5px recommended)
            focal_alpha: Focal loss alpha parameter (0.75 recommended)
            focal_gamma: Focal loss gamma parameter (2.0 recommended)
            smooth: Smoothing term for Dice
        """
        super(SoftBoundaryLoss, self).__init__()
        self.edge_dilation = edge_dilation
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.smooth = smooth
    
    def _compute_distance_map(self, mask):
        """
        Compute distance transform: boundary=0, interior/exterior increases.
        Returns weight map: 1/(1+dist) for soft alignment.
        
        Args:
            mask: (H, W) binary mask [0, 1]
        Returns:
            dist_weight: (H, W) distance weight map
        """
        # Convert to numpy for cv2 (must be on CPU for cv2)
        device = mask.device
        mask_np = (mask.detach().cpu().numpy() * 255).astype(np.uint8)
        
        # Compute distance transform (distance from boundary)
        # DIST_L2 = Euclidean distance, maskSize=5
        # Input: inverted mask (1 - mask) so boundary pixels have dist=0
        dist = cv2.distanceTransform(1 - mask_np, cv2.DIST_L2, 5)
        
        # Convert back to tensor and compute weight: 1/(1+dist)
        dist_tensor = torch.from_numpy(dist).float().to(device)
        dist_weight = 1.0 / (1.0 + dist_tensor)
        
        return dist_weight
    
    def _focal_bce(self, pred, target):
        """
        Focal Binary Cross-Entropy: FP-tolerant loss for thin boundaries.
        
        Formula: FBCE = -w * (1-pt)^gamma * log(pt)
        where pt = pred*target + (1-pred)*(1-target)
        and w = alpha*target + (1-alpha)*(1-target)
        
        Args:
            pred: (H, W) predictions [0, 1]
            target: (H, W) targets [0, 1]
        Returns:
            focal_bce: scalar loss
        """
        # Compute pt (probability of correct prediction)
        pt = pred * target + (1 - pred) * (1 - target)
        
        # Compute focal weight
        w = self.focal_alpha * target + (1 - self.focal_alpha) * (1 - target)
        
        # Focal BCE: -w * (1-pt)^gamma * log(pt)
        focal_bce = -w * ((1 - pt) ** self.focal_gamma) * torch.log(pt + 1e-6)
        
        return focal_bce.mean()
    
    def _edge_dice(self, pred, target_edge):
        """
        Dice loss computed on thickened edges only (not full mask).
        
        Args:
            pred: (H, W) predictions [0, 1]
            target_edge: (H, W) thickened edge mask [0, 1]
        Returns:
            dice_loss: scalar loss
        """
        # Binarize
        pred_bin = (pred > 0.5).float()
        target_bin = (target_edge > 0.5).float()
        
        # Compute Dice
        intersection = (pred_bin * target_bin).sum()
        union = pred_bin.sum() + target_bin.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice
    
    def _dilate_boundary(self, mask):
        """
        Dilate boundary by edge_dilation pixels to create thickened edge mask.
        
        Args:
            mask: (H, W) binary mask [0, 1]
        Returns:
            edge_mask: (H, W) dilated edge mask [0, 1]
        """
        # Convert to numpy (must be on CPU for cv2)
        device = mask.device
        mask_np = (mask.detach().cpu().numpy() * 255).astype(np.uint8)
        
        # Create kernel for dilation
        kernel = np.ones((self.edge_dilation * 2 + 1, self.edge_dilation * 2 + 1), np.uint8)
        
        # Dilate
        dilated = cv2.dilate(mask_np, kernel, iterations=1)
        
        # Subtract original to get edge region only (thickened boundary)
        edge = dilated - mask_np
        
        # Convert back to tensor
        edge_tensor = torch.from_numpy(edge).float().to(device) / 255.0
        
        return edge_tensor
    
    def forward(self, predictions, targets, images=None):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W) - probabilities [0, 1]
            targets: (B, 1, H, W) or (B, H, W) - probabilities [0, 1]
            images: (B, C, H, W) - optional, not used
        """
        # Normalize shapes
        if len(predictions.shape) == 4 and predictions.shape[1] == 1:
            predictions = predictions.squeeze(1)
        if len(targets.shape) == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        B, H, W = predictions.shape
        
        # Process each sample in batch (distance transform is per-sample)
        total_loss = 0.0
        for b in range(B):
            pred_b = predictions[b]  # (H, W)
            target_b = targets[b]    # (H, W)
            
            # 1. Compute distance weight map for soft alignment
            dist_weight = self._compute_distance_map(target_b)  # (H, W)
            
            # 2. Create thickened edge mask for Dice
            edge_mask = self._dilate_boundary(target_b)  # (H, W)
            
            # 3. Compute focal BCE on boundaries (distance-weighted)
            focal_bce = self._focal_bce(pred_b, target_b)
            
            # 4. Compute Dice on thickened edges only
            edge_dice = self._edge_dice(pred_b, edge_mask)
            
            # 5. Combine with distance weighting
            # Weight by distance: close pixels have high weight
            loss_b = dist_weight.mean() * (focal_bce + edge_dice)
            total_loss += loss_b
        
        return total_loss / B


# Keep old BoundaryLoss for backward compatibility (not used)
class BoundaryLoss(nn.Module):
    """Old boundary loss - kept for compatibility. Use SoftBoundaryLoss instead."""
    def __init__(self, edge_weight=5.0, smooth=1e-6):
        super(BoundaryLoss, self).__init__()
        self.edge_weight = edge_weight
        self.smooth = smooth
    
    def forward(self, predictions, targets, images=None):
        # This is replaced by SoftBoundaryLoss
        raise NotImplementedError("Use SoftBoundaryLoss instead of BoundaryLoss")


class TotalVariationLoss(nn.Module):
    """
    Total Variation Loss: Penalizes over-smoothing by encouraging spatial smoothness
    while preserving important boundaries. Prevents blob-like predictions.
    """
    
    def __init__(self):
        super(TotalVariationLoss, self).__init__()
    
    def forward(self, predictions):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W) - probabilities [0, 1]
        """
        # Normalize to (B, H, W)
        if len(predictions.shape) == 4:
            if predictions.shape[1] == 1:
                predictions = predictions.squeeze(1)  # (B, 1, H, W) -> (B, H, W)
            else:
                predictions = predictions[:, 0]  # (B, C, H, W) -> (B, H, W)
        
        # Ensure we have (B, H, W)
        if len(predictions.shape) != 3:
            raise ValueError(f"Expected 3D tensor (B, H, W), got shape {predictions.shape}")
        
        # Compute horizontal and vertical differences
        # diff_h: (B, H-1, W) - differences along height dimension
        diff_h = predictions[:, 1:, :] - predictions[:, :-1, :]
        # diff_w: (B, H, W-1) - differences along width dimension
        diff_w = predictions[:, :, 1:] - predictions[:, :, :-1]
        
        # Total variation: sum of absolute differences
        tv_loss = torch.abs(diff_h).mean() + torch.abs(diff_w).mean()
        return tv_loss


class ShapeLoss(nn.Module):
    """
    Shape/Compactness Loss: Encourages anatomically plausible shapes.
    Penalizes overly compact/circular predictions.
    """
    
    def __init__(self):
        super(ShapeLoss, self).__init__()
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W) - probabilities [0, 1]
            targets: (B, 1, H, W) or (B, H, W) - probabilities [0, 1]
        """
        # Normalize shapes to (B, H, W)
        if len(predictions.shape) == 4:
            if predictions.shape[1] == 1:
                predictions = predictions.squeeze(1)  # (B, 1, H, W) -> (B, H, W)
            else:
                predictions = predictions[:, 0]  # (B, C, H, W) -> (B, H, W)
        if len(targets.shape) == 4:
            if targets.shape[1] == 1:
                targets = targets.squeeze(1)  # (B, 1, H, W) -> (B, H, W)
            else:
                targets = targets[:, 0]  # (B, C, H, W) -> (B, H, W)
        
        # Ensure we have (B, H, W)
        if len(predictions.shape) != 3 or len(targets.shape) != 3:
            raise ValueError(f"Expected 3D tensors (B, H, W), got shapes {predictions.shape}, {targets.shape}")
        
        # Compute area (sum of probabilities)
        pred_area = predictions.view(predictions.size(0), -1).sum(dim=1)
        target_area = targets.view(targets.size(0), -1).sum(dim=1)
        
        # Compute perimeter (gradient magnitude)
        # diff_w: (B, H, W-1) - differences along width dimension
        pred_grad_x = predictions[:, :, 1:] - predictions[:, :, :-1]
        # diff_h: (B, H-1, W) - differences along height dimension
        pred_grad_y = predictions[:, 1:, :] - predictions[:, :-1, :]
        pred_perimeter = (torch.abs(pred_grad_x).sum(dim=(1, 2)) + 
                         torch.abs(pred_grad_y).sum(dim=(1, 2)))
        
        target_grad_x = targets[:, :, 1:] - targets[:, :, :-1]
        target_grad_y = targets[:, 1:, :] - targets[:, :-1, :]
        target_perimeter = (torch.abs(target_grad_x).sum(dim=(1, 2)) + 
                           torch.abs(target_grad_y).sum(dim=(1, 2)))
        
        # Compactness: 4*pi*area / perimeter^2 (circle = 1.0)
        pred_compactness = 4 * 3.14159 * pred_area / (pred_perimeter**2 + 1e-8)
        target_compactness = 4 * 3.14159 * target_area / (target_perimeter**2 + 1e-8)
        
        # Penalize deviation from target compactness
        shape_loss = F.mse_loss(pred_compactness, target_compactness)
        return shape_loss


class SupervisedLoss(nn.Module):
    """
    Supervised Loss.
    Default (recommended): Distance-Weighted Pixel Loss (DWFP) for strong spatial bias.
    Legacy fallback: Tversky + optional BCE/Dice if DWFP is disabled.
    """
    
    def __init__(self, tversky_alpha=0.6, tversky_beta=0.4, tversky_gamma=1.0,
                 dice_weight=0.0, bce_weight=0.0, 
                 boundary_weight=0.0, tv_weight=0.0, shape_weight=0.0,
                 pos_weight=1.0, focal_dice_gamma=2.0, boundary_edge_weight=5.0,
                 bce_stabilization_weight=0.0,
                 use_dwfp=False, dwfp_alpha=5.0, fg_prior_weight=0.0, dwfp_bce_weight=0.01):
        """
        Args:
            tversky_alpha: Penalty for false negatives (missing FG) - default 0.6 (stabilized)
            tversky_beta: Penalty for false positives (extra FG) - default 0.4 (balanced)
            tversky_gamma: Focal effect (focus on hard examples) - default 1.0 (standard, no focal)
            bce_stabilization_weight: Small BCE term to stabilize early training - default 0.05
        """
        super(SupervisedLoss, self).__init__()
        # Primary loss selection
        self.use_dwfp = use_dwfp
        self.dwfp = DistanceWeightedPixelLoss(alpha=dwfp_alpha) if use_dwfp else None
        self.fg_prior_weight = fg_prior_weight
        self.dwfp_bce_weight = dwfp_bce_weight

        # Legacy components (kept for fallback only when DWFP is disabled)
        self.tversky_loss = TverskyLoss(
            alpha=tversky_alpha,
            beta=tversky_beta,
            gamma=tversky_gamma
        )
        self.bce_stabilization_weight = bce_stabilization_weight
        self.dice_loss = DiceLoss()
        self.pos_weight_value = pos_weight
        self.boundary_loss = SoftBoundaryLoss(
            edge_dilation=3,
            focal_alpha=0.75,
            focal_gamma=2.0
        )
        self.tv_loss = TotalVariationLoss()
        self.shape_loss = ShapeLoss()

        # Store weights (legacy path)
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.boundary_weight = boundary_weight
        self.tv_weight = tv_weight
        self.shape_weight = shape_weight
        self.focal_dice_gamma = focal_dice_gamma
        self.region_dice_weight = 0.0  # Disabled (Tversky handles this)
        self.region_dice_loss = DiceLoss()  # Not used
    
    def forward(self, predictions, targets, images=None):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W) - LOGITS (not sigmoid!)
            targets: (B, 1, H, W) or (B, H, W) in [0, 1]
            images: (B, C, H, W) - optional, for boundary alignment with image edges
        """
        # WORKING CONFIGURATION: Tversky + BCE stabilization (like epochs 24-25)
        # Tversky with alpha=0.4, beta=0.6 penalizes false positives more (prevents over-prediction)
        # Small BCE term (0.05) provides pixel-level supervision and stabilizes training
        
        # Primary loss routing
        if self.use_dwfp:
            loss = self.dwfp(predictions, targets)
            if self.dwfp_bce_weight > 0:
                # Tiny BCE stabilizer to prevent logit extremes while using DWFP
                bce_stab = F.binary_cross_entropy_with_logits(predictions, targets)
                loss = loss + self.dwfp_bce_weight * bce_stab
            if self.fg_prior_weight > 0:
                # Foreground prior: match mean probability to mean mask ratio
                logits_mean = predictions.mean(dim=[1, 2, 3])
                target_mean = targets.float().mean(dim=[1, 2, 3])
                fg_prior = F.binary_cross_entropy_with_logits(logits_mean, target_mean)
                loss = loss + self.fg_prior_weight * fg_prior
            if self.tv_weight > 0:
                # TV smooths jagged edges on predictions without changing shape logic
                preds_sigmoid = torch.sigmoid(predictions)
                tv = self.tv_loss(preds_sigmoid)
                loss = loss + self.tv_weight * tv
            return loss

        # Legacy path: Tversky + optional extras (only if DWFP is disabled)
        loss = self.tversky_loss(predictions, targets)

        if self.bce_stabilization_weight > 0:
            pos_weight_tensor = torch.tensor([self.pos_weight_value], device=predictions.device, dtype=predictions.dtype)
            bce_stab = F.binary_cross_entropy_with_logits(predictions, targets, pos_weight=pos_weight_tensor)
            loss += self.bce_stabilization_weight * bce_stab

        if self.dice_weight > 0 or self.bce_weight > 0:
            if self.dice_weight > 0:
                predictions_sigmoid = torch.sigmoid(predictions)
                dice = self.dice_loss(predictions_sigmoid, targets)
                loss += self.dice_weight * dice
            if self.bce_weight > 0:
                pos_weight_tensor = torch.tensor([self.pos_weight_value], device=predictions.device, dtype=predictions.dtype)
                bce = F.binary_cross_entropy_with_logits(predictions, targets, pos_weight=pos_weight_tensor)
                loss += self.bce_weight * bce

        if self.boundary_weight > 0:
            predictions_sigmoid = torch.sigmoid(predictions)
            boundary = self.boundary_loss(predictions_sigmoid, targets, images)
            loss += self.boundary_weight * boundary

        if self.tv_weight > 0:
            predictions_sigmoid = torch.sigmoid(predictions)
            tv = self.tv_loss(predictions_sigmoid)
            loss += self.tv_weight * tv

        if self.shape_weight > 0:
            predictions_sigmoid = torch.sigmoid(predictions)
            shape = self.shape_loss(predictions_sigmoid, targets)
            loss += self.shape_weight * shape

        return loss
    
    def _focal_dice_loss(self, predictions, targets):
        """
        Focal Dice Loss: More sensitive to small foreground objects.
        Applies focal weighting to emphasize hard examples (missing foreground).
        """
        # Normalize shapes
        if len(predictions.shape) == 4 and predictions.shape[1] == 1:
            predictions = predictions.squeeze(1)
        if len(targets.shape) == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        # Flatten
        predictions = predictions.contiguous().view(-1)
        targets = targets.contiguous().view(-1)
        
        # Standard dice components
        intersection = (predictions * targets).sum()
        union = predictions.sum() + targets.sum()
        dice = (2. * intersection + 1e-6) / (union + 1e-6)
        
        # Focal weighting: (1 - dice)^gamma
        # When dice is low (missing foreground), loss is amplified
        focal_weight = (1 - dice) ** self.focal_dice_gamma
        
        return focal_weight * (1 - dice)


class ConsistencyLoss(nn.Module):
    """
    Consistency Loss: L2 loss between loser predictions and best teacher pseudo-label
    Used for mutual learning on unlabeled data (L_cons)
    """
    
    def __init__(self):
        super(ConsistencyLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
    
    def _normalize_tensor_shape(self, tensor):
        """Ensures tensor is (B, H, W) by removing unit channel dimensions."""
        if len(tensor.shape) == 5 and tensor.shape[2] == 1:  # (B, N, 1, H, W)
            tensor = tensor.squeeze(2)
        if len(tensor.shape) == 4 and tensor.shape[1] == 1:  # (B, 1, H, W)
            tensor = tensor.squeeze(1)
        return tensor

    def forward(self, loser_predictions, best_pseudo_label, focus_foreground=True):
        """
        Args:
            loser_predictions: (B, num_losers, H, W), (B, H, W), or list of (B, 1, H, W) tensors
            best_pseudo_label: (B, 1, H, W) or (B, H, W) pseudo-label from best student/teacher
            focus_foreground: If True, only compute loss on foreground pixels (prevents rewarding background agreement)
        """
        # Normalize the pseudo-label to (B, H, W)
        best_pseudo_label = self._normalize_tensor_shape(best_pseudo_label)
        
        # CRITICAL FIX: Only compute consistency on foreground pixels
        # This prevents rewarding "all background" agreement which causes collapse
        if focus_foreground:
            fg_mask = best_pseudo_label > 0.5  # Foreground mask
            if not fg_mask.any():
                # No foreground in pseudo-label, return zero loss (skip this batch)
                if isinstance(loser_predictions, list):
                    return torch.tensor(0.0, device=best_pseudo_label.device)
                elif len(loser_predictions.shape) == 3:  # (B, H, W)
                    return torch.tensor(0.0, device=best_pseudo_label.device)
                else:  # (B, num_losers, H, W)
                    return torch.zeros(loser_predictions.shape[0], device=best_pseudo_label.device)
        
        if isinstance(loser_predictions, list):
            # Case 1: List of loser predictions (e.g., [P_A, P_B])
            losses = []
            for pred in loser_predictions:
                # Normalize each loser prediction to (B, H, W)
                pred = self._normalize_tensor_shape(pred)
                
                # Check if shapes match before loss calculation
                if pred.shape != best_pseudo_label.shape:
                     raise ValueError(f"Consistency Loss shape mismatch: Loser pred {pred.shape} vs Pseudo-Label {best_pseudo_label.shape}")
                
                # CRITICAL FIX: Only compute loss on foreground pixels
                if focus_foreground:
                    fg_mask = best_pseudo_label > 0.5
                    if fg_mask.any():
                        pred_fg = pred[fg_mask]
                        label_fg = best_pseudo_label[fg_mask]
                        loss = self.mse_loss(pred_fg, label_fg)
                    else:
                        loss = torch.tensor(0.0, device=pred.device)
                else:
                    loss = self.mse_loss(pred, best_pseudo_label)
                losses.append(loss)
            return sum(losses) / len(losses)
        else:
            # Normalize loser predictions
            loser_predictions = self._normalize_tensor_shape(loser_predictions)
            
            # Case 2a: Single batch of predictions (B, H, W) - one student's predictions
            # This occurs when computing consistency loss for a single student across multiple samples
            # where that student was a "loser". The predictions are concatenated along batch dimension.
            if len(loser_predictions.shape) == 3:
                # Check if shapes match
                if loser_predictions.shape != best_pseudo_label.shape:
                    raise ValueError(f"Consistency Loss shape mismatch: Loser pred {loser_predictions.shape} vs Pseudo-Label {best_pseudo_label.shape}")
                # CRITICAL FIX: Only compute loss on foreground pixels
                if focus_foreground:
                    fg_mask = best_pseudo_label > 0.5
                    if fg_mask.any():
                        pred_fg = loser_predictions[fg_mask]
                        label_fg = best_pseudo_label[fg_mask]
                        return self.mse_loss(pred_fg, label_fg)
                    else:
                        return torch.tensor(0.0, device=loser_predictions.device)
                else:
                    return self.mse_loss(loser_predictions, best_pseudo_label)
            
            # Case 2b: Stacked loser predictions (B, num_losers, H, W) - multiple losers
            elif len(loser_predictions.shape) == 4:
                B, num_losers, H, W = loser_predictions.shape
                
                # Expand pseudo-label to match the loser stack for batched MSE
                expanded_pseudo_label = best_pseudo_label.unsqueeze(1).expand(-1, num_losers, -1, -1)
                
                # CRITICAL FIX: Only compute loss on foreground pixels
                if focus_foreground:
                    fg_mask = best_pseudo_label > 0.5  # (B, H, W)
                    if fg_mask.any():
                        # Expand mask to match loser stack
                        fg_mask_expanded = fg_mask.unsqueeze(1).expand(-1, num_losers, -1, -1)  # (B, num_losers, H, W)
                        # Flatten and compute MSE only on foreground
                        pred_fg = loser_predictions[fg_mask_expanded]
                        label_fg = expanded_pseudo_label[fg_mask_expanded]
                        return self.mse_loss(pred_fg, label_fg)
                    else:
                        return torch.tensor(0.0, device=loser_predictions.device)
                else:
                    return self.mse_loss(loser_predictions, expanded_pseudo_label)
            else:
                raise ValueError(f"Consistency Loss unexpected shape: {loser_predictions.shape}, expected (B, H, W) or (B, N, H, W)")


class CombinedLoss(nn.Module):
    """
    Combined Loss: L_sup (labeled) + L_cons (unlabeled)
    """
    
    def __init__(self, sup_weight=1.0, cons_weight=1.0, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.supervised_loss = SupervisedLoss(dice_weight=dice_weight, bce_weight=bce_weight)
        self.consistency_loss = ConsistencyLoss()
        self.sup_weight = sup_weight
        self.cons_weight = cons_weight
    
    def forward(self, labeled_preds, labeled_targets, unlabeled_preds=None, best_pseudo_label=None):
        """
        Args:
            labeled_preds: Predictions on labeled data (B, H, W) or (B, 1, H, W)
            labeled_targets: Ground truth labels (B, H, W) or (B, 1, H, W)
            unlabeled_preds: Loser predictions on unlabeled data (optional, list or tensor)
            best_pseudo_label: Best pseudo-label for consistency (optional)
        """
        # Supervised loss
        L_sup = self.supervised_loss(labeled_preds, labeled_targets)
        
        # Consistency loss (if unlabeled data provided and needed for Mutual Learning)
        L_cons = torch.tensor(0.0, device=labeled_preds.device)
        if unlabeled_preds is not None and best_pseudo_label is not None:
            L_cons = self.consistency_loss(unlabeled_preds, best_pseudo_label)
        
        # Total loss
        total_loss = self.sup_weight * L_sup + self.cons_weight * L_cons
        
        return total_loss, L_sup, L_cons