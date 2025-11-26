"""
Loss functions for CC-SSL framework:
1. Supervised Loss: Dice + BCE for labeled data
2. Consistency Loss: L2 loss for unlabeled data (mutual learning)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class SupervisedLoss(nn.Module):
    """
    Supervised Loss: Dice + BCE
    Used for labeled data training
    
    CRITICAL FIX: Now accepts logits and applies sigmoid internally
    This ensures all models output logits for fair comparison
    """
    
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(SupervisedLoss, self).__init__()
        self.dice_loss = DiceLoss()
        # CRITICAL: Use BCEWithLogitsLoss instead of BCELoss
        # This is more numerically stable and accepts logits directly
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, 1, H, W) or (B, H, W) - LOGITS (not sigmoid!)
            targets: (B, 1, H, W) or (B, H, W) in [0, 1]
        """
        # Apply sigmoid to predictions for Dice loss (Dice needs [0,1])
        predictions_sigmoid = torch.sigmoid(predictions)
        dice = self.dice_loss(predictions_sigmoid, targets)
        
        # BCEWithLogitsLoss accepts logits directly (more stable)
        # Ensure targets are float
        bce = self.bce_loss(predictions, targets.float())
        
        loss = self.dice_weight * dice + self.bce_weight * bce
        return loss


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

    def forward(self, loser_predictions, best_pseudo_label):
        """
        Args:
            loser_predictions: (B, num_losers, H, W), (B, H, W), or list of (B, 1, H, W) tensors
            best_pseudo_label: (B, 1, H, W) or (B, H, W) pseudo-label from best student/teacher
        """
        # Normalize the pseudo-label to (B, H, W)
        best_pseudo_label = self._normalize_tensor_shape(best_pseudo_label)
        
        if isinstance(loser_predictions, list):
            # Case 1: List of loser predictions (e.g., [P_A, P_B])
            losses = []
            for pred in loser_predictions:
                # Normalize each loser prediction to (B, H, W)
                pred = self._normalize_tensor_shape(pred)
                
                # Check if shapes match before loss calculation
                if pred.shape != best_pseudo_label.shape:
                     raise ValueError(f"Consistency Loss shape mismatch: Loser pred {pred.shape} vs Pseudo-Label {best_pseudo_label.shape}")
                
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
                # Direct MSE between (B, H, W) predictions and (B, H, W) pseudo-labels
                return self.mse_loss(loser_predictions, best_pseudo_label)
            
            # Case 2b: Stacked loser predictions (B, num_losers, H, W) - multiple losers
            elif len(loser_predictions.shape) == 4:
                B, num_losers, H, W = loser_predictions.shape
                
                # Expand pseudo-label to match the loser stack for batched MSE
                expanded_pseudo_label = best_pseudo_label.unsqueeze(1).expand(-1, num_losers, -1, -1)
                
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