"""
Dual-Scoring Adaptive Filtering (DS-AF) Judge - GPU-Accelerated Version
Evaluates predictions based on:
1. Boundary Consistency (S_boundary): Alignment with image edges
2. Contour Regularity (S_contour): Anatomical plausibility

CRITICAL FIXES:
- 100% PyTorch operations (GPU-accelerated)
- Handles logits (applies sigmoid internally)
- Vectorized operations (no Python loops)
- Soft boundaries (no hard thresholding)
- Stable for early training
- Compatible with SSL and KD
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualScoringJudge(nn.Module):
    """
    GPU-accelerated Dual-Scoring Judge for SSL and KD.
    
    All operations run on GPU using PyTorch, ensuring:
    - Fast execution (no CPU-GPU transfers)
    - Vectorized batch processing
    - Soft boundaries (no hard thresholding)
    - Stable for early training
    - Compatible with logit outputs
    """
    
    def __init__(self, boundary_weight=0.5, contour_weight=0.5, use_contour=True):
        super(DualScoringJudge, self).__init__()
        self.boundary_weight = boundary_weight
        self.contour_weight = contour_weight
        self.use_contour = use_contour  # Can disable contour for early training stability
        
        # Pre-compute Sobel kernels for edge detection (GPU tensors)
        self._init_sobel_kernels()
    
    def _init_sobel_kernels(self):
        """Initialize Sobel kernels for edge detection (GPU-compatible)"""
        # Sobel X kernel: [-1, 0, 1; -2, 0, 2; -1, 0, 1]
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # Sobel Y kernel: [-1, -2, -1; 0, 0, 0; 1, 2, 1]
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # Register as buffers (moved to device automatically)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def _prepare_predictions(self, predictions):
        """
        Standardizes input predictions to shape (B, num_models, H, W).
        CRITICAL: Handles logits - applies sigmoid internally.
        """
        if isinstance(predictions, list):
            stacked = []
            for pred in predictions:
                # Handle logits: apply sigmoid to convert to probabilities
                # All models now output logits, so we need to normalize them
                if len(pred.shape) == 4 and pred.shape[1] == 1:
                    # (B, 1, H, W) - squeeze channel dim
                    pred = pred.squeeze(1)  # (B, H, W)
                elif len(pred.shape) == 4 and pred.shape[1] != 1:
                    # Multi-channel, take first channel
                    pred = pred[:, 0, :, :]
                
                # Handle single image without batch dim
                if len(pred.shape) == 2:
                    pred = pred.unsqueeze(0)  # (1, H, W)
                
                stacked.append(pred)
            
            # Stack along the second dimension to get (B, 3, H, W)
            predictions = torch.stack(stacked, dim=1)
        
        # Handle cases where stacking resulted in (B, 3, 1, H, W)
        if len(predictions.shape) == 5 and predictions.shape[2] == 1:
            predictions = predictions.squeeze(2)
        
        if len(predictions.shape) != 4 or predictions.shape[1] not in [1, 3]:
            raise ValueError(f"Final prediction shape is unexpected: {predictions.shape}, expected (B, N, H, W)")
        
        return predictions
    
    def forward(self, predictions, images):
        """
        Forward pass: Compute quality scores for all predictions.
        
        Args:
            predictions: List of (B, 1, H, W) tensors (logits) or (B, N, H, W) tensor
            images: (B, C, H, W) input images
        
        Returns:
            scores: (B, num_models) quality scores
        """
        # Prepare predictions (handles logits internally)
        predictions = self._prepare_predictions(predictions)
        B, num_models, H, W = predictions.shape
        
        # CRITICAL: Convert logits to probabilities (all models output logits now)
        # Apply sigmoid to normalize logits to [0, 1] range
        predictions_prob = torch.sigmoid(predictions)  # (B, num_models, H, W)
        
        # CRITICAL FIX: Add light Gaussian smoothing to prevent judge collapse
        # Smoothing helps stabilize scores when predictions become slightly smoother
        # Use 1D Gaussian blur (applied per-channel) for efficiency
        if predictions_prob.device.type == 'cuda':
            # Use separable Gaussian filter for efficiency
            kernel_size = 5
            sigma = 1.0
            # Create 1D Gaussian kernel
            x = torch.arange(kernel_size, dtype=torch.float32, device=predictions_prob.device) - kernel_size // 2
            gaussian_1d = torch.exp(-0.5 * (x / sigma) ** 2)
            gaussian_1d = gaussian_1d / gaussian_1d.sum()
            gaussian_1d = gaussian_1d.view(1, 1, 1, kernel_size)
            
            # Apply separable Gaussian blur
            B, num_models, H, W = predictions_prob.shape
            pred_reshaped = predictions_prob.view(B * num_models, 1, H, W)
            # Horizontal blur
            pred_blurred = F.conv2d(pred_reshaped, gaussian_1d, padding=(0, kernel_size//2))
            # Vertical blur
            pred_blurred = F.conv2d(pred_blurred, gaussian_1d.transpose(-1, -2), padding=(kernel_size//2, 0))
            predictions_prob = pred_blurred.view(B, num_models, H, W)
        
        # Pre-process images for boundary consistency
        # Convert to grayscale if needed
        if images.shape[1] > 1:
            images_gray = images.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        else:
            images_gray = images
        
        # Normalize image to [0, 1] if needed
        if images_gray.max() > 1.0:
            images_gray = images_gray / 255.0
        
        # CRITICAL: Vectorized computation (no Python loops!)
        # Compute scores for all models and all samples in parallel
        
        # 1. Boundary Consistency (vectorized)
        boundary_scores = self._compute_boundary_consistency_vectorized(
            predictions_prob, images_gray
        )  # (B, num_models)
        
        # 2. Contour Regularity (vectorized, optional for stability)
        if self.use_contour:
            contour_scores = self._compute_contour_regularity_vectorized(
                predictions_prob
            )  # (B, num_models)
        else:
            # Disable contour for early training stability
            contour_scores = torch.ones_like(boundary_scores) * 0.5
        
        # 3. Combined Quality Score
        scores = (
            self.boundary_weight * boundary_scores +
            self.contour_weight * contour_scores
        )  # (B, num_models)
        
        # Clip to [0, 1]
        scores = torch.clamp(scores, 0.0, 1.0)
        
        return scores
    
    def _compute_boundary_consistency_vectorized(self, predictions_prob, images_gray):
        """
        Compute Boundary Consistency Score (S_boundary) - GPU-accelerated.
        
        CRITICAL: Uses soft boundaries (gradient magnitude) instead of hard thresholding.
        This is stable for early training and unlabeled data.
        
        Args:
            predictions_prob: (B, num_models, H, W) probability maps
            images_gray: (B, 1, H, W) grayscale images
        
        Returns:
            scores: (B, num_models) boundary consistency scores
        """
        B, num_models, H, W = predictions_prob.shape
        
        # 1. Compute image gradients (edges) using Sobel filters
        # images_gray is already (B, 1, H, W) - correct format for conv2d
        # No need to unsqueeze - conv2d expects (B, C, H, W)
        
        # CRITICAL: Ensure Sobel kernels are on the same device as images_gray
        # Registered buffers should automatically move, but ensure they're on the right device
        sobel_x = self.sobel_x.to(images_gray.device)
        sobel_y = self.sobel_y.to(images_gray.device)
        
        # Apply Sobel filters (already registered as buffers: (1, 1, 3, 3))
        # Compute gradients for all images in batch
        grad_x = F.conv2d(images_gray, sobel_x, padding=1)  # (B, 1, H, W)
        grad_y = F.conv2d(images_gray, sobel_y, padding=1)  # (B, 1, H, W)
        
        # Gradient magnitude
        gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)  # (B, 1, H, W)
        gradient_magnitude = gradient_magnitude.squeeze(1)  # (B, H, W)
        
        # Normalize gradient magnitude to [0, 1]
        grad_max = gradient_magnitude.view(B, -1).max(dim=1, keepdim=True)[0]  # (B, 1)
        grad_min = gradient_magnitude.view(B, -1).min(dim=1, keepdim=True)[0]  # (B, 1)
        grad_range = grad_max - grad_min + 1e-8
        gradient_magnitude_norm = (gradient_magnitude.unsqueeze(1) - grad_min.unsqueeze(-1).unsqueeze(-1)) / grad_range.unsqueeze(-1).unsqueeze(-1)  # (B, 1, H, W)
        gradient_magnitude_norm = gradient_magnitude_norm.squeeze(1)  # (B, H, W)
        
        # 2. Extract soft prediction boundaries (gradient of prediction)
        # CRITICAL: Use soft boundaries instead of hard thresholding
        # Compute gradient of prediction probability map
        pred_grad_x = self._compute_gradient_x(predictions_prob)  # (B, num_models, H, W)
        pred_grad_y = self._compute_gradient_y(predictions_prob)  # (B, num_models, H, W)
        pred_gradient_magnitude = torch.sqrt(pred_grad_x**2 + pred_grad_y**2 + 1e-8)  # (B, num_models, H, W)
        
        # Normalize prediction gradient
        pred_grad_max = pred_gradient_magnitude.view(B, num_models, -1).max(dim=2, keepdim=True)[0]  # (B, num_models, 1)
        pred_grad_min = pred_gradient_magnitude.view(B, num_models, -1).min(dim=2, keepdim=True)[0]  # (B, num_models, 1)
        pred_grad_range = pred_grad_max - pred_grad_min + 1e-8
        pred_gradient_norm = (pred_gradient_magnitude - pred_grad_min.unsqueeze(-1)) / pred_grad_range.unsqueeze(-1)  # (B, num_models, H, W)
        
        # 3. Compute alignment: weighted average of image gradient at prediction boundary locations
        # Use soft weighting: prediction gradient magnitude as weights
        boundary_weights = pred_gradient_norm  # (B, num_models, H, W)
        
        # Expand gradient_magnitude_norm for broadcasting
        gradient_expanded = gradient_magnitude_norm.unsqueeze(1).expand(-1, num_models, -1, -1)  # (B, num_models, H, W)
        
        # Weighted average: sum(gradient * boundary_weights) / sum(boundary_weights)
        numerator = (gradient_expanded * boundary_weights).view(B, num_models, -1).sum(dim=2)  # (B, num_models)
        denominator = boundary_weights.view(B, num_models, -1).sum(dim=2) + 1e-8  # (B, num_models)
        
        scores = numerator / denominator  # (B, num_models)
        
        # Clip to [0, 1]
        scores = torch.clamp(scores, 0.0, 1.0)
        
        return scores
    
    def _compute_contour_regularity_vectorized(self, predictions_prob):
        """
        Compute Contour Regularity Score (S_contour) - GPU-accelerated.
        
        CRITICAL: Simplified version for stability.
        Uses smoothness and compactness metrics computed on GPU.
        
        Args:
            predictions_prob: (B, num_models, H, W) probability maps
        
        Returns:
            scores: (B, num_models) contour regularity scores
        """
        B, num_models, H, W = predictions_prob.shape
        
        # 1. Smoothness Score: Variance of Laplacian (lower = smoother)
        # Compute Laplacian using convolution
        laplacian_kernel = torch.tensor([[0, -1, 0],
                                         [-1, 4, -1],
                                         [0, -1, 0]], dtype=torch.float32, device=predictions_prob.device)
        laplacian_kernel = laplacian_kernel.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1, 1, 1, 3, 3)
        
        # Reshape for batch convolution
        pred_reshaped = predictions_prob.view(B * num_models, 1, H, W)  # (B*num_models, 1, H, W)
        
        # Apply Laplacian
        laplacian = F.conv2d(pred_reshaped, laplacian_kernel.squeeze(0), padding=1)  # (B*num_models, 1, H, W)
        laplacian = laplacian.view(B, num_models, H, W)  # (B, num_models, H, W)
        
        # Compute variance (lower variance = smoother = better)
        laplacian_var = laplacian.view(B, num_models, -1).var(dim=2)  # (B, num_models)
        
        # Convert variance to smoothness score (exponential decay)
        smoothness_score = torch.exp(-laplacian_var / 0.1)  # Normalization factor
        
        # 2. Compactness Score: Area / Perimeter ratio (simplified)
        # Use prediction area and perimeter approximation
        # Area: sum of probabilities
        area = predictions_prob.view(B, num_models, -1).sum(dim=2)  # (B, num_models)
        
        # Perimeter: sum of boundary pixels (gradient magnitude > threshold)
        pred_grad_x = self._compute_gradient_x(predictions_prob)  # (B, num_models, H, W)
        pred_grad_y = self._compute_gradient_y(predictions_prob)  # (B, num_models, H, W)
        pred_gradient_magnitude = torch.sqrt(pred_grad_x**2 + pred_grad_y**2 + 1e-8)  # (B, num_models, H, W)
        
        # Perimeter approximation: count pixels with significant gradient
        perimeter = (pred_gradient_magnitude > 0.1).float().view(B, num_models, -1).sum(dim=2)  # (B, num_models)
        
        # Compactness: 4*pi*area / perimeter^2 (Circle = 1)
        # Add small epsilon to avoid division by zero
        compactness = 4 * 3.14159 * area / (perimeter**2 + 1e-8)  # (B, num_models)
        
        # Clip compactness to [0, 1] (circle = 1, elongated shapes < 1)
        compactness = torch.clamp(compactness, 0.0, 1.0)
        
        # 3. Combined Score
        score = 0.7 * smoothness_score + 0.3 * compactness  # (B, num_models)
        
        # Clip to [0, 1]
        score = torch.clamp(score, 0.0, 1.0)
        
        return score
    
    def _compute_gradient_x(self, tensor):
        """Compute gradient in X direction using finite differences"""
        # Forward difference: tensor[:, :, :, 1:] - tensor[:, :, :, :-1]
        grad = torch.zeros_like(tensor)
        grad[:, :, :, :-1] = tensor[:, :, :, 1:] - tensor[:, :, :, :-1]
        return grad
    
    def _compute_gradient_y(self, tensor):
        """Compute gradient in Y direction using finite differences"""
        # Forward difference: tensor[:, :, 1:, :] - tensor[:, :, :-1, :]
        grad = torch.zeros_like(tensor)
        grad[:, :, :-1, :] = tensor[:, :, 1:, :] - tensor[:, :, :-1, :]
        return grad
    
    def select_best(self, scores):
        """
        Select the best student based on scores.
        
        Args:
            scores: Quality scores tensor of shape (B, num_models)
        
        Returns:
            best_indices: Indices of best students, shape (B,)
            best_scores: Best scores, shape (B,)
        """
        best_scores, best_indices = torch.max(scores, dim=1)
        return best_indices, best_scores
