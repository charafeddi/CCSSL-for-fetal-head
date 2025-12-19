"""
Geom-Aware U-Net for Student C
Architecture: U-Net with internal Shape Attention
Key Feature: Uses an auxiliary 'Shape Branch' to gate features, forcing the model
             to prioritize boundary definition implicitly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet import DoubleConv, Down


class UpBlock(nn.Module):
    """U-Net upsampling block with skip connection"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class GeomAwareUNet(nn.Module):
    """
    Geometry-Aware U-Net for Student C
    Uses shape attention mechanism to prioritize boundary definition
    """
    
    def __init__(self, n_channels=3, n_classes=1, bilinear=False):
        super(GeomAwareUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.last_decoder_features = None

        # --- Standard U-Net Encoder ---
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        # --- Standard U-Net Decoder ---
        self.up1 = UpBlock(1024, 512 // factor, bilinear)
        self.up2 = UpBlock(512, 256 // factor, bilinear)
        self.up3 = UpBlock(256, 128 // factor, bilinear)
        self.up4 = UpBlock(128, 64, bilinear)
        
        # --- The Geometry Awareness Module (Shape Attention) ---
        # 1. Shape Stream: Tries to extract edges/boundaries from the rich features
        # CRITICAL FIX: Remove sigmoid from shape branch to reduce early training noise
        # Apply sigmoid only when needed (in forward pass for gating)
        self.shape_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1)
            # No sigmoid here - will apply in forward for stability
        )
        
        # 2. Final Segmentation Head
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)  # Output features (Batch, 64, H, W)
        
        # --- Geometry Awareness Logic ---
        
        # 1. Predict the Shape/Boundary Map internally (logits)
        shape_logits = self.shape_conv(x)
        
        # 2. Apply sigmoid to shape map for gating (but with temperature to reduce early noise)
        # CRITICAL FIX: Use temperature scaling to reduce noise early in training
        # Higher temperature = smoother, less noisy shape map
        shape_temp = 2.0  # Temperature for shape map (higher = smoother)
        shape_map = torch.sigmoid(shape_logits / shape_temp)
        
        # 3. Shape Attention: "Gate" the features using the shape map.
        # We enhance features where the model thinks there is a boundary/shape.
        # CRITICAL FIX: Use additive residual instead of multiplicative to reduce gradient noise
        # Logic: original_features + (original_features * shape_map * small_weight)
        # This creates a residual connection weighted by geometric certainty.
        shape_weight = 0.3  # Reduce shape map influence early (prevents noise amplification)
        x_enhanced = x + (x * shape_map * shape_weight)
        self.last_decoder_features = x_enhanced
        
        # 3. Final Prediction based on Enhanced Features
        # CRITICAL FIX: Output logits (not sigmoid) for proper SSL and KD
        # Sigmoid will be applied in loss functions
        logits = self.outc(x_enhanced)
        
        return logits
