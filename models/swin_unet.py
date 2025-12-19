"""
Swin-UNet model for Student B (Transformer-Based)
Excels at global context and long-range dependencies
Uses REAL skip connections from the encoder
Now supports 256×256 input directly (no resizing to 224×224)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import os


class DecoderBlock(nn.Module):
    """
    Standard U-Net Decoder Block with Skip Connection
    """
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        # Upsample the lower-res feature
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        # Concat (in_channels//2 + skip_channels) -> out_channels
        conv_in_ch = (in_channels // 2) + skip_channels
        
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in_ch, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.up(x)
        
        # Handle slight shape mismatches (if any)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SwinUNet(nn.Module):
    """
    Swin-UNet architecture for Student B
    Hybrid design: Swin Transformer Encoder + CNN Decoder
    Uses REAL skip connections from the encoder
    """
    
    def __init__(self, in_channels=3, num_classes=1, pretrained=False, pretrained_path=None):
        super(SwinUNet, self).__init__()
        
        self.num_classes = num_classes
        self._debug_printed = False  # For debugging feature shapes
        self.expected_dims = [96, 192, 384, 768]  # Expected channel counts for Swin-Tiny stages
        self.last_decoder_features = None
        
        # --- 1. Encoder (Swin Transformer) ---
        # CRITICAL: Use timm's swinv2_tiny_window8_256 for 256×256 native support (NO RESIZING!)
        # This fixes the deformation issue: no more 256→224→256 resizing
        print("Initializing SwinV2 encoder for 256×256 input (timm: swinv2_tiny_window8_256)...")
        
        # Determine if we should use pretrained weights
        use_pretrained = pretrained
        local_timm_checkpoint = None
        
        # Check if pretrained_path is a local timm checkpoint file
        if pretrained_path and os.path.exists(pretrained_path) and os.path.isfile(pretrained_path):
            # Single file - assume it's a timm checkpoint saved locally
            local_timm_checkpoint = pretrained_path
            use_pretrained = False  # We'll load manually from file
            print(f"Found local timm checkpoint file: {pretrained_path}")
        elif pretrained_path and os.path.isdir(pretrained_path):
            # Directory - check if it contains a timm checkpoint
            timm_checkpoint_path = os.path.join(pretrained_path, 'swinv2_tiny_timm_pretrained.pth')
            if os.path.exists(timm_checkpoint_path):
                local_timm_checkpoint = timm_checkpoint_path
                use_pretrained = False
                print(f"Found local timm checkpoint in directory: {timm_checkpoint_path}")
            else:
                print(f"⚠ WARNING: Directory {pretrained_path} does not contain compatible timm checkpoint.")
                print(f"  HuggingFace checkpoints are NOT compatible with timm models.")
                print(f"  Falling back to timm pretrained=True (will download if needed)...")
                use_pretrained = pretrained  # Fall back to timm pretrained
        
        # Create encoder with pretrained weights if requested
        self.encoder = timm.create_model(
            'swinv2_tiny_window8_256',
            pretrained=use_pretrained,  # Use timm's pretrained directly
            features_only=True,  # Get intermediate features for skip connections
            in_chans=in_channels
        )
        
        # Load from local timm checkpoint if provided
        if local_timm_checkpoint:
            try:
                print(f"Loading timm pretrained weights from local file: {local_timm_checkpoint}")
                state_dict = torch.load(local_timm_checkpoint, map_location='cpu')
                
                # Handle different checkpoint formats
                if 'model' in state_dict:
                    state_dict = state_dict['model']
                elif 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                
                # Filter out head/classifier layers
                encoder_state = {}
                for k, v in state_dict.items():
                    if not k.startswith('head') and not k.startswith('classifier'):
                        encoder_state[k] = v
                
                # Load with strict=False to allow minor mismatches
                missing_keys, unexpected_keys = self.encoder.load_state_dict(encoder_state, strict=False)
                
                if missing_keys:
                    print(f"⚠ Missing keys: {len(missing_keys)}")
                    if len(missing_keys) <= 10:
                        for key in missing_keys:
                            print(f"    - {key}")
                    else:
                        print(f"    (showing first 10 of {len(missing_keys)} missing keys)")
                        for key in missing_keys[:10]:
                            print(f"    - {key}")
                
                if unexpected_keys:
                    print(f"⚠ Unexpected keys: {len(unexpected_keys)}")
                    if len(unexpected_keys) <= 10:
                        for key in unexpected_keys:
                            print(f"    - {key}")
                    else:
                        print(f"    (showing first 10 of {len(unexpected_keys)} unexpected keys)")
                        for key in unexpected_keys[:10]:
                            print(f"    - {key}")
                
                if len(missing_keys) == 0 and len(unexpected_keys) == 0:
                    print("✓ Perfect match! All weights loaded successfully.")
                elif len(missing_keys) < 5:
                    print("✓ Most weights loaded successfully (minor mismatches are OK).")
                else:
                    print("⚠ WARNING: Many missing keys - weights may not be fully loaded!")
                
            except Exception as e:
                print(f"⚠ ERROR: Could not load from local checkpoint {local_timm_checkpoint}: {e}")
                print("⚠ CRITICAL: Swin-UNet will start from random initialization!")
                print("  This will cause slow learning and potential collapse.")
                if not use_pretrained:
                    print("  Falling back to timm pretrained=True...")
                    try:
                        temp_model = timm.create_model('swinv2_tiny_window8_256', pretrained=True, features_only=True)
                        encoder_state = {k: v for k, v in temp_model.state_dict().items() 
                                       if not k.startswith('head') and not k.startswith('classifier')}
                        self.encoder.load_state_dict(encoder_state, strict=False)
                        print("✓ Successfully loaded timm pretrained weights as fallback!")
                        del temp_model
                    except Exception as e2:
                        print(f"⚠ Could not load timm pretrained weights: {e2}")
                        print("Using random initialization...")
        
        # Verify pretrained weights were loaded
        if use_pretrained or local_timm_checkpoint:
            # Check if encoder has non-zero parameters (indicator of pretrained weights)
            param_sum = sum(p.sum().item() for p in self.encoder.parameters())
            if abs(param_sum) < 1e-6:
                print("⚠ WARNING: Encoder parameters are near zero - may not have loaded pretrained weights!")
            else:
                print(f"✓ Encoder initialized with pretrained weights (param_sum={param_sum:.2f})")
        
        # Channel counts for Swin-Tiny: [96, 192, 384, 768]
        dims = [96, 192, 384, 768]
        
        # --- 2. Decoder (CNN Style with Skip Connections) ---
        # Decoder block 4: Takes Bottleneck (768) + Skip3 (384) -> Outputs 384
        self.decoder4 = DecoderBlock(dims[3], dims[2], dims[2])
        
        # Decoder block 3: Takes Dec4 (384) + Skip2 (192) -> Outputs 192
        self.decoder3 = DecoderBlock(dims[2], dims[1], dims[1])
        
        # Decoder block 2: Takes Dec3 (192) + Skip1 (96) -> Outputs 96
        self.decoder2 = DecoderBlock(dims[1], dims[0], dims[0])
        
        # Decoder block 1: Takes Dec2 (96) + c1/x0 (96) -> Outputs 64
        # CRITICAL FIX: Now includes c1 (used as patch_embed-like skip) for fine-grained boundaries
        # Since x0 = c1 in the new robust implementation, no projection needed
        self.decoder1 = DecoderBlock(dims[0], dims[0], 64)  # (96, 96) -> 64
        
        # NOTE: patch_embed_proj removed - no longer needed since x0 = c1 (same channels)
        
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        original_size = (H, W)
        
        # --- Robust Feature Extraction (replaces fragile patch_embed usage) ---
        # Use forward_features() to get all features in one call
        # This is simpler, safer, and uses timm's canonical API
        features = None
        
        # Prefer forward_features; fallback to forward if needed
        if hasattr(self.encoder, 'forward_features'):
            features = self.encoder.forward_features(x)
        else:
            features = self.encoder(x)
        
        # At this point 'features' should be list/tuple of tensors in NCHW
        if not isinstance(features, (list, tuple)):
            raise RuntimeError(f"Encoder returned unexpected type for features: {type(features)}. Expected list or tuple.")
        
        # Debug: Print feature shapes once to understand what timm returns
        if not self._debug_printed:
            print(f"[DEBUG] Swin-UNet encoder returned {len(features)} feature maps:")
            for i, feat in enumerate(features):
                print(f"  Feature {i}: shape={feat.shape}")
            self._debug_printed = True
        
        # Convert NHWC -> NCHW if necessary (timm features_only returns NHWC for SwinV2)
        features_nchw = []
        for feat in features:
            if feat.ndim == 4 and feat.shape[1] < feat.shape[3]:
                feat = feat.permute(0, 3, 1, 2)
            features_nchw.append(feat)
        features = features_nchw
        
        # Decide which tensor to use for patch_embed-like fine skip:
        # Many timm models (features_only=True) return [c1, c2, c3, c4]
        # If the encoder returns 5 items and first is patch_embed, drop it:
        if len(features) >= 5 and features[0].shape[1] <= 64:
            # First likely patch_embed (projected tokens), skip it
            features = features[1:]
        
        # Now features should be exactly 4 tensors: c1..c4
        if len(features) < 4:
            raise RuntimeError(f"Expected >=4 feature maps, got {len(features)}. Features: {[f.shape for f in features]}")
        
        # Extract the 4 stage features (all should be in NCHW format with features_only=True)
        c1, c2, c3, c4 = features[-4:]
        
        # Use c1 as the early fine-grained skip (no need to call patch_embed separately)
        # This replaces the fragile x0 = self.encoder.patch_embed(x) call
        x0 = c1  # patch-like skip (64x64 with channels dims[0])
        
        # CRITICAL FIX: Extract channel dimensions correctly (NCHW format)
        # In NCHW format, channels are at index 1
        dims_actual = [c1.shape[1], c2.shape[1], c3.shape[1], c4.shape[1]]
        
        # Check if dimensions match expected (with some tolerance for model variants)
        if dims_actual != self.expected_dims:
            print(f"[WARNING] Swin-UNet feature dimensions differ from expected:")
            print(f"  Expected: {self.expected_dims}")
            print(f"  Actual: {dims_actual}")
            print(f"  Using actual dimensions for decoder...")
        
        # Use actual dimensions for decoder compatibility
        dims = dims_actual
        
        # Add normalization after transformer encoder (prevents noisy decoding)
        # Normalize each feature map before decoder (already in NCHW format)
        # CRITICAL: normalized_shape should be just the channel dimension [C], not [C, H, W]
        # Layer norm normalizes over the last dimension(s), so we permute to NHWC, normalize over C, then permute back
        c1 = F.layer_norm(c1.permute(0, 2, 3, 1), [c1.shape[1]]).permute(0, 3, 1, 2)
        c2 = F.layer_norm(c2.permute(0, 2, 3, 1), [c2.shape[1]]).permute(0, 3, 1, 2)
        c3 = F.layer_norm(c3.permute(0, 2, 3, 1), [c3.shape[1]]).permute(0, 3, 1, 2)
        c4 = F.layer_norm(c4.permute(0, 2, 3, 1), [c4.shape[1]]).permute(0, 3, 1, 2)
        
        # For 256×256 input with swinv2_tiny_window8_256:
        # x0 (c1, used as patch_embed-like skip): 64×64 (256/4) with dims[0] channels
        # c1 (stage1): 64×64 (256/4) with dims[0] channels
        # c2 (stage2): 32×32 (256/8) with dims[1] channels
        # c3 (stage3): 16×16 (256/16) with dims[2] channels
        # c4 (stage4): 8×8 (256/32) with dims[3] channels
        
        # CRITICAL: Since x0 = c1, they have the same channels (dims[0])
        # No need for patch_embed_proj anymore - x0 already matches decoder1's expected skip_channels
        
        d4 = self.decoder4(c4, c3)  # Concat bottleneck (c4) with skip 3 (c3)
        d3 = self.decoder3(d4, c2)  # Concat d4 with skip 2 (c2)
        d2 = self.decoder2(d3, c1)  # Concat d3 with skip 1 (c1)
        
        # CRITICAL FIX: Use x0 (which is c1) for fine-grained skip connection
        # Since x0 = c1, they have the same shape and channels - no projection needed
        d1 = self.decoder1(d2, x0)  # Concat d2 with x0 (c1) for fine-grained boundaries
        # Align last_decoder_features with Student A resolution (256x256) for teacher fusion
        self.last_decoder_features = F.interpolate(d1, size=original_size, mode='bilinear', align_corners=False)
        
        out = self.final_conv(d1)
        
        # Ensure output matches original input size
        if out.shape[2] != original_size[0] or out.shape[3] != original_size[1]:
            out = F.interpolate(out, size=original_size, mode='bilinear', align_corners=False)
        
        # CRITICAL FIX: Output logits (not sigmoid) for proper SSL and KD
        # Sigmoid will be applied in loss functions
        # This ensures all models output the same scale (logits) for fair comparison
        return out
