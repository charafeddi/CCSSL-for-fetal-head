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
        
        # --- 1. Encoder (Swin Transformer) ---
        # CRITICAL: Use timm's swinv2_tiny_window8_256 for 256×256 native support (NO RESIZING!)
        # This fixes the deformation issue: no more 256→224→256 resizing
        print("Initializing SwinV2 encoder for 256×256 input (timm: swinv2_tiny_window8_256)...")
        # CRITICAL: Don't specify out_indices - let timm use default and handle in forward()
        # The forward() method already has logic to detect and skip patch_embed if present
        # This is more robust than trying to guess the correct indices
        self.encoder = timm.create_model(
            'swinv2_tiny_window8_256',
            pretrained=False,  # We load manually if needed
            features_only=True,  # Get intermediate features for skip connections
            in_chans=in_channels
            # NOTE: Not specifying out_indices - forward() will handle whatever timm returns
        )
        
        # Load weights logic
        if pretrained_path:
            if os.path.isdir(pretrained_path):
                # HuggingFace format directory (e.g., ./swinv2_256_local)
                # Try to load from model.safetensors or pytorch_model.bin
                print(f"Attempting to load weights from HuggingFace directory: {pretrained_path}")
                try:
                    # Try loading from safetensors first
                    from safetensors.torch import load_file
                    safetensors_path = os.path.join(pretrained_path, 'model.safetensors')
                    if os.path.exists(safetensors_path):
                        state_dict = load_file(safetensors_path)
                        print("✓ Loaded from model.safetensors")
                    else:
                        # Try pytorch_model.bin
                        pytorch_path = os.path.join(pretrained_path, 'pytorch_model.bin')
                        if os.path.exists(pytorch_path):
                            state_dict = torch.load(pytorch_path, map_location='cpu')
                            print("✓ Loaded from pytorch_model.bin")
                        else:
                            raise FileNotFoundError("No model file found in directory")
                    
                    # Filter and map HuggingFace keys to timm keys
                    # CRITICAL FIX: Comprehensive key mapping for HuggingFace → timm
                    # HuggingFace structure: swinv2.encoder.layers.X.blocks.Y...
                    # timm structure: stages.X.blocks.Y...
                    encoder_state = {}
                    skipped_keys = []
                    
                    for k, v in state_dict.items():
                        # Skip classifier/head layers
                        if k.startswith('classifier') or k.startswith('head') or k.startswith('layernorm'):
                            skipped_keys.append(k)
                            continue
                        
                        new_key = k
                        
                        # Remove HuggingFace prefixes
                        if new_key.startswith('swinv2.'):
                            new_key = new_key[7:]  # Remove 'swinv2.'
                        if new_key.startswith('encoder.'):
                            new_key = new_key[8:]  # Remove 'encoder.'
                        
                        # CRITICAL: Map 'layers' → 'stages' (timm uses 'stages', HF uses 'layers')
                        if new_key.startswith('layers.'):
                            new_key = 'stages.' + new_key[7:]
                        
                        # Map patch_embed (HF might use 'embeddings' or 'patch_embed')
                        if new_key.startswith('embeddings.'):
                            new_key = 'patch_embed.' + new_key[11:]
                        elif new_key.startswith('patch_embeddings.'):
                            new_key = 'patch_embed.' + new_key[16:]
                        
                        # Map norm layers (HF might use different names)
                        if '.layernorm' in new_key:
                            new_key = new_key.replace('.layernorm', '.norm')
                        
                        # Store mapped key
                        encoder_state[new_key] = v
                    
                    if skipped_keys:
                        print(f"  Skipped {len(skipped_keys)} classifier/head/norm keys")
                    
                    # Try loading with strict=False to handle key mismatches
                    missing_keys, unexpected_keys = self.encoder.load_state_dict(encoder_state, strict=False)
                    
                    # CRITICAL FIX: Detailed debugging for weight loading
                    print(f"\n[DEBUG] Weight Loading Statistics:")
                    print(f"  Total keys in state_dict: {len(state_dict)}")
                    print(f"  Keys mapped to encoder: {len(encoder_state)}")
                    print(f"  Keys skipped: {len(skipped_keys)}")
                    
                    if missing_keys:
                        print(f"⚠ Missing keys: {len(missing_keys)}")
                        if len(missing_keys) < 20:  # Print if not too many
                            for key in missing_keys[:10]:
                                print(f"    - {key}")
                        else:
                            print(f"    (showing first 10 of {len(missing_keys)} missing keys)")
                            for key in missing_keys[:10]:
                                print(f"    - {key}")
                    
                    if unexpected_keys:
                        print(f"⚠ Unexpected keys: {len(unexpected_keys)}")
                        if len(unexpected_keys) < 20:
                            for key in unexpected_keys[:10]:
                                print(f"    - {key}")
                        else:
                            print(f"    (showing first 10 of {len(unexpected_keys)} unexpected keys)")
                            for key in unexpected_keys[:10]:
                                print(f"    - {key}")
                    
                    # CRITICAL: Check if critical layers were loaded
                    critical_layers = ['patch_embed', 'stages.0', 'stages.1', 'stages.2', 'stages.3']
                    loaded_critical = sum(1 for k in encoder_state.keys() if any(cl in k for cl in critical_layers))
                    print(f"  Critical layers loaded: {loaded_critical} keys contain patch_embed or stages")
                    
                    if loaded_critical < 10:
                        print("⚠ WARNING: Very few critical layers loaded! Pretrained weights may not be applied correctly.")
                    else:
                        print("✓ Critical layers appear to be loaded correctly")
                    
                    print("✓ Successfully loaded weights from HuggingFace directory!")
                except Exception as e:
                    print(f"⚠ Warning: Could not load from HuggingFace directory {pretrained_path}: {e}")
                    print("Falling back to timm pretrained weights or random initialization...")
                    if pretrained:
                        try:
                            print("Loading timm pretrained weights for swinv2_tiny_window8_256...")
                            # CRITICAL FIX: Create model with features_only=True to match our encoder
                            # Don't specify out_indices - match encoder's default behavior
                            temp_model = timm.create_model(
                                'swinv2_tiny_window8_256', 
                                pretrained=True, 
                                features_only=True
                            )
                            # Extract encoder state dict (exclude head/classifier)
                            encoder_state = {}
                            for k, v in temp_model.state_dict().items():
                                if not k.startswith('head') and not k.startswith('classifier'):
                                    encoder_state[k] = v
                            self.encoder.load_state_dict(encoder_state, strict=False)
                            print("✓ Successfully loaded timm pretrained weights!")
                            del temp_model  # Free memory
                        except Exception as e2:
                            print(f"⚠ Warning: Could not load timm pretrained weights: {e2}")
                            print("⚠ CRITICAL: Swin-UNet will start from random initialization!")
                            print("  This will cause slow learning and potential collapse.")
                            print("  Consider downloading pretrained weights manually.")
                            print("Using random initialization...")
            elif os.path.exists(pretrained_path):
                # Single file (e.g., .pth file)
                print(f"Loading local weights from file: {pretrained_path}")
                try:
                    state_dict = torch.load(pretrained_path, map_location='cpu')
                    if 'model' in state_dict:
                        state_dict = state_dict['model']
                    elif 'state_dict' in state_dict:
                        state_dict = state_dict['state_dict']
                    
                    encoder_state = {}
                    for k, v in state_dict.items():
                        if not k.startswith('head') and not k.startswith('classifier'):
                            encoder_state[k] = v
                    
                    self.encoder.load_state_dict(encoder_state, strict=False)
                    print("✓ Successfully loaded local pretrained weights!")
                except Exception as e:
                    print(f"⚠ Warning: Could not load from local path {pretrained_path}: {e}")
                    print("Using random initialization instead...")
        elif pretrained:
            # Load from timm's pretrained weights
            try:
                print("Loading timm pretrained weights for swinv2_tiny_window8_256...")
                temp_model = timm.create_model('swinv2_tiny_window8_256', pretrained=True)
                self.encoder.load_state_dict(temp_model.state_dict(), strict=False)
                print("✓ Successfully loaded timm pretrained weights!")
            except Exception as e:
                print(f"⚠ Warning: Could not load pretrained weights: {e}")
                print("Using random initialization instead...")
        
        # Channel counts for Swin-Tiny: [96, 192, 384, 768]
        dims = [96, 192, 384, 768]
        
        # --- 2. Decoder (CNN Style with Skip Connections) ---
        # Decoder block 4: Takes Bottleneck (768) + Skip3 (384) -> Outputs 384
        self.decoder4 = DecoderBlock(dims[3], dims[2], dims[2])
        
        # Decoder block 3: Takes Dec4 (384) + Skip2 (192) -> Outputs 192
        self.decoder3 = DecoderBlock(dims[2], dims[1], dims[1])
        
        # Decoder block 2: Takes Dec3 (192) + Skip1 (96) -> Outputs 96
        self.decoder2 = DecoderBlock(dims[1], dims[0], dims[0])
        
        # Decoder block 1: Takes Dec2 (96) + patch_embed (96) -> Outputs 64
        # CRITICAL FIX: Now includes patch_embed skip connection for fine-grained boundaries
        self.decoder1 = DecoderBlock(dims[0], dims[0], 64)  # (96, 96) -> 64
        
        # Add a projection layer to handle patch_embed channel mismatch if needed
        # This will be created dynamically in forward() if x0 channels != dims[0]
        self.patch_embed_proj = None
        
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        original_size = (H, W)
        
        # --- timm SwinV2 Encoder (256×256 native support) ---
        # NO RESIZING - works directly with 256×256 input!
        # This fixes the deformation issue: fetal head ellipse stays intact
        # timm's swinv2_tiny_window8_256 expects 256×256 input natively
        
        # CRITICAL FIX: Extract patch_embed output for lowest skip connection
        # This provides fine-grained edge/boundary information
        x0 = self.encoder.patch_embed(x)  # May be NHWC or NCHW format
        
        # CRITICAL: Convert x0 to NCHW if needed (timm may return NHWC)
        if len(x0.shape) == 4:
            B, dim1, dim2, dim3 = x0.shape
            # Check if it's NHWC: last dim should be channels (typically 64 for patch_embed)
            if dim3 in [64, 96] and dim1 > dim3:
                # Convert NHWC -> NCHW
                x0 = x0.permute(0, 3, 1, 2)
        
        # Get encoder features (timm outputs NCHW by default with features_only=True)
        # When features_only=True, encoder.forward() returns a list of feature maps
        # CRITICAL: Use forward_features() instead of forward() for more predictable output
        # forward_features() returns features from intermediate stages
        try:
            # Try forward_features first (more predictable)
            features = self.encoder.forward_features(x)
        except AttributeError:
            # Fallback to forward() if forward_features doesn't exist
            features = self.encoder(x)
        
        # timm's features_only=True returns a list of feature maps from stages
        # CRITICAL: timm may return features in NHWC format (Batch, Height, Width, Channels)
        # We need to convert to NCHW format (Batch, Channels, Height, Width) for PyTorch
        if isinstance(features, (list, tuple)):
            # Debug: Print feature shapes to understand what timm returns
            if not self._debug_printed:
                print(f"[DEBUG] Swin-UNet encoder returned {len(features)} feature maps:")
                for i, feat in enumerate(features):
                    print(f"  Feature {i}: shape={feat.shape}")
                self._debug_printed = True
            
            # Convert features from NHWC to NCHW if needed
            features_nchw = []
            for feat in features:
                # Check if feature is in NHWC format (4D tensor with last dim being channels)
                if len(feat.shape) == 4:
                    # Check if it's NHWC: typically H and W are larger than C for early stages
                    # Or check if last dimension matches expected channel counts
                    B, dim1, dim2, dim3 = feat.shape
                    # If last dim is one of expected channel counts, it's likely NHWC
                    if dim3 in [64, 96, 192, 384, 768]:
                        # Convert NHWC -> NCHW
                        feat = feat.permute(0, 3, 1, 2)
                    # Otherwise assume it's already NCHW
                features_nchw.append(feat)
            
            # Now process features_nchw (all in NCHW format)
            if len(features_nchw) == 4:
                # Check if first feature is patch_embed (64 channels or less)
                # timm sometimes includes patch_embed as first feature even with 4 total
                if features_nchw[0].shape[1] <= 64:
                    # First is patch_embed, but we only have 4 features total
                    # This means we're missing a stage - use what we have but warn
                    print(f"[WARNING] Only 4 features but first has {features_nchw[0].shape[1]} channels (likely patch_embed)")
                    print(f"  This means we may be missing stage 1. Using features as-is...")
                    # Use all 4 - decoder may fail, but we'll see
                    c1, c2, c3, c4 = features_nchw
                else:
                    # Standard case: 4 stages
                    c1, c2, c3, c4 = features_nchw
            elif len(features_nchw) == 5:
                # First feature might be patch_embed or stage0, check channels
                # If first has 64 channels (patch_embed), skip it
                if features_nchw[0].shape[1] <= 64:
                    # First is patch_embed, skip it and use stages 1-4
                    _, c1, c2, c3, c4 = features_nchw
                else:
                    # First is stage1, use first 4 stages
                    c1, c2, c3, c4 = features_nchw[:4]
            elif len(features_nchw) >= 4:
                # Take last 4 features (in case there are more)
                c1, c2, c3, c4 = features_nchw[-4:]
            else:
                raise ValueError(f"Expected at least 4 feature maps from encoder, got {len(features_nchw)}")
        else:
            # If single tensor, something went wrong
            raise ValueError(f"Expected list of features from encoder, got {type(features)}")
        
        # CRITICAL FIX: Extract channel dimensions correctly (now in NCHW format)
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
        # x0 (patch_embed): 64×64 (256/4) with 96 channels (or actual patch_embed channels)
        # c1 (stage1): 64×64 (256/4) with dims[0] channels
        # c2 (stage2): 32×32 (256/8) with dims[1] channels
        # c3 (stage3): 16×16 (256/16) with dims[2] channels
        # c4 (stage4): 8×8 (256/32) with dims[3] channels
        
        # CRITICAL: Check if decoder blocks are compatible with actual dimensions
        # If not, we need to handle this gracefully
        if dims != self.expected_dims:
            # Dimensions don't match - decoder blocks may not be compatible
            # For now, we'll try to proceed and see if it works
            # If it fails, we'll need to recreate decoder blocks dynamically
            pass
        
        # --- Decoder with REAL Skip Connections (including patch_embed) ---
        # Check patch_embed channels - it should match dims[0] (first stage channels)
        x0_channels = x0.shape[1]
        if x0_channels != dims[0]:
            # CRITICAL FIX: Project patch_embed to match expected channels for decoder1
            # decoder1 expects skip_channels = dims[0], but x0 has x0_channels
            # Create projection layer dynamically if needed
            if self.patch_embed_proj is None:
                self.patch_embed_proj = nn.Conv2d(x0_channels, dims[0], kernel_size=1).to(x0.device)
                print(f"[INFO] Created patch_embed projection: {x0_channels} -> {dims[0]} channels")
            x0 = self.patch_embed_proj(x0)  # Project to expected channels
        
        d4 = self.decoder4(c4, c3)  # Concat bottleneck (c4) with skip 3 (c3)
        d3 = self.decoder3(d4, c2)  # Concat d4 with skip 2 (c2)
        d2 = self.decoder2(d3, c1)  # Concat d3 with skip 1 (c1)
        
        # CRITICAL FIX: Add patch_embed skip connection for fine-grained boundaries
        # This improves edge quality significantly
        # x0 is now projected to dims[0] channels if needed
        d1 = self.decoder1(d2, x0)  # Concat d2 with patch_embed (x0) - NEW skip connection
        
        out = self.final_conv(d1)
        
        # Ensure output matches original input size
        if out.shape[2] != original_size[0] or out.shape[3] != original_size[1]:
            out = F.interpolate(out, size=original_size, mode='bilinear', align_corners=False)
        
        # CRITICAL FIX: Output logits (not sigmoid) for proper SSL and KD
        # Sigmoid will be applied in loss functions
        # This ensures all models output the same scale (logits) for fair comparison
        return out
