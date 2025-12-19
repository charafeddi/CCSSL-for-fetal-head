"""
Cross-Attention Teacher Network (CATN)
--------------------------------------
The teacher has its own encoder-decoder backbone and selectively fuses student
features through learnable cross-attention modules. This allows the teacher to
leverage the strengths of heterogeneous students while still learning from
supervised data independently.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import DoubleConv, Down, Up


class CrossAttention2D(nn.Module):
    """
    Multi-head cross-attention where student features (KV) are first aligned to the
    teacher channel dimension to avoid degenerate attention.
    
    FIXES for dead attention:
    - Pre-attention normalization to prevent logit explosion
    - Lower initialization gain for Q/K projections
    - Softmax temperature to prevent collapse
    """

    def __init__(self, dim_q, dim_kv, num_heads=4, attn_temp=2.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = max(1, dim_q // num_heads)
        total_dim = self.num_heads * self.head_dim
        self.attn_temp = attn_temp  # Softmax temperature to prevent collapse

        # Pre-attention normalization to prevent feature magnitude explosion
        self.pre_norm_q = nn.GroupNorm(num_groups=min(32, dim_q), num_channels=dim_q)
        self.pre_norm_kv = nn.GroupNorm(num_groups=min(32, dim_q), num_channels=dim_q)

        self.align_kv = nn.Conv2d(dim_kv, dim_q, kernel_size=1, bias=False)
        self.to_q = nn.Conv2d(dim_q, total_dim, kernel_size=1, bias=False)
        self.to_k = nn.Conv2d(dim_q, total_dim, kernel_size=1, bias=False)
        self.to_v = nn.Conv2d(dim_q, total_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(total_dim, dim_q, kernel_size=1, bias=False)

        self.scale = self.head_dim ** -0.5
        self.last_score_min = 0.0
        self.last_score_max = 0.0
        self.last_logit_mean = 0.0
        self.last_logit_std = 0.0

        # Initialize Q/K with lower gain to prevent logit explosion
        self._init_weights()

    def _init_weights(self):
        """Initialize Q/K projections with lower gain to prevent attention collapse."""
        # Lower gain (0.2) prevents initial logit explosion
        nn.init.xavier_uniform_(self.to_q.weight, gain=0.2)
        nn.init.xavier_uniform_(self.to_k.weight, gain=0.2)
        # V and out_proj can use normal initialization
        nn.init.xavier_uniform_(self.to_v.weight, gain=1.0)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=1.0)
        nn.init.xavier_uniform_(self.align_kv.weight, gain=1.0)
    
    def _register_gradient_clips(self):
        """Register gradient clipping hooks on attention parameters to prevent explosion."""
        # CRITICAL FIX: Clip gradients on Q/K projections to prevent attention explosion
        # This prevents gradients from driving attention logits to ±200-2500
        def clip_grad_hook(grad):
            if grad is not None:
                return grad.clamp(-1.0, 1.0)
            return grad
        
        # Register hooks on Q and K projections (most critical for attention stability)
        self.to_q.weight.register_hook(clip_grad_hook)
        self.to_k.weight.register_hook(clip_grad_hook)

    def forward(self, query, kv, block2_logit_temp=1.0):
        """
        Args:
            query: Teacher features
            kv: Student features (key-value)
            block2_logit_temp: Temperature multiplier for Block 2 to amplify logits (default 1.0, use 0.5 for Block 2)
        """
        if kv is None:
            return torch.zeros_like(query)

        b, c, h, w = query.shape
        
        # CRITICAL FIX: Normalize BEFORE attention to prevent logit explosion
        query_norm = self.pre_norm_q(query)
        kv = self.align_kv(kv)
        kv_norm = self.pre_norm_kv(kv)

        # CRITICAL FIX: Proper attention tensor shapes for meaningful spatial correlations
        # Q and K must have matching shapes: (B, heads, seq, dim) for correct attention computation
        q = self.to_q(query_norm).view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)  # (B, heads, seq, dim)
        k = self.to_k(kv_norm).view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)  # (B, heads, seq, dim) - FIXED: added transpose
        v = self.to_v(kv_norm).view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)  # (B, heads, seq, dim)

        # Compute attention scores: Q @ K^T with proper scaling by head_dim
        # Standard transformer scaling: 1/sqrt(head_dim) prevents variance explosion
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # CRITICAL FIX: Block 2 logit temperature boost to wake up dead attention
        # Block 2 has zero-variance logits, so we amplify scores before softmax
        # Lower temperature (< 1.0) increases logit magnitude and creates variance
        # This enables gradient flow and activates the dead block
        scores = scores / block2_logit_temp
        
        # CRITICAL FIX: Apply temperature scaling BEFORE clamping
        scores = scores / self.attn_temp
        
        # CRITICAL FIX: Clamp BEFORE storing diagnostics to see actual clamped values
        # Clamp to (-2, 2) to prevent explosion (std > 50) while preserving signal
        # This prevents attention logits from going to ±200-2500
        scores = scores.clamp(-2.0, 2.0)
        
        # Store diagnostics AFTER clamping (to see what's actually being used)
        self.last_logit_mean = float(scores.mean().item())
        self.last_logit_std = float(scores.std().item())
        self.last_score_min = float(scores.min().item())
        self.last_score_max = float(scores.max().item())

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(2, 3).contiguous().view(b, c, h, w)
        return self.out_proj(out)


class FusionGate(nn.Module):
    """
    Learns per-student gates (0..1) conditioned on their global features.
    """

    def __init__(self, proj_channels, num_students, gate_floor=0.0, gate_ceiling=1.0):
        super().__init__()
        self.num_students = num_students
        self.pool = nn.AdaptiveAvgPool2d(1)
        in_dim = proj_channels * num_students
        hidden = max(8, in_dim // 4)
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_students),
            nn.Sigmoid()
        )
        self.gate_floor = float(gate_floor)
        self.gate_ceiling = float(gate_ceiling)

    def forward(self, feats):
        if not feats:
            return None
        pooled = [self.pool(f).flatten(1) for f in feats]
        concat = torch.cat(pooled, dim=1)
        gates = self.fc(concat)  # (B, num_students)
        if self.gate_floor > 0.0 or self.gate_ceiling < 1.0:
            gates = gates.clamp(min=self.gate_floor, max=self.gate_ceiling)
        return gates


class FusionBlock(nn.Module):
    """
    Cross-attention fusion block with stronger residuals and dual norms to preserve signal.
    """

    def __init__(self, dim, kv_dim, num_heads, attn_temp=2.0, block_index=0, block2_logit_temp=0.5):
        super().__init__()
        self.block_index = block_index
        # CRITICAL FIX: Block 2 needs lower temperature (higher logit magnitude) to wake up
        # Block 2 suffers from zero-variance attention logits, so we amplify scores before softmax
        # Lower temperature (< 1.0) increases logit variance and enables gradient flow
        self.block2_logit_temp = block2_logit_temp if block_index == 1 else 1.0
        self.cross_attn = CrossAttention2D(dim_q=dim, dim_kv=kv_dim, num_heads=num_heads, attn_temp=attn_temp)
        # Ensure gradient clipping hooks on Q/K are registered to prevent attention explosion
        self.cross_attn._register_gradient_clips()
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        )
        self.attn_scale = nn.Parameter(torch.tensor(1.0))
        self.mlp_scale = nn.Parameter(torch.tensor(1.0))
        self.residual_scale = 1.0
        self.last_attn_stats = (0.0, 0.0)

    def set_residual_scale(self, scale):
        self.residual_scale = float(max(0.0, scale))

    def forward(self, x, kv):
        # CRITICAL FIX: Pass block2_logit_temp to attention to amplify Block 2 logits
        # This wakes up Block 2 by increasing logit variance before softmax
        attn_out = self.cross_attn(x, kv, block2_logit_temp=self.block2_logit_temp)
        self.last_attn_stats = (self.cross_attn.last_score_min, self.cross_attn.last_score_max)

        attn_gain = torch.sigmoid(self.attn_scale) * self.residual_scale
        x = x + attn_out * attn_gain
        x = self.norm1(x)

        mlp_out = self.mlp(x)
        mlp_gain = torch.sigmoid(self.mlp_scale) * self.residual_scale
        x = x + mlp_out * mlp_gain
        x = self.norm2(x)
        return x


class CrossAttentionTeacher(nn.Module):
    """
    Teacher UNet backbone augmented with cross-attention fusion of student features.
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=1,
        base_channels=64,
        num_students=2,
        student_channels=64,
        proj_channels=64,
        num_heads=4,
        num_fusion_blocks=2,
        bilinear=False,
        projector_clip_value=5.0,
        fusion_gate_floor=0.0,
        fusion_gate_ceiling=1.0,
        attn_temp=2.0,
        block2_residual_multiplier=1.3,
        block2_logit_temp=0.5,
    ):
        super().__init__()
        self.num_students = num_students
        self.in_channels = in_channels
        self.bilinear = bilinear
        self.num_fusion_blocks = max(1, num_fusion_blocks)
        self.feature_name_order = None
        self.last_feature_stats = {}
        self.last_attention_stats = []
        self.proj_channels = proj_channels
        self.projector_clip_value = float(projector_clip_value)
        self.fusion_gate_floor = fusion_gate_floor
        self.fusion_gate_ceiling = fusion_gate_ceiling
        self.block2_logit_temp = block2_logit_temp  # Store for fusion blocks initialization

        # Encoder (same layout as UNet)
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_channels * 8, (base_channels * 16) // factor)

        # Decoder
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = nn.Conv2d(base_channels, num_classes, kernel_size=1)
        
        # CRITICAL FIX: Initialize output bias to negative value (-2.0)
        # This makes model initially predict background, preventing over-prediction
        if self.outc.bias is not None:
            nn.init.constant_(self.outc.bias, -2.0)

        bottleneck_dim = (base_channels * 16) // factor
        self.student_projectors = nn.ModuleList([nn.Identity() for _ in range(num_students)])
        self.student_proj_initialized = [False] * num_students
        kv_dim = proj_channels * num_students
        # CRITICAL FIX: Block 2 gets lower logit temperature to wake up dead attention
        # Block 2 suffers from zero-variance logits, so we amplify scores (temp < 1.0)
        # Lower temperature (< 1.0) increases logit magnitude and creates variance
        # This enables gradient flow and activates the dead block
        # Use attn_temp parameter passed to __init__ to prevent softmax collapse
        self.fusion_blocks = nn.ModuleList([
            FusionBlock(bottleneck_dim, kv_dim, num_heads, attn_temp=attn_temp, 
                       block_index=idx, block2_logit_temp=self.block2_logit_temp)
            for idx in range(self.num_fusion_blocks)
        ])
        self.gate = FusionGate(
            proj_channels=proj_channels,
            num_students=num_students,
            gate_floor=fusion_gate_floor,
            gate_ceiling=fusion_gate_ceiling
        )
        self.student_align = nn.Conv2d(kv_dim, bottleneck_dim, kernel_size=1, bias=False)
        self.align_norm = nn.GroupNorm(1, bottleneck_dim)
        self.student_kv_scale = 1.0
        self.student_skip_scale = 0.0
        self.student_skip_gain = nn.Parameter(torch.tensor(0.0))
        self.last_student_skip_stats = 0.0
        # Block 2 residual multiplier: boosts Block 2's residual scale to prevent gradient starvation
        # Higher value (1.3-1.5) helps Block 2 activate when Block 1 dominates early training
        # This addresses the issue where Block 2 gets weak gradients and stays dead
        self.block2_residual_multiplier = block2_residual_multiplier
        self.set_fusion_residual_scale(0.1)

    def _project_student_feats(self, student_features, target_size):
        projected = []
        for idx, feat in enumerate(student_features):
            if feat is None:
                projected.append(None)
                continue

            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)

            if not self.student_proj_initialized[idx]:
                in_ch = feat.shape[1]
                projector = nn.Sequential(
                    nn.Conv2d(in_ch, self.proj_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(self.proj_channels),
                    nn.ReLU(inplace=True)
                )
                self.student_projectors[idx] = projector.to(feat.device)
                self.student_proj_initialized[idx] = True

            normed = (feat - feat.mean(dim=(2, 3), keepdim=True)) / (feat.std(dim=(2, 3), keepdim=True) + 1e-6)
            if self.projector_clip_value:
                normed = normed.clamp(-self.projector_clip_value, self.projector_clip_value)
            proj = self.student_projectors[idx](normed)

            label = None
            if self.feature_name_order and idx < len(self.feature_name_order):
                label = self.feature_name_order[idx]
            else:
                label = f"student_{idx}"
            self.last_feature_stats[label] = (
                float(feat.mean().item()),
                float(feat.std().item()),
                float(feat.abs().max().item())
            )
            projected.append(proj)
        return projected

    def forward(self, x, student_features=None, return_dict=False):
        if student_features is None:
            student_features = [None] * self.num_students
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)  # bottleneck

        fused = x5
        projected = self._project_student_feats(student_features, target_size=fused.shape[2:])
        valid_feats = [p for p in projected if p is not None]
        projected_kv = None
        if valid_feats:
            # pad missing students with zeros so gating stays aligned
            for idx in range(self.num_students):
                if projected[idx] is None:
                    projected[idx] = torch.zeros_like(valid_feats[0])
            gates = self.gate(projected)  # (B, num_students)
            weighted = []
            for idx, feat in enumerate(projected):
                gate = gates[:, idx].view(-1, 1, 1, 1)
                weighted.append(feat * gate)
            kv = torch.cat(weighted, dim=1) * self.student_kv_scale
            projected_kv = kv
            self.last_attention_stats = []
            for block in self.fusion_blocks:
                fused = block(fused, kv)
                self.last_attention_stats.append(block.last_attn_stats)
        else:
            self.last_attention_stats = []

        if projected_kv is not None and self.student_skip_scale > 0:
            skip = self.align_student_features(projected_kv)
            skip_scale = torch.sigmoid(self.student_skip_gain) * self.student_skip_scale
            fused = fused + skip * skip_scale
            self.last_student_skip_stats = float(skip.abs().mean().item())
        else:
            self.last_student_skip_stats = 0.0

        # Decoder
        x = self.up1(fused, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        
        # CRITICAL FIX: Clamp logits to prevent extreme values and overconfidence
        # Changed from -8,8 to -6,6 to prevent sigmoid saturation (>99.7% confidence)
        # This stabilizes training and prevents teacher from producing all-white predictions
        logits = logits.clamp(-6, 6)
        
        outputs = {'logits': logits, 'fused': fused, 'student_kv': projected_kv}
        if return_dict:
            return outputs
        return logits

    # Compatibility helpers for checkpoints
    def get_state_dict(self):
        return self.state_dict()
    
    def load_state_dict(self, state_dict, strict=True):
        """
        Load state dict with compatibility handling for architecture changes.
        Filters out unexpected keys (like old student_projectors) that may exist in checkpoints.
        """
        # Check if this is an old checkpoint format
        if "student_align.weight" not in state_dict:
            strict = False
        
        # Filter out student_projectors keys if they exist in checkpoint but model doesn't need them
        # (student_projectors are now dynamically created as Identity or actual projectors)
        filtered_state_dict = {}
        model_keys = set(self.state_dict().keys())
        
        for key, value in state_dict.items():
            # Skip student_projectors keys if they're not in the current model
            # (they were used in older versions but are now handled differently)
            if key.startswith("student_projectors.") and key not in model_keys:
                continue
            filtered_state_dict[key] = value
        
        # Use filtered dict and set strict=False to handle any remaining mismatches
        return super().load_state_dict(filtered_state_dict, strict=False)
    
    def set_fusion_residual_scale(self, scale):
        """
        Set residual scale for all fusion blocks.
        Block 2 gets a boost multiplier to help it activate (addresses gradient starvation).
        """
        for idx, block in enumerate(self.fusion_blocks):
            # CRITICAL FIX: Boost Block 2 residual scale to prevent it from staying dead
            # Block 2 suffers from gradient starvation and weak residual pathway
            # Higher multiplier (1.3-1.5x) helps it receive stronger gradients and activate
            if idx == 1:  # Block 2 (0-indexed: Block 1 is idx=0, Block 2 is idx=1)
                block2_multiplier = getattr(self, 'block2_residual_multiplier', 1.3)
                block_scale = scale * block2_multiplier
            else:
                block_scale = scale
            block.set_residual_scale(block_scale)
    
    def has_active_fusion(self, threshold=0.1):
        if not self.last_attention_stats:
            return False
        return any(abs(max_val) >= threshold for _, max_val in self.last_attention_stats)

    def align_student_features(self, concat_features):
        return self.align_norm(self.student_align(concat_features))

    def set_student_kv_scale(self, scale):
        self.student_kv_scale = float(max(0.0, scale))

    def set_student_skip_scale(self, scale):
        self.student_skip_scale = float(max(0.0, scale))
