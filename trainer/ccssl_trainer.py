from __future__ import annotations

import os
import time
import json
import copy
import math
import gc
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from trainer.config import TrainerConfig
from models import UNet, SwinUNet
from models.teacher import CrossAttentionTeacher
from judge import DualScoringJudge
from losses import SupervisedLoss, ConsistencyLoss
from data import get_dataloaders
from utils.visualization import plot_learning_curves, save_history
from utils.metrics import SegmentationMetrics, compute_dice

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True


@dataclass
class UnlabeledBatchResult:
    has_data: bool
    teacher_pl_loss: torch.Tensor
    current_pl_weight: float
    loser_preds_by_student: Dict[str, List]
    teacher_pred_consistency: Optional[torch.Tensor]
    quality_weights_filtered: Optional[torch.Tensor]
    raw_quality_scores: Optional[torch.Tensor]
    quality_logs: Tuple[List[float], List[float]]
    quality_stats: Tuple[float, float, float]
    teacher_fused_features: Optional[torch.Tensor]
    student_concat_features: Optional[torch.Tensor]


@dataclass
class LabeledBatchResult:
    student_preds: Dict[str, torch.Tensor]
    student_feats: Dict[str, torch.Tensor]
    sup_losses: Dict[str, torch.Tensor]
    teacher_logits: torch.Tensor
    teacher_features: List[torch.Tensor]
    teacher_sup_loss: Optional[torch.Tensor] = None


class CCSSLTrainer:
    def __init__(self, cfg: TrainerConfig):
        self.cfg = cfg
        self.device = self._resolve_device(cfg.device)
        self.debug_mode = bool(getattr(cfg, "debug_mode", False))
        self.current_epoch = 0
        self.safe_debug_print = lambda *a, **k: print(*a, **k) if (self.debug_mode or self.current_epoch <= 1) else None
        
        # Recovery mode REMOVED - keep flags defined for safety
        self.recovery_mode = False
        self.recovery_epochs = 0
        self._collapse_mitigation_active = False
        self._collapse_mitigation_epoch = None

        self.quality_score_ema: Optional[float] = None
        self.latest_quality_stats: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.last_fusion_scale = getattr(self.cfg, "teacher_fusion_scale_min", 0.1)

        self.skip_unlabeled_on_cpu = getattr(cfg, "skip_unlabeled_on_cpu", False) if self.device.type == "cpu" else False
        self.cpu_unlabeled_batch_size = getattr(cfg, "cpu_unlabeled_batch_size", None) if self.device.type == "cpu" else None

        # Students: Weak augmentation (flips, small rotations, mild color jitter)
        self.student_view_configs = getattr(self.cfg, "student_view_configs", {
            'A': {'brightness': 0.05, 'contrast': 0.05, 'color_shift': 0.02, 'noise': 0.01, 'dropout': 0.0, 'blur_prob': 0.0},
            'B': {'brightness': 0.08, 'contrast': 0.10, 'color_shift': 0.03, 'noise': 0.02, 'dropout': 0.0, 'blur_prob': 0.1},
        })
        # Teacher: Strong augmentation (large rotations, elastic warp, Gaussian blur, Cutout)
        self.teacher_view_configs = getattr(self.cfg, "teacher_view_configs", {
            'weak': {'brightness': 0.10, 'contrast': 0.10, 'color_shift': 0.04, 'noise': 0.03, 'dropout': 0.02, 'blur_prob': 0.10},
            'strong': {
                'brightness': 0.35,  # Increased from 0.25
                'contrast': 0.40,     # Increased from 0.30
                'color_shift': 0.15,  # Increased from 0.10
                'noise': 0.15,        # Increased from 0.10
                'dropout': 0.15,       # Increased from 0.10
                'blur_prob': 0.30,     # Increased from 0.20
                'gaussian_blur_prob': 0.8,  # Increased from 0.6
                'gaussian_blur_kernel': 7,  # Increased from 5
                'rand_gamma': (0.5, 1.5),   # Wider range from (0.7, 1.3)
                'cutout_prob': 0.7,         # Increased from 0.5
                'cutout_max_fraction': 0.5,  # Increased from 0.35
            }
        })

        self.students = self._init_students()
        self.student_names = list(self.students.keys())
        self.student_loss_keys = {name: f"student_{name.lower()}" for name in self.student_names}
        self.teacher = self._init_teacher()
        self.teacher_bottleneck_dim = getattr(self.teacher, "bottleneck_dim", None)
        self.teacher_ema = self._init_teacher_ema()
        
        # CRITICAL FIX: Freeze BatchNorm to prevent running stats mutation during validation   
        # This prevents checkpoint corruption from BN stats updates
        self._freeze_batch_norm(self.teacher)
        self._freeze_batch_norm(self.teacher_ema)
        self.teacher_swa = None
        self.swa_eval_ready = False
        self.use_swa = getattr(self.cfg, "use_swa", False)
        self.swa_enabled = False
        self.swa_model = None
        self.swa_scheduler = None
        self.last_teacher_grad_norm = (None, None)
        self.last_teacher_logit_percentiles = None
        self.last_teacher_logit_mean = None
        self.last_teacher_logit_std = None
        self.last_teacher_conf_high = None
        self.last_teacher_conf_medium = None
        self.last_teacher_aux_losses = None
        # Stabilizer baselines for health-gated adjustments
        self.base_dwfp_bce_weight = getattr(self.cfg, "dwfp_bce_weight", 0.01)
        self.base_bce_stabilization_weight = getattr(self.cfg, "bce_stabilization_weight", 0.05)
        self.last_teacher_clamp_occupancy = None
        self._last_teacher_health = None
        self.judge = self._init_judge()
        self.frozen_students = self._parse_frozen_students(getattr(cfg, "freeze_students", ""))

        self.optimizers, self.schedulers = self._init_optimizers()
        self.teacher_default_lr = self.optimizers["teacher"].param_groups[0]["lr"]
        self.teacher_base_weight_decay = self.optimizers["teacher"].param_groups[0]["weight_decay"]
        self.judge_score_running_avg = None
        # Clamp value (fallback to 5.0 if missing/None)
        self.clamp_val = getattr(self.cfg, "clamp_logits", getattr(self.cfg, "logit_clamp_value", 4.0))
        if self.clamp_val is None:
            self.clamp_val = 4.0
        # Clear init log for DWFP / anchors / LR / EMA / clamp
        dwfp_alpha = getattr(self.cfg, "dwfp_alpha", getattr(self.cfg, "loss_dwfp_alpha", None))
        dwfp_bce = getattr(self.cfg, "dwfp_bce_weight", getattr(self.cfg, "loss_dwfp_bce_weight", None))
        fg_prior = getattr(self.cfg, "fg_prior_weight", getattr(self.cfg, "loss_fg_prior_weight", None))
        ema_decay = getattr(self.cfg, "teacher_ema_decay", getattr(self.cfg, "ema_decay", None))
        # Loss config message: prefer DWFP if active
        if getattr(self.cfg, "use_dwfp", getattr(self.cfg, "loss_use_dwfp", False)):
            print(f"[INIT CONFIG] DWFP active: alpha={dwfp_alpha}, dwfp_bce={dwfp_bce}, fg_prior={fg_prior}; "
                  f"Teacher LR={self.teacher_default_lr:.6f}; EMA decay={ema_decay}; "
                  f"clamp_logits=[-{self.clamp_val}, +{self.clamp_val}]; "
                  f"consistency cap={getattr(self.cfg, 'cons_early_cap', None)} "
                  f"for {getattr(self.cfg, 'cons_cap_epochs', None)} epochs.")
        else:
            print(f"[INIT CONFIG] (DWFP disabled) Teacher LR={self.teacher_default_lr:.6f}; EMA decay={ema_decay}; "
                  f"clamp_logits=[-{self.clamp_val}, +{self.clamp_val}]; "
                  f"consistency cap={getattr(self.cfg, 'cons_early_cap', None)} "
                  f"for {getattr(self.cfg, 'cons_cap_epochs', None)} epochs.")
        # CRITICAL FIX: Class-balanced loss with foreground up-weighting
        # pos_weight makes foreground errors more expensive than background errors
        # This prevents "predict all background" collapse
        # Tversky Loss setup (replaces Dice + BCE + Boundary) - STABILIZED
        tversky_alpha = getattr(self.cfg, "tversky_alpha", 0.6)
        tversky_beta = getattr(self.cfg, "tversky_beta", 0.4)
        tversky_gamma = getattr(self.cfg, "tversky_gamma", 1.0)
        bce_stabilization_weight = getattr(self.cfg, "bce_stabilization_weight", 0.05)
        focal_dice_gamma = getattr(self.cfg, "focal_dice_gamma", 2.0)
        boundary_edge_weight = getattr(self.cfg, "boundary_edge_weight", 5.0)
        dice_weight = getattr(self.cfg, "dice_weight", 0.0)
        bce_weight = getattr(self.cfg, "bce_weight", 0.0)
        
        # Simplified loss init log
        use_dwfp = getattr(self.cfg, "use_dwfp", getattr(self.cfg, "loss_use_dwfp", False))
        if use_dwfp:
            print(f"[INIT] Loss Configuration: DWFP (alpha={getattr(self.cfg, 'dwfp_alpha', 1.0)}, "
                  f"dwfp_bce={getattr(self.cfg, 'dwfp_bce_weight', 0.0)}, "
                  f"fg_prior={getattr(self.cfg, 'fg_prior_weight', 0.0)})")
        else:
            print(f"[INIT] Loss Configuration: Tversky (alpha={tversky_alpha:.2f}, beta={tversky_beta:.2f}, "
                  f"gamma={tversky_gamma:.2f}), BCE stabilizer={bce_stabilization_weight:.3f}, "
                  f"Dice={dice_weight:.2f}, BCE={bce_weight:.2f}")
        
        self.supervised_loss = SupervisedLoss(
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            tversky_gamma=tversky_gamma,
            bce_stabilization_weight=bce_stabilization_weight,
            pos_weight=getattr(self.cfg, "bce_pos_weight", 1.0),
            focal_dice_gamma=focal_dice_gamma,
            dice_weight=dice_weight,  # Now can be 0.5 (original working config)
            bce_weight=bce_weight,  # Now can be 0.5 (original working config)
            boundary_weight=getattr(self.cfg, "boundary_weight", 0.0),
            tv_weight=getattr(self.cfg, "tv_weight", 0.0),
            shape_weight=getattr(self.cfg, "shape_weight", 0.0),
            boundary_edge_weight=boundary_edge_weight,
            use_dwfp=use_dwfp,
            dwfp_alpha=getattr(self.cfg, "dwfp_alpha", 5.0),
            fg_prior_weight=getattr(self.cfg, "fg_prior_weight", 0.0),
            dwfp_bce_weight=getattr(self.cfg, "dwfp_bce_weight", 0.01)
        )
        if use_dwfp:
            print(f"[INIT] ✓ Supervised loss initialized (DWFP path active)")
        elif dice_weight == 0 and bce_weight == 0:
            print(f"[INIT] ✓ Supervised loss initialized (Tversky Loss - FIXED to prevent logit explosion)")
        else:
            print(f"[INIT] ✓ Supervised loss initialized (Dice + BCE - Legacy mode)")
        self.consistency_loss = ConsistencyLoss()
        self.student_loss_ema = {name: None for name in self.students}
        self.student_last_sup_loss = {name: None for name in self.students}
        self.last_feature_loss = 0.0
        self.last_unlabeled_grad_scale = 1.0
        self.ema_reset_counter = 0

        self.train_loader, self.val_loader, self.unlabeled_loader = self._init_dataloaders()
        self.writer = SummaryWriter(log_dir=cfg.log_dir) if getattr(cfg, "log_dir", None) else None
        self.history = self._init_history()
        self.best_val_loss = float("inf")
        base_keys = ["teacher"] + list(self.student_loss_keys.values())
        self.best_val_losses = {k: float("inf") for k in base_keys}
        self.early_stopping_counter = {k: 0 for k in self.best_val_losses}
        self.last_val_losses = {k: float("inf") for k in base_keys}
        self.feature_stream_validated = False

    # ---------------------------------------------------------------------
    # Initialization helpers
    # ---------------------------------------------------------------------
    def _resolve_device(self, requested: Optional[str]) -> torch.device:
        if requested:
            device = torch.device(requested)
            if requested == "cuda" and not torch.cuda.is_available():
                print("⚠️  CUDA requested but unavailable. Falling back to CPU.")
                return torch.device("cpu")
            return device
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    def _init_students(self):
        students = {
            "A": UNet(n_channels=3, n_classes=1).to(self.device),
            "B": SwinUNet(
                in_channels=3,
                num_classes=1,
                pretrained=getattr(self.cfg, "swin_pretrained", False),
                pretrained_path=getattr(self.cfg, "swin_pretrained_path", None)
            ).to(self.device),
        }
        for name, student in students.items():
            if name != "B":
                self._initialize_weights(student)
        return students

    def _initialize_weights(self, model: nn.Module):
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def _freeze_batch_norm(self, model):
        """
        CRITICAL FIX: Freeze BatchNorm to prevent running stats mutation during validation.
        This prevents checkpoint corruption from BN stats updates.
        
        Even with model.eval(), BN can still update in some implementations or via 
        accidental in-place ops. Freezing prevents this.
        """
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()  # Set to eval mode
                m.track_running_stats = False  # CRITICAL: Disable running stats tracking
                # Optionally freeze parameters (not strictly necessary but safer)
                m.weight.requires_grad = False
                m.bias.requires_grad = False

    def _init_teacher(self):
        attn_temp = getattr(self.cfg, "teacher_attn_temp", 2.0)
        block2_multiplier = getattr(self.cfg, "teacher_block2_residual_multiplier", 1.3)
        block2_logit_temp = getattr(self.cfg, "teacher_block2_logit_temp", 0.5)
        teacher = CrossAttentionTeacher(
            in_channels=3,
            num_classes=1,
            base_channels=getattr(self.cfg, "teacher_base_channels", 64),
            num_students=len(self.students),
            student_channels=getattr(self.cfg, "teacher_student_channels", 64),
            proj_channels=getattr(self.cfg, "teacher_proj_channels", 64),
            num_heads=getattr(self.cfg, "teacher_cross_heads", 4),
            num_fusion_blocks=getattr(self.cfg, "teacher_num_fusion_blocks", 2),
            bilinear=False,
            projector_clip_value=getattr(self.cfg, "teacher_projector_clip_value", 5.0),
            fusion_gate_floor=getattr(self.cfg, "teacher_fusion_gate_floor", 0.0),
            block2_residual_multiplier=block2_multiplier,
            block2_logit_temp=block2_logit_temp,
            attn_temp=attn_temp
        ).to(self.device)
        
        # EMERGENCY FIX: Initialize teacher with correct student_kv_scale and student_skip_scale
        student_kv_scale = getattr(self.cfg, "student_kv_scale", 1.0)
        student_skip_scale = getattr(self.cfg, "teacher_student_skip_scale", 0.5)
        teacher.set_student_kv_scale(student_kv_scale)
        teacher.set_student_skip_scale(0.0)  # Start at 0, will ramp up
        
        return teacher

    def _init_teacher_ema(self):
        ema = copy.deepcopy(self.teacher).to(self.device)
        ema.eval()
        for param in ema.parameters():
            param.requires_grad = False
        
        # EMERGENCY FIX: Initialize EMA teacher with same scales as live teacher
        student_kv_scale = getattr(self.cfg, "student_kv_scale", 1.0)
        student_skip_scale = getattr(self.cfg, "teacher_student_skip_scale", 0.5)
        ema.set_student_kv_scale(student_kv_scale)
        ema.set_student_skip_scale(0.0)  # Start at 0, will ramp up
        
        return ema

    def _update_teacher_ema(self):
        with torch.no_grad():
            decay = self._get_current_teacher_ema_decay()
            for ema_param, param in zip(self.teacher_ema.parameters(), self.teacher.parameters()):
                ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)

    def _get_current_teacher_ema_decay(self):
        if hasattr(self.teacher, "has_active_fusion"):
            active = self.teacher.has_active_fusion(getattr(self.cfg, "teacher_fusion_activation_threshold", 0.1))
        else:
            active = True
        if (not active) and getattr(self.cfg, "teacher_ema_decay_warm", None) is not None:
            return self.cfg.teacher_ema_decay_warm
        
        warmup_epochs = getattr(self.cfg, "warmup_epochs", 0)
        switch_epoch = getattr(self.cfg, "teacher_ema_decay_switch_epoch", None)
        warm_decay = getattr(self.cfg, "teacher_ema_decay_warm", None)
        
        # During warmup: use warm decay if specified
        if warm_decay is not None:
            if switch_epoch is None:
                switch_epoch = warmup_epochs
            if self.current_epoch < switch_epoch:
                return warm_decay
        
        # After warmup: use stable EMA decay (default 0.99)
        base_decay = getattr(self.cfg, "teacher_ema_decay", 0.99)
        # Ensure we don't go below configured floor
        return max(base_decay, 0.985)

    def _init_judge(self):
        judge = DualScoringJudge(
            boundary_weight=getattr(self.cfg, "judge_boundary_weight", 0.5),
            contour_weight=getattr(self.cfg, "judge_contour_weight", 0.5),
            use_contour=getattr(self.cfg, "judge_use_contour", True)
        )
        judge.device = self.device
        return judge

    def _parse_frozen_students(self, arg: str):
        if isinstance(arg, str):
            names = {entry.strip().upper() for entry in arg.split(",") if entry.strip()}
        else:
            names = {str(entry).strip().upper() for entry in arg}
        return {name for name in names if name in self.students}

    def _init_optimizers(self):
        optimizers = {}
        schedulers = {}
        base_lr = getattr(self.cfg, "learning_rate", None)
        if base_lr is None:
            base_lr = 1e-4
        base_wd = getattr(self.cfg, "weight_decay", None)
        if base_wd is None:
            base_wd = 1e-5

        for name, student in self.students.items():
            if name == "B":
                lr = getattr(self.cfg, "swin_learning_rate", None)
                if lr is None:
                    lr = base_lr * 0.5
                wd = getattr(self.cfg, "swin_weight_decay", None)
                if wd is None:
                    wd = base_wd * 0.5
            else:
                lr = base_lr
                wd = base_wd
            optimizers[name] = optim.Adam(student.parameters(), lr=lr, weight_decay=wd)
            schedulers[name] = optim.lr_scheduler.CosineAnnealingLR(
                optimizers[name],
                T_max=self.cfg.num_epochs,
                eta_min=lr * 0.01
            )
        teacher_lr = getattr(self.cfg, "teacher_learning_rate", None)
        # Safety guard: default to low LR to avoid teacher saturation
        if teacher_lr is None:
            teacher_lr = 1e-5
        # HARD CAP: Teacher LR must never exceed 1e-5 (ignore overrides)
        teacher_lr = min(teacher_lr, 1e-5)
        teacher_wd = base_wd
        optimizers["teacher"] = optim.Adam(self.teacher.parameters(), lr=teacher_lr, weight_decay=teacher_wd)
        schedulers["teacher"] = optim.lr_scheduler.CosineAnnealingLR(
            optimizers["teacher"],
            T_max=self.cfg.num_epochs,
            eta_min=self.cfg.learning_rate * 0.01
        )
        return optimizers, schedulers

    def _init_dataloaders(self):
        unlabeled_batch_size = getattr(self.cfg, "unlabeled_batch_size", None)
        if unlabeled_batch_size is None:
            # Default: 2x labeled batch size for more SSL signal
            unlabeled_batch_size = self.cfg.batch_size * 2
        return get_dataloaders(
            labeled_image_dir=self.cfg.labeled_image_dir,
            labeled_mask_dir=self.cfg.labeled_mask_dir,
            unlabeled_image_dir=self.cfg.unlabeled_image_dir,
            batch_size=self.cfg.batch_size,
            unlabeled_batch_size=unlabeled_batch_size,
            num_workers=self.cfg.num_workers,
            img_size=self.cfg.img_size,
            train_split=self.cfg.train_split,
            use_all_for_training=getattr(self.cfg, "use_all_for_training", False)
        )

    def _init_history(self):
        history = {
            "epochs": [],
            "train_loss": [],
            "train_sup_loss": [],
            "train_cons_loss": [],
            "train_teacher_loss": [],
            "val_loss": [],
            "teacher_val_loss": [],
            "teacher_live_val_loss": [],
            "teacher_ema_val_loss": [],
            "teacher_swa_val_loss": [],
            "avg_quality_score": [],
            "best_quality_score": []
        }
        for key in self.student_loss_keys.values(): 
            history[f"{key}_val_loss"] = []
        history.setdefault("student_c_val_loss", [])
        return history

    # ---------------------------------------------------------------------
    # Core training API
    # ---------------------------------------------------------------------
    def _clear_caches(self):
        """
        Clear all caches to ensure fresh start:
        - PyTorch CUDA cache (if using GPU)
        - Python garbage collection
        - Clear Python __pycache__ directories (optional)
        """
        # Clear PyTorch CUDA cache if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("[CACHE] Cleared PyTorch CUDA cache")
        
        # Force Python garbage collection
        gc.collect()
        print("[CACHE] Ran Python garbage collection")
        
        # Optional: Clear __pycache__ directories (uncomment if needed)
        # This ensures Python doesn't use cached .pyc files
        # cache_dirs = []
        # for root, dirs, files in os.walk('.'):
        #     if '__pycache__' in dirs:
        #         cache_dirs.append(os.path.join(root, '__pycache__'))
        # for cache_dir in cache_dirs:
        #     try:
        #         shutil.rmtree(cache_dir)
        #         print(f"[CACHE] Removed {cache_dir}")
        #     except Exception as e:
        #         pass
    
    def train(self):
        """Main training loop"""
        # CRITICAL: Clear all caches at start of training to ensure fresh initialization
        # This prevents stale config values, cached CUDA memory, and old Python objects
        print("[CACHE] Clearing all caches before training...")
        self._clear_caches()
        
        print("Starting CC-SSL Training...")
        for epoch in range(self.current_epoch, self.cfg.num_epochs):
            self.current_epoch = epoch
            train_loss, train_sup, train_cons, train_teacher, avg_q, best_q, opt_flags = self.train_epoch()
            if self.use_swa and not self.swa_enabled and epoch >= getattr(self.cfg, "swa_start_epoch", 30):
                print(f"[SWA] Enabling Stochastic Weight Averaging at epoch {epoch + 1}")
                self.swa_enabled = True
                self.swa_model = AveragedModel(self.teacher_ema)
                swa_lr = getattr(self.cfg, "swa_lr", None) or self.cfg.learning_rate
                self.swa_scheduler = SWALR(self.optimizers["teacher"], swa_lr=swa_lr)
            if self.swa_enabled and self.swa_model is not None:
                self.swa_model.update_parameters(self.teacher_ema)

            # CRITICAL FIX: Save teacher state DURING validation (after confirming it works)
            # This ensures we save the exact state that produced good predictions
            # Safe save helper: DEEP COPY with fully detached CPU clones (no references)
            # CRITICAL: Use deepcopy to handle non-tensor buffers (lists, floats, etc.)
            import copy
            def safe_state_for_save(model):
                sd = model.state_dict()
                # Deep copy the entire state dict to handle non-tensor buffers
                safe = copy.deepcopy(sd)
                # Then ensure all tensors are detached and on CPU
                for k, v in safe.items():
                    if isinstance(v, torch.Tensor):
                        safe[k] = v.detach().cpu().clone()
                return safe
            
            # CRITICAL FIX: Ensure BatchNorm is frozen before saving state
            # This prevents running stats from mutating during validation
            self._freeze_batch_norm(self.teacher)
            
            # DIAGNOSTIC: Save pre-validation state for comparison
            teacher_state_before_val = safe_state_for_save(self.teacher)
            
            # Run validation first to check if teacher works
            val_losses = self.validate()
            
            # CRITICAL FIX: Re-freeze BatchNorm after validation (in case it was unfrozen)
            self._freeze_batch_norm(self.teacher)
            
            # DIAGNOSTIC: Save post-validation state for comparison
            teacher_state_after_val = safe_state_for_save(self.teacher)
            
            # SANITY CHECK: quick dummy forward to catch obvious breakage (debug-only)
            if self.debug_mode or self.current_epoch <= 1:
                with torch.no_grad():
                    dummy_input = torch.randn(1, 3, 256, 256).to(self.device)
                    # Dummy features do not mirror real fusion; clamp to avoid misleading negatives
                    dummy_feats = [torch.randn(1, 64, 64, 64).to(self.device), torch.randn(1, 64, 16, 16).to(self.device)]
                    try:
                        out = self.teacher(dummy_input, dummy_feats)
                        assert out.numel() > 0, "Teacher output is empty after validation"
                        clamp_val = getattr(self, "clamp_val", 5.0) or 5.0
                        out = out.clamp(-clamp_val, clamp_val)
                        logit_range = (out.min().item(), out.max().item())
                        self.safe_debug_print(f"  ✓ SANITY CHECK (dummy, clamped ±{clamp_val}): logit range {logit_range[0]:.2f} to {logit_range[1]:.2f}")
                    except Exception as e:
                        self.safe_debug_print(f"  ⚠️  SANITY CHECK FAILED: {e}")
            
            # After validation, save both teacher states without Dice or percentile gating
            teacher_ema_state_after_val = safe_state_for_save(self.teacher_ema)
            self._teacher_state_for_checkpoint = teacher_state_after_val
            self._teacher_state_source = "live"
            self._teacher_best_dice = getattr(self, "_last_teacher_dice", None)
            self._teacher_ema_state_for_checkpoint = teacher_ema_state_after_val
            self._teacher_state_preval = teacher_state_before_val
            self._update_history(train_loss, train_sup, train_cons, train_teacher, avg_q, best_q, val_losses)
            self._log_epoch(train_loss, train_sup, train_cons, train_teacher, avg_q, best_q, val_losses)
            self._step_schedulers(opt_flags)
            self._maybe_save_checkpoint(epoch, val_losses["teacher"])
            if self._check_early_stopping():
                break
        self._finalize_training()

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        for name, student in self.students.items():
            student.load_state_dict(checkpoint["students"][name])
        self.teacher.load_state_dict(checkpoint["teacher"])
        if "teacher_ema" in checkpoint:
            self.teacher_ema.load_state_dict(checkpoint["teacher_ema"])
        else:
            self.teacher_ema.load_state_dict(self.teacher.state_dict())
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        if "best_val_losses" in checkpoint:
            self.best_val_losses = checkpoint["best_val_losses"]
        if "early_stopping_counter" in checkpoint:
            self.early_stopping_counter = checkpoint["early_stopping_counter"]
        if "history" in checkpoint:
            self.history = checkpoint["history"]
        print(f"Loaded checkpoint from epoch {self.current_epoch}")

    # RECOVERY MODE REMOVED - was causing issues
    # All recovery mode functions have been removed
    
    def train_epoch(self):
        """
        STEP-BY-STEP TRAINING PROCESS:
        1. Set models to train mode
        2. For each batch:
           a. Forward pass (students + teacher)
           b. Compute losses (supervised + unlabeled)
           c. Backward pass and update
        3. Update EMA
        4. Log diagnostics
        """
        if self.debug_mode or self.current_epoch <= 2:
            print(f"\n{'='*80}")
            print(f"[TRAIN EPOCH {self.current_epoch + 1}] STEP-BY-STEP TRAINING PROCESS")
            print(f"{'='*80}")
            print(f"  [STEP 1] Setting models to train mode...")
        
        # CRITICAL FIX: Use BCE stabilization from config (Tversky + BCE working configuration)
        # BCE stabilization weight is set from config during initialization (0.1)
        # This matches the working configuration from epochs 24-25
        
        # Ensure logit regularization is ON (not disabled)
        self._reduced_logit_reg = False
        
        for student in self.students.values():
            student.train()
        self.teacher.train()
        self._update_teacher_fusion_scale()

        student_updates_skipped = self.cfg.teacher_pretrain_only or (
            getattr(self.cfg, "freeze_students_during_warmup", False) and self.current_epoch < self.cfg.warmup_epochs
        )
        self._set_teacher_lr()
        
        # CRITICAL FIX: Update ROI crop epoch for curriculum (100% ROI for first 30 epochs)
        if hasattr(self.train_loader, 'dataset') and hasattr(self.train_loader.dataset, 'roi_crop_epoch'):
            self.train_loader.dataset.roi_crop_epoch = self.current_epoch

        stats = {"loss": 0.0, "sup": 0.0, "cons": 0.0, "teacher": 0.0}
        total_quality_scores: List[float] = []
        best_quality_scores: List[float] = []
        unlabeled_iter = iter(self.unlabeled_loader) if self.unlabeled_loader else None
        if self.cfg.teacher_pretrain_only:
            unlabeled_iter = None
        optimizer_step_flags = {name: False for name in self.optimizers}
        warned_no_unlabeled = False

        # Track batch debug index for detailed logging
        if not hasattr(self, '_batch_debug_idx'):
            self._batch_debug_idx = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for batch_idx, (labeled_images, labeled_masks) in enumerate(pbar):
            # Reset debug index for first batch of epoch
            if batch_idx == 0:
                self._batch_debug_idx = 0
            labeled_images = labeled_images.to(self.device)
            labeled_masks = labeled_masks.to(self.device)
            
            labeled_result = self._forward_labeled_batch(
                labeled_images,
                labeled_masks,
                student_updates_skipped,
                "weak" if self.cfg.teacher_pretrain_only else "strong"
            )
            
            if (self.debug_mode or self.current_epoch <= 2) and batch_idx == 0:
                print(f"    → Student predictions: {[f'{k}: {v.shape}' for k, v in labeled_result.student_preds.items()]}")
                print(f"    → Teacher logits shape: {labeled_result.teacher_logits.shape}")
                print(f"    → Teacher logits range: [{labeled_result.teacher_logits.min():.3f}, {labeled_result.teacher_logits.max():.3f}]")
                print(f"    → Teacher sup loss: {labeled_result.teacher_sup_loss.item():.6f}")
            self._update_student_loss_ema(labeled_result.sup_losses)
            if not self.feature_stream_validated and unlabeled_iter is None:
                self._validate_student_features(labeled_result.student_feats, tag="labeled")

            cons_losses_by_student = {name: torch.tensor(0.0, device=self.device) for name in self.students}
            teacher_consistency_factors = self._compute_teacher_consistency_factors()
            teacher_consistency_factors_for_batch = teacher_consistency_factors.copy()
            skip_pl_learning = self.current_epoch < self.cfg.warmup_epochs

            unlabeled_result, unlabeled_iter, warned_no_unlabeled = self._process_unlabeled_batch(
                unlabeled_iter,
                batch_idx,
                pbar,
                warned_no_unlabeled,
                skip_pl_learning,
                labeled_result.student_feats
            )
            total_quality_scores.extend(unlabeled_result.quality_logs[0])
            best_quality_scores.extend(unlabeled_result.quality_logs[1])
            teacher_pl_loss = unlabeled_result.teacher_pl_loss
            current_pl_weight = unlabeled_result.current_pl_weight
            loser_preds_by_student = unlabeled_result.loser_preds_by_student

            # Teacher supervised loss (already computed in _forward_labeled_batch: Focal Dice + Region Dice + SoftBoundaryLoss)
            teacher_sup_loss = labeled_result.teacher_sup_loss if labeled_result.teacher_sup_loss is not None else \
                self.supervised_loss(labeled_result.teacher_logits, labeled_masks, images=labeled_images)

            kd_gate = 1.0
            effective_pl_weight = current_pl_weight
            if current_pl_weight > 0:
                kd_gate = self._compute_teacher_kd_gate()
                effective_pl_weight = current_pl_weight * kd_gate
            feature_loss = self._compute_feature_distillation_loss(
                unlabeled_result.teacher_fused_features,
                unlabeled_result.student_concat_features
            )
            self.last_teacher_feature_loss = float(feature_loss.item()) if torch.is_tensor(feature_loss) else float(feature_loss)
            # CRITICAL: Teacher supervised weight must be high enough to prevent collapse
            # Default 0.4 ensures segmentation loss dominates over penalties
            teacher_sup_weight = getattr(self.cfg, "teacher_sup_weight", 0.4)
            sup_term = teacher_sup_weight * teacher_sup_loss
            unlabeled_term = effective_pl_weight * teacher_pl_loss + feature_loss

            if unlabeled_result.has_data:
                self._populate_consistency_losses(
                    cons_losses_by_student,
                    loser_preds_by_student,
                    teacher_consistency_factors_for_batch
                )

            batch_totals = self._update_students(
                labeled_result.sup_losses,
                cons_losses_by_student,
                student_updates_skipped,
                optimizer_step_flags
            )

            grad_scale = self._get_unlabeled_grad_scale()
            self.last_unlabeled_grad_scale = grad_scale
            # ENHANCED DIAGNOSTIC: Track detailed teacher logit statistics during training
            with torch.no_grad():
                teacher_logits_sample = labeled_result.teacher_logits.detach()
                logits_flat = teacher_logits_sample.flatten().cpu().numpy()
                # Compute full percentile suite for deep diagnosis
                p1 = np.percentile(logits_flat, 1)
                p5 = np.percentile(logits_flat, 5)
                p25 = np.percentile(logits_flat, 25)
                p50 = np.percentile(logits_flat, 50)
                p75 = np.percentile(logits_flat, 75)
                p95 = np.percentile(logits_flat, 95)
                p99 = np.percentile(logits_flat, 99)
                logit_mean = float(logits_flat.mean())
                logit_std = float(logits_flat.std())
                self.last_teacher_logit_percentiles = (p1, p5, p25, p50, p75, p95, p99)
                self.last_teacher_logit_mean = logit_mean
                self.last_teacher_logit_std = logit_std
                # Clamp occupancy and health tracking
                clamp_frac = float((np.abs(logits_flat) >= (self.clamp_val - 1e-3)).mean())
                self.last_teacher_clamp_occupancy = clamp_frac
                health_info = self._compute_teacher_health(labeled_result.teacher_logits.detach(), self.clamp_val)
                self._last_teacher_health = health_info
                
                # Compute teacher confidence statistics
                teacher_probs = torch.sigmoid(teacher_logits_sample)
                teacher_conf_high = (teacher_probs > 0.9).float().mean().item()
                teacher_conf_medium = (teacher_probs > 0.7).float().mean().item()
                self.last_teacher_conf_high = teacher_conf_high
                self.last_teacher_conf_medium = teacher_conf_medium
                self._enforce_bce_stabilizer(health_info)
            
            self._update_teacher(
                sup_term,
                unlabeled_term,
                grad_scale,
                optimizer_step_flags
            )
            kd_loss_value = float(teacher_pl_loss.item()) if torch.is_tensor(teacher_pl_loss) else float(teacher_pl_loss)
            self.last_teacher_aux_losses = {
                "kd_gate": float(kd_gate),
                "kd_weight": float(effective_pl_weight),
                "kd_loss": kd_loss_value,
                "feat": float(feature_loss.item()) if torch.is_tensor(feature_loss) else float(feature_loss)
            }

            stats["loss"] += batch_totals["total"]
            stats["sup"] += batch_totals["sup"]
            stats["cons"] += batch_totals["cons"]
            stats["teacher"] += float((sup_term + unlabeled_term).item())

            pbar.set_postfix({
                "loss": f"{stats['loss'] / (batch_idx + 1):.4f}",
                "sup": f"{stats['sup'] / (batch_idx + 1):.4f}",
                "cons": f"{stats['cons'] / (batch_idx + 1):.4f}"
            })

        avg_quality = float(np.mean(total_quality_scores)) if total_quality_scores else 0.0
        avg_best_quality = float(np.mean(best_quality_scores)) if best_quality_scores else 0.0
        num_batches = len(self.train_loader)
        return (
            stats["loss"] / num_batches,
            stats["sup"] / num_batches,
            stats["cons"] / num_batches,
            stats["teacher"] / num_batches,
            avg_quality,
            avg_best_quality,
            optimizer_step_flags
        )

    def validate(self):
        clamp_val = getattr(self.cfg, "clamp_logits", getattr(self.cfg, "logit_clamp_value", None))
        # Fallback to trainer clamp if cfg is missing/None/invalid
        if clamp_val is None or not isinstance(clamp_val, (int, float)) or math.isnan(clamp_val):
            clamp_val = getattr(self, "clamp_val", 4.0)
        if clamp_val is None:
            clamp_val = 4.0
        #region agent log
        try:
            _clamp_dump = clamp_val if isinstance(clamp_val, (int, float, bool)) else str(clamp_val)
            with open(r"d:\2024-2027\Final project\CC-SSL\.cursor\debug.log", "a") as _f:
                _f.write(json.dumps({
                    "sessionId": "debug-session",
                    "runId": "pre-fix",
                    "hypothesisId": "H1",
                    "location": "ccssl_trainer.validate:clamp_init",
                    "message": "Computed clamp_val and cfg sources",
                    "data": {
                        "clamp_val_repr": _clamp_dump,
                        "cfg_has_clamp_logits": hasattr(self.cfg, "clamp_logits"),
                        "cfg_clamp_logits": getattr(self.cfg, "clamp_logits", "MISSING"),
                        "cfg_logit_clamp_value": getattr(self.cfg, "logit_clamp_value", "MISSING"),
                        "current_epoch": self.current_epoch + 1
                    },
                    "timestamp": int(time.time() * 1000)
                }) + "\n")
        except Exception:
            pass
        #endregion
        for student in self.students.values():
            student.eval()
        self.teacher.eval()
        eval_teacher = self._get_eval_teacher_model()
        eval_teacher.eval()

        total_loss = {"teacher": 0.0}
        student_loss_totals = {name: 0.0 for name in self.students}
        total_loss_teacher_live = 0.0
        total_loss_teacher_ema = 0.0
        total_loss_teacher_swa = 0.0
        swa_batches = 0
        num_batches = 0

        metrics_calc = SegmentationMetrics()
        # CRITICAL: Track teacher segmentation metrics to detect collapse
        teacher_dice_scores = []
        teacher_ema_dice_scores = []
        teacher_logit_stats = []
        sample_saved = False  # Flag to save only one sample per epoch (live during loop)
        saved_sample = None   # Store tensors to save after validation completes
        last_batch = None     # Fallback: store latest batch in case capture fails
        print(f"[VISUAL] Validation loop starting with {len(self.val_loader)} batches", flush=True)
        with torch.no_grad():
            for batch_idx, (labeled_images, labeled_masks) in enumerate(tqdm(self.val_loader, desc="Validation")):
                if batch_idx < 3:
                    print(f"[VISUAL] Validation batch {batch_idx}", flush=True)
                labeled_images = labeled_images.to(self.device)
                labeled_masks = labeled_masks.to(self.device)

                preds = {name: model(labeled_images) for name, model in self.students.items()}
                student_feats = {name: self._extract_student_feature(self.students[name]) for name in self.students}
                teacher_features = self._build_feature_list(student_feats)
                teacher_live_logits = self.teacher(labeled_images, teacher_features)
                #region agent log
                try:
                    _clamp_dump = clamp_val if isinstance(clamp_val, (int, float, bool)) else str(clamp_val)
                    _logit_stats = {"is_none": teacher_live_logits is None}
                    if teacher_live_logits is not None:
                        _logit_stats.update({
                            "shape": list(teacher_live_logits.shape),
                            "min": float(teacher_live_logits.min().item()),
                            "max": float(teacher_live_logits.max().item()),
                            "mean": float(teacher_live_logits.mean().item())
                        })
                    with open(r"d:\2024-2027\Final project\CC-SSL\.cursor\debug.log", "a") as _f:
                        _f.write(json.dumps({
                            "sessionId": "debug-session",
                            "runId": "pre-fix",
                            "hypothesisId": "H2",
                            "location": "ccssl_trainer.validate:pre_clamp",
                            "message": "Teacher logits before clamp",
                            "data": {
                                "clamp_val_repr": _clamp_dump,
                                "logit_stats": _logit_stats
                            },
                            "timestamp": int(time.time() * 1000)
                        }) + "\n")
                except Exception:
                    pass
                #endregion
                # Clamp teacher logits to match training-time stabilization
                teacher_live_logits = teacher_live_logits.clamp(-clamp_val, clamp_val)
                #region agent log
                try:
                    _logit_stats_post = {"is_none": teacher_live_logits is None}
                    if teacher_live_logits is not None:
                        _logit_stats_post.update({
                            "shape": list(teacher_live_logits.shape),
                            "min": float(teacher_live_logits.min().item()),
                            "max": float(teacher_live_logits.max().item()),
                            "mean": float(teacher_live_logits.mean().item())
                        })
                    with open(r"d:\2024-2027\Final project\CC-SSL\.cursor\debug.log", "a") as _f:
                        _f.write(json.dumps({
                            "sessionId": "debug-session",
                            "runId": "pre-fix",
                            "hypothesisId": "H3",
                            "location": "ccssl_trainer.validate:post_clamp",
                            "message": "Teacher logits after clamp",
                            "data": _logit_stats_post,
                            "timestamp": int(time.time() * 1000)
                        }) + "\n")
                except Exception:
                    pass
                #endregion
                teacher_ema_logits = self.teacher_ema(labeled_images, teacher_features)
                # CRITICAL FIX: Clamp EMA logits to prevent explosion
                teacher_ema_logits = teacher_ema_logits.clamp(-clamp_val, clamp_val)
                # Track EMA health
                self._last_teacher_ema_health = self._compute_teacher_health(teacher_ema_logits, clamp_val)
                teacher_swa_logits = None
                if self.swa_eval_ready and self.teacher_swa is not None:
                    teacher_swa_logits = self.teacher_swa(labeled_images, teacher_features)

                eval_logits = eval_teacher(labeled_images, teacher_features)
                total_loss["teacher"] += self.supervised_loss(eval_logits, labeled_masks).item()
                for name in self.students:
                    student_loss = self.supervised_loss(preds[name], labeled_masks).item()
                    student_loss_totals[name] += student_loss
                total_loss_teacher_live += self.supervised_loss(teacher_live_logits, labeled_masks).item()
                total_loss_teacher_ema += self.supervised_loss(teacher_ema_logits, labeled_masks).item()
                if teacher_swa_logits is not None:
                    total_loss_teacher_swa += self.supervised_loss(teacher_swa_logits, labeled_masks).item()
                    swa_batches += 1
                
        # CRITICAL: Monitor teacher segmentation performance
        # FIX: Use soft-threshold (mean-based) instead of hard 0.5 to avoid early full-black collapse
        teacher_probs = torch.sigmoid(teacher_live_logits)
        teacher_ema_probs = torch.sigmoid(teacher_ema_logits)
        # Soft-threshold: use mean of probabilities instead of fixed 0.5
        # During early epochs, keep it low to avoid all-FG / all-BG swings
        soft_threshold = teacher_probs.mean().item()
        # Clamp threshold to reasonable range [0.1, 0.7] to avoid extreme values
        soft_threshold = max(0.1, min(0.7, soft_threshold))
        if self.current_epoch < 10:
            soft_threshold = min(soft_threshold, 0.2)
        # If logits are clamped/saturated, avoid removing BCE and avoid high thresholds
        teacher_clamped = (teacher_live_logits.abs() >= (self.clamp_val - 1e-3)).float().mean().item()
        if teacher_clamped > 0.5:
            soft_threshold = min(soft_threshold, 0.2)
        teacher_metrics = metrics_calc.compute_all_metrics(teacher_probs, labeled_masks, threshold=soft_threshold)
        teacher_ema_metrics = metrics_calc.compute_all_metrics(teacher_ema_probs, labeled_masks, threshold=soft_threshold)
        teacher_dice_scores.append(teacher_metrics['dice'])
        teacher_ema_dice_scores.append(teacher_ema_metrics['dice'])
        
        # Store logits and masks for threshold calibration
        if not hasattr(self, '_val_logits_for_calibration'):
            self._val_logits_for_calibration = []
            self._val_masks_for_calibration = []
        self._val_logits_for_calibration.append(teacher_live_logits.detach().cpu())
        self._val_masks_for_calibration.append(labeled_masks.detach().cpu())
        
        # Track logit statistics (clamped logits)
        logit_min = teacher_live_logits.min().item()
        logit_max = teacher_live_logits.max().item()
        logit_mean = teacher_live_logits.mean().item()
        teacher_logit_stats.append((logit_min, logit_max, logit_mean))
        # Cache logits for percentile diagnostics
        self.last_teacher_logits = teacher_live_logits.detach()
        # Track last batch for fallback saving
        last_batch = {
            "images": labeled_images[0:1].detach().cpu(),
            "masks": labeled_masks[0:1].detach().cpu(),
            "logits": teacher_live_logits[0:1].detach().cpu(),
            "metrics": teacher_metrics,
            "epoch": self.current_epoch + 1,
            "threshold": soft_threshold
        }
        
        # Capture first batch sample to save after validation loop completes
        if not sample_saved and batch_idx == 0:
            print(f"[VISUAL] Capturing validation batch 0 for post-validation save", flush=True)
            if hasattr(self, '_last_calibration') and self._last_calibration is not None:
                vis_threshold = self._last_calibration['thr']
            else:
                vis_threshold = soft_threshold
            saved_sample = {
                "images": labeled_images[0:1].detach().cpu(),
                "masks": labeled_masks[0:1].detach().cpu(),
                "logits": teacher_live_logits[0:1].detach().cpu(),
                "metrics": teacher_metrics,
                "epoch": self.current_epoch + 1,
                "threshold": vis_threshold
            }
            sample_saved = True
                
        num_batches += 1
        
        # CRITICAL: Log teacher segmentation metrics and detect collapse
        if teacher_dice_scores:
            avg_teacher_dice = np.mean(teacher_dice_scores)
            avg_teacher_ema_dice = np.mean(teacher_ema_dice_scores) if teacher_ema_dice_scores else 0.0
            avg_logit_min, avg_logit_max, avg_logit_mean = np.mean(teacher_logit_stats, axis=0)
            
            # Compute logit percentiles from all validation logits (concatenated)
            p1 = p25 = p50 = p75 = p95 = p99 = float("nan")
            if hasattr(self, '_val_logits_for_calibration') and len(self._val_logits_for_calibration) > 0:
                all_val_logits = torch.cat(self._val_logits_for_calibration, dim=0).view(-1)
                # Update cached stats from validation (prevents stale training stats in deep diag)
                self.last_teacher_logit_mean = float(all_val_logits.mean().item())
                self.last_teacher_logit_std = float(all_val_logits.std(unbiased=False).item())
                pcts = torch.quantile(all_val_logits, torch.tensor([0.01, 0.25, 0.50, 0.75, 0.95, 0.99]))
                p1, p25, p50, p75, p95, p99 = pcts.tolist()
                self.last_teacher_logits = all_val_logits  # cache flattened for diagnostics
                self.last_teacher_logit_percentiles = (p1, p25, p50, p75, p95, p99)
                # Clamp occupancy and health check on validation logits
                clamp_frac = float((all_val_logits.abs() >= (self.clamp_val - 1e-4)).float().mean().item())
                self.last_teacher_clamp_occupancy = clamp_frac
                health_info = self._compute_teacher_health(all_val_logits, clamp_val)
                self._last_teacher_health = health_info
                # Validation confidence stats (for deep diag)
                val_probs = torch.sigmoid(all_val_logits)
                self.last_teacher_conf_high = float((val_probs > 0.9).float().mean().item())
                self.last_teacher_conf_medium = float((val_probs > 0.7).float().mean().item())
                self.safe_debug_print(f"[VAL][Epoch {self.current_epoch + 1}] Teacher Dice: {avg_teacher_dice:.4f} (EMA: {avg_teacher_ema_dice:.4f}), "
                                     f"Logits: min={avg_logit_min:.2f}, max={avg_logit_max:.2f}, mean={avg_logit_mean:.2f}")
                self.safe_debug_print(f"[VAL][Epoch {self.current_epoch + 1}] Logit percentiles (all val): p1={p1:.2f}, p25={p25:.2f}, p50={p50:.2f}, p75={p75:.2f}, p95={p95:.2f}, p99={p99:.2f}")
                health_str = f"var={health_info.get('var'):.4f} p10={health_info.get('p10'):.2f} p50={health_info.get('p50'):.2f} p90={health_info.get('p90'):.2f} clamp={clamp_frac:.3f} ok={health_info.get('ok')}"
                self.safe_debug_print(f"[HEALTH][Epoch {self.current_epoch + 1}] {health_str}")
                self._enforce_bce_stabilizer(health_info)
            
            # Actionable thresholds (if percentiles available)
            if not np.isnan(p50):
                if p50 < -4.5:
                    self.safe_debug_print(f"  🚨 ROLLBACK: p50={p50:.2f} < -4.5 → Set kd_weight=0, cons_weight=0, bce_stab=0.1, LR=2.5e-5")
                elif p50 < -4.0:
                    self.safe_debug_print(f"  ⚠️  WARNING: p50={p50:.2f} < -4.0 → Monitor closely")
                elif p50 < -1.0:
                    self.safe_debug_print(f"  ℹ️  INFO: p50={p50:.2f} < -1.0 → Keep BCE stabilization until p50 > -1.0 AND Dice > 0.35")
                elif p50 > -0.5:
                    self.safe_debug_print(f"  ✅ GOOD: p50={p50:.2f} > -0.5 → Can remove BCE stabilization")
            
            # Dice threshold check
            if avg_teacher_dice < 0.20:
                self.safe_debug_print(f"  🚨 ROLLBACK: Dice={avg_teacher_dice:.4f} < 0.20 → Rollback immediately")
            elif avg_teacher_dice < 0.35:
                self.safe_debug_print(f"  ⚠️  WARNING: Dice={avg_teacher_dice:.4f} < 0.35 → Keep BCE stabilization")
            elif avg_teacher_dice >= 0.40 and (np.isnan(p50) or p50 > -1.0):
                self.safe_debug_print(f"  ✅ READY: Dice={avg_teacher_dice:.4f} >= 0.40 AND p50={p50 if not np.isnan(p50) else float('nan'):.2f} > -1.0 → Can remove BCE and ramp KD/cons")
            
            # Store teacher Dice for consistency weight gating
            self._last_teacher_dice = avg_teacher_dice
            self._last_teacher_ema_dice = avg_teacher_ema_dice
            
            # AUTO-RECOVERY: Automatic collapse detection and recovery mode entry
            # Get p50 from logit percentiles if available
            p50 = None
            if hasattr(self, 'last_teacher_logit_percentiles') and self.last_teacher_logit_percentiles is not None:
                if len(self.last_teacher_logit_percentiles) == 7:
                    _, _, _, p50, _, _, _ = self.last_teacher_logit_percentiles
                elif len(self.last_teacher_logit_percentiles) == 3:
                    _, p50, _ = self.last_teacher_logit_percentiles
            
            # CRITICAL FIX: Recovery mode DISABLED - it was causing opposite collapse (all-background)
            # Recovery mode was forcing BCE=0.15 which pushed logits more negative, making things worse
            # Just log warnings instead of triggering recovery
            if avg_teacher_dice < 0.01:
                self.safe_debug_print(f"  ⚠️  WARNING: Teacher Dice={avg_teacher_dice:.4f} < 0.01 (RECOVERY MODE DISABLED)")
            elif p50 is not None and p50 < -4.0:
                self.safe_debug_print(f"  ⚠️  WARNING: p50={p50:.2f} < -4.0 (RECOVERY MODE DISABLED - logits may be negative but training continues)")
            elif avg_teacher_dice < 0.20:
                self.safe_debug_print(f"  ⚠️  WARNING: Teacher Dice={avg_teacher_dice:.4f} < 0.20 (RECOVERY MODE DISABLED)")
            elif avg_teacher_dice < 0.25 and avg_logit_mean < -4.0:
                self.safe_debug_print(f"  ⚠️  WARNING: Teacher Dice={avg_teacher_dice:.4f} < 0.25 AND mean logit={avg_logit_mean:.2f} < -4.0 (RECOVERY MODE DISABLED)")
            
            # Check confidence vs Dice mismatch (high confidence but low Dice = collapse)
            if hasattr(self, 'last_teacher_conf_high') and self.last_teacher_conf_high is not None:
                if self.last_teacher_conf_high > 0.6 and avg_teacher_dice < 0.25:
                    self.safe_debug_print(f"  ⚠️  WARNING: >60% pixels confident (>0.9) but Dice={avg_teacher_dice:.4f} < 0.25 (RECOVERY MODE DISABLED)")
            
            # CRITICAL FIX: Recovery mode DISABLED - it was causing opposite collapse
            # Check recovery exit criteria (disabled)
            # if hasattr(self, '_recovery_mode_active') and self._recovery_mode_active:
            #     self._check_recovery_exit()
            
            # Run calibration search on validation set (if we have logits)
            if hasattr(self, '_val_logits_for_calibration') and len(self._val_logits_for_calibration) > 0:
                all_val_logits = torch.cat(self._val_logits_for_calibration, dim=0)
                all_val_masks = torch.cat(self._val_masks_for_calibration, dim=0)
                calibration_result = self._calibrate_logits_on_val(all_val_logits, all_val_masks)
                self._last_calibration = calibration_result
                self.safe_debug_print(f"  [CALIB] Best calibration: T={calibration_result['T']:.2f}, b={calibration_result['b']:.2f}, thr={calibration_result['thr']:.2f}, Dice={calibration_result['dice']:.4f}")
                
                # Clear calibration cache for next epoch
                self._val_logits_for_calibration = []
                self._val_masks_for_calibration = []
            
            if avg_logit_mean < -5.0:
                self.safe_debug_print(f"  ⚠️  CRITICAL: Teacher mean logit={avg_logit_mean:.2f} < -5.0. Teacher predicting all background!")

        # CRITICAL: Restore train mode after validation (no EMA update during validation)
        for student in self.students.values():
            student.train()
        self.teacher.train()

        # Save captured sample after validation completes
        if saved_sample is not None:
            save_dir = os.path.join(self.cfg.checkpoint_dir, "epoch_predictions")
            os.makedirs(save_dir, exist_ok=True)
            print(f"[VISUAL] Saving captured sample to {save_dir} (epoch {saved_sample['epoch']})", flush=True)
            self._save_epoch_prediction_sample(
                saved_sample["images"],
                saved_sample["masks"],
                saved_sample["logits"],
                saved_sample["metrics"],
                saved_sample["epoch"],
                threshold=saved_sample["threshold"]
            )
            print(f"[VISUAL] Save call completed (epoch {saved_sample['epoch']})", flush=True)
        elif last_batch is not None:
            save_dir = os.path.join(self.cfg.checkpoint_dir, "epoch_predictions")
            os.makedirs(save_dir, exist_ok=True)
            print(f"[VISUAL] No captured sample; using last validation batch fallback to {save_dir} (epoch {last_batch['epoch']})", flush=True)
            self._save_epoch_prediction_sample(
                last_batch["images"],
                last_batch["masks"],
                last_batch["logits"],
                last_batch["metrics"],
                last_batch["epoch"],
                threshold=last_batch["threshold"]
            )
            print(f"[VISUAL] Save call completed (fallback, epoch {last_batch['epoch']})", flush=True)
        else:
            print(f"[VISUAL] No saved sample captured this epoch; skipping save. sample_saved={sample_saved}", flush=True)

        print(f"[VISUAL] End of validation: sample_saved={sample_saved}, saved_sample_present={saved_sample is not None}", flush=True)

        losses = {
            "teacher": total_loss["teacher"] / num_batches,
            "teacher_live": total_loss_teacher_live / num_batches,
            "teacher_ema_loss": total_loss_teacher_ema / num_batches,
            "teacher_swa_loss": (total_loss_teacher_swa / swa_batches) if swa_batches > 0 else None
        }
        for name in self.student_names:
            key = self.student_loss_keys[name]
            losses[key] = student_loss_totals[name] / num_batches
        self.last_val_losses = {"teacher": losses["teacher"]}
        for name in self.student_names:
            key = self.student_loss_keys[name]
            self.last_val_losses[key] = losses[key]
        self._maybe_reset_teacher_ema(losses)
        return losses

    # ---------------------------------------------------------------------
    # Helper methods extracted from legacy trainer
    # ---------------------------------------------------------------------
    def _set_teacher_lr(self):
        # CRITICAL FIX: Recovery mode DISABLED - it was causing opposite collapse
        # Always use normal teacher LR (3e-5 from config)
        # if hasattr(self, '_recovery_mode_active') and self._recovery_mode_active:
        #     recovery_teacher_lr = getattr(self.cfg, "recovery_teacher_lr", 1e-4)
        #     for group in self.optimizers["teacher"].param_groups:
        #         group["lr"] = recovery_teacher_lr
        #     return  # Don't apply warmup/curriculum during recovery
        
        # CRITICAL FIX: Teacher warm-up curriculum for thin boundaries
        # Low LR (5e-5) for first 10 epochs, then warm to default (1e-4)
        # This prevents teacher from diverging on thin boundary patterns
        teacher_warmup_epochs = getattr(self.cfg, "teacher_warmup_epochs", 10)
        teacher_warmup_lr = min(getattr(self.cfg, "teacher_warmup_lr", 1e-5), 1e-5)
        
        # Get default LR - ensure it's not None
        default_lr = self.teacher_default_lr
        if default_lr is None:
            # Fallback: use base learning rate from config
            default_lr = getattr(self.cfg, "learning_rate", 1e-4)
            self.teacher_default_lr = default_lr
        # HARD CAP: never exceed 1e-5
        default_lr = min(default_lr, 1e-5)
        self.teacher_default_lr = default_lr
        
        if self.current_epoch < teacher_warmup_epochs:
            # Warm-up phase: use low LR
            target_lr = teacher_warmup_lr
        else:
            # After warm-up: use default LR
            target_lr = default_lr
        
        # Ensure target_lr is not None
        if target_lr is None:
            target_lr = 1e-5  # Final fallback (safer for teacher)
        target_lr = min(target_lr, 1e-5)
        
        target_wd = self.teacher_base_weight_decay
        if target_wd is None:
            target_wd = getattr(self.cfg, "weight_decay", 1e-5)
        
        for group in self.optimizers["teacher"].param_groups:
            group["lr"] = target_lr
            group["weight_decay"] = target_wd

    def _forward_labeled_batch(self, labeled_images, labeled_masks, student_updates_skipped, teacher_view_strength):
        student_preds = {}
        student_feats = {}
        sup_losses = {}
        for name, student in self.students.items():
            enable_grad = not (student_updates_skipped or name in self.frozen_students)
            labeled_view = self._apply_student_view(labeled_images, name)
            with torch.set_grad_enabled(enable_grad):
                student_preds[name] = student(labeled_view)
            student_feats[name] = self._extract_student_feature(student)
            # Supervised loss: DWFP (primary) or legacy fallback if DWFP disabled
            sup_losses[name] = self.supervised_loss(student_preds[name], labeled_masks, images=labeled_images)

        teacher_view = self._apply_teacher_view(labeled_images, strength=teacher_view_strength)
        teacher_features = self._build_feature_list(student_feats)

        clamp_val = self.clamp_val
        teacher_outputs = self.teacher(teacher_view, teacher_features, return_dict=True)
        teacher_logits = teacher_outputs["logits"]

        # CRITICAL FIX: Teacher MUST have direct segmentation supervision
        # Without this, teacher learns to minimize penalties by outputting zeros
        # Loss: DWFP (primary) or legacy fallback if DWFP disabled
        teacher_sup_loss = self.supervised_loss(teacher_logits, labeled_masks, images=labeled_images)

        # Store raw loss for diagnostics (before clamping/blending)
        self.last_teacher_sup_loss_raw = float(teacher_sup_loss.item())
        
        # CRITICAL FIX: Clamp logits to prevent explosion
        teacher_logits_clamped = teacher_logits.clamp(-clamp_val, clamp_val)
        
        # Use clamped logits for loss computation to prevent extreme gradients
        teacher_sup_loss_clamped = self.supervised_loss(teacher_logits_clamped, labeled_masks, images=labeled_images)
        # Blend original and clamped loss (mostly clamped to prevent collapse, but preserve some original signal)
        teacher_sup_loss = 0.8 * teacher_sup_loss_clamped + 0.2 * teacher_sup_loss
        
        # CRITICAL FIX: Asymmetric logit regularization (only penalize large positive logits)
        # Symmetric L2 regularization (logits^2) is COUNTERPRODUCTIVE during collapse:
        # - When logits are -5.0, regularization penalizes (-5)^2 = 25
        # - Model tries to reduce penalty → makes logits less negative
        # - But "less negative" still = all background → stuck in collapse
        # Solution: Only penalize large POSITIVE logits (prevent overconfidence on FG)
        # Allow negative logits to recover without penalty
        initial_logit_reg = getattr(self.cfg, "logit_reg_weight", 0.01)
        # CRITICAL FIX: Recovery mode DISABLED - always keep logit reg ON
        # if hasattr(self, '_reduced_logit_reg') and self._reduced_logit_reg:
        #     # Recovery mode: disable logit reg entirely
        #     effective_reg_weight = 0.0
        # CRITICAL FIX: Keep logit regularization active longer to prevent collapse
        # Reducing from 0.01 to 0.001 after epoch 20 was too aggressive and caused collapse at epoch 27
        # Keep it at 0.01 until epoch 30, then gradually reduce
        if self.current_epoch <= 30:
            effective_reg_weight = initial_logit_reg  # Keep at 0.01 until epoch 30
        elif self.current_epoch <= 40:
            effective_reg_weight = initial_logit_reg * 0.5  # Reduce to 0.005 at epoch 31-40
        else:
            effective_reg_weight = initial_logit_reg * 0.1  # Reduce to 0.001 after epoch 40
        
        # ASYMMETRIC: Only penalize positive logits (prevent overconfidence)
        # Negative logits are allowed to recover without penalty
        # If current batch has effectively zero positive mass, disable reg to let logits move up
        with torch.no_grad():
            pos_frac_batch = float((teacher_logits > 0).float().mean().item())
        if pos_frac_batch < 0.05 and torch.median(teacher_logits.detach()).item() < 0:
            logit_reg = torch.tensor(0.0, device=teacher_logits.device)
        else:
            positive_logits = torch.clamp(teacher_logits, min=0.0)  # Only positive values
            logit_reg = effective_reg_weight * (positive_logits ** 2).mean()
        self.last_teacher_logit_reg = float(logit_reg.item())
        teacher_sup_loss = teacher_sup_loss + logit_reg
        
        # CRITICAL FIX: Confidence penalty (optional, can be disabled via config)
        # Original penalty was: confidence * (1 - quality) which penalized ALL confidence when quality < 1
        # This caused teacher to learn: "never be confident" → all negative logits
        use_confidence_penalty = getattr(self.cfg, "use_confidence_penalty", False)
        if use_confidence_penalty and self.quality_score_ema is not None:
            confidence_quality_weight = getattr(self.cfg, "confidence_quality_weight", 0.05)
            confidence_quality_threshold = getattr(self.cfg, "confidence_quality_threshold", 0.6)
            
            teacher_probs = torch.sigmoid(teacher_logits)
            teacher_confidence = teacher_probs.mean()
            quality_score = float(self.quality_score_ema)
            
            # Only penalize when teacher is confident AND wrong (low quality AND high confidence)
            # This prevents teacher from being overconfident on bad predictions
            if quality_score < confidence_quality_threshold and teacher_confidence > 0.3:
                confidence_penalty = confidence_quality_weight * teacher_confidence * (confidence_quality_threshold - quality_score)
                self.last_teacher_confidence_penalty = float(confidence_penalty.item())
                teacher_sup_loss = teacher_sup_loss + confidence_penalty
            else:
                self.last_teacher_confidence_penalty = 0.0
            # If quality is good OR confidence is low, no penalty (teacher can be confident when correct)

        return LabeledBatchResult(student_preds, student_feats, sup_losses, teacher_logits, teacher_features, teacher_sup_loss)

    def _empty_unlabeled_result(self):
        zero = torch.tensor(0.0, device=self.device)
        loser_dict = {name: [] for name in self.students}
        return UnlabeledBatchResult(
            has_data=False,
            teacher_pl_loss=zero,
            current_pl_weight=0.0,
            loser_preds_by_student=loser_dict,
            teacher_pred_consistency=None,
            quality_weights_filtered=None,
            raw_quality_scores=None,
            quality_logs=([], []),
            quality_stats=(0.0, 0.0, 0.0),
            teacher_fused_features=None,
            student_concat_features=None
        )

    def _process_unlabeled_batch(self, unlabeled_iter, batch_idx, pbar, warned_no_unlabeled, skip_pl_learning, fallback_feats):
        clamp_val = self.clamp_val if hasattr(self, "clamp_val") else getattr(self.cfg, "clamp_logits", getattr(self.cfg, "logit_clamp_value", 5.0))
        if clamp_val is None:
            clamp_val = 5.0
        result = self._empty_unlabeled_result()
        if unlabeled_iter is None or (self.device.type == "cpu" and self.skip_unlabeled_on_cpu):
            return result, unlabeled_iter, warned_no_unlabeled

        unlabeled_batch, unlabeled_iter = self._next_unlabeled_batch(unlabeled_iter)
        if unlabeled_batch is None:
            if not warned_no_unlabeled:
                self.safe_debug_print("⚠️  WARNING: Unlabeled loader returned no batches. Falling back to supervised-only updates.")
            return result, unlabeled_iter, True
 
        unlabeled_images = unlabeled_batch[0] if isinstance(unlabeled_batch, tuple) else unlabeled_batch
        unlabeled_images = unlabeled_images.to(self.device)
        if self.cpu_unlabeled_batch_size and unlabeled_images.shape[0] > self.cpu_unlabeled_batch_size:
            original = unlabeled_images.shape[0]
            unlabeled_images = unlabeled_images[:self.cpu_unlabeled_batch_size]
            print(f"   [CPU] Reduced unlabeled batch size from {original} to {self.cpu_unlabeled_batch_size} for Swin-UNet")

        student_unlabeled_views = {name: self._apply_student_view(unlabeled_images, name) for name in self.students}
        teacher_unlabeled_view = self._apply_teacher_view(unlabeled_images, strength="strong")

        student_preds_unlabeled = {}
        student_feats_unlabeled = {}
        for name, student in self.students.items():
            if name == "B" and self.device.type == "cpu":
                pbar.set_postfix({"status": f"Student B (Swin-UNet) on CPU - processing...", "note": "Ensemble distillation requires all students"})
                pbar.refresh()
                start = time.time()
            with torch.no_grad():
                student_preds_unlabeled[name] = student(student_unlabeled_views[name])
                student_feats_unlabeled[name] = self._extract_student_feature(student)
            if name == "B" and self.device.type == "cuda":
                torch.cuda.empty_cache()
            if name == "B" and self.device.type == "cpu":
                elapsed = time.time() - start
                pbar.set_postfix({"status": f"Student B completed in {elapsed:.1f}s", "note": "Ensemble distillation requires all students"})
                pbar.refresh()

        if not self.feature_stream_validated:
            self._validate_student_features(student_feats_unlabeled, tag="unlabeled")
        teacher_student_feats_unlabeled = self._build_feature_list(student_feats_unlabeled)

        predictions_list = [student_preds_unlabeled[name] for name in self.student_names]
        scores = self.judge(predictions_list, unlabeled_images)
        judge_momentum = getattr(self.cfg, "judge_smoothing_momentum", 0.6)
        if self.judge_score_running_avg is None:
            self.judge_score_running_avg = scores.mean(dim=0)
        else:
            batch_avg_per_student = scores.mean(dim=0)
            self.judge_score_running_avg = (
                judge_momentum * self.judge_score_running_avg +
                (1 - judge_momentum) * batch_avg_per_student
            )

        scores_smooth = scores
        raw_quality_scores = scores_smooth.max(dim=1)[0]
        quality_weights = self._normalize_quality_tensor(raw_quality_scores)
        
        # Soft confidence weighting instead of hard gating
        use_soft_confidence = getattr(self.cfg, "use_soft_confidence", True)
        use_mask = torch.ones_like(raw_quality_scores, dtype=torch.bool)  # Always use all samples
        
        if use_soft_confidence and not skip_pl_learning and raw_quality_scores.numel() > 0:
            # CRITICAL FIX: Softer gating - slower ramp, lower max threshold
            # Old: 0.4 → 0.8 over 50 epochs (too aggressive)
            # New: 0.4 → 0.65 over 150 epochs (gentler, prevents premature SSL shutdown)
            conf_start = getattr(self.cfg, "pl_confidence_start", 0.4)
            conf_end = getattr(self.cfg, "pl_confidence_end", 0.65)  # Lowered from 0.8
            conf_ramp = getattr(self.cfg, "pl_confidence_ramp_epochs", 150)  # Extended from 50
            progress = min(1.0, max(0.0, self.current_epoch / conf_ramp))
            confidence_threshold = conf_start + (conf_end - conf_start) * progress
            
            # Soft confidence: sigmoid weighting w = sigmoid(α * (p - τ))
            sigmoid_alpha = getattr(self.cfg, "confidence_sigmoid_alpha", 10.0)
            confidence_weights = torch.sigmoid(sigmoid_alpha * (raw_quality_scores - confidence_threshold))
            # Multiply existing quality weights by confidence weights
            quality_weights = quality_weights * confidence_weights
        else:
            # Fallback: apply quality floor
            if self.current_epoch < getattr(self.cfg, "quality_force_epochs", 0):
                quality_weights = torch.ones_like(quality_weights)
            else:
                floor = getattr(self.cfg, "quality_weight_floor", 0.5)
                quality_weights = quality_weights.clamp(min=floor, max=1.0)
        total_quality_logs: List[float] = []
        best_quality_logs: List[float] = []
        batch_avg_quality = 0.0
        batch_median_quality = 0.0
        batch_std_quality = 0.0
        batch_best_quality = 0.0
        loser_preds_by_student = {name: [] for name in self.students.keys()}
        teacher_pl_loss = torch.tensor(0.0, device=self.device)
        current_pl_weight = 0.0
        teacher_pred_consistency = None
        teacher_student_feats_filtered = None
        teacher_fused_features = None
        student_concat_features = None

        # With soft confidence, we use all samples but weight them
        # No filtering needed - use_mask is always all True now
        if use_mask.sum() > 0:
            teacher_unlabeled_view_filtered = teacher_unlabeled_view
            teacher_student_feats_filtered = self._build_feature_list(student_feats_unlabeled)
            scores_filtered = scores_smooth
            quality_weights_filtered = quality_weights.detach()  # All samples, weighted by confidence
            raw_quality_filtered = raw_quality_scores
            preds_filtered = {name: student_preds_unlabeled[name] for name in self.student_names}

            for b in range(unlabeled_images.shape[0]):
                total_quality_logs.append(scores_smooth[b].mean().item())
                best_quality_logs.append(raw_quality_scores[b].item())
            batch_avg_quality = raw_quality_scores.mean().item()
            batch_median_quality = raw_quality_scores.median().item()
            batch_std_quality = raw_quality_scores.std(unbiased=False).item() if raw_quality_scores.numel() > 1 else 0.0
            batch_best_quality = raw_quality_scores.max().item()

            standardized_preds = {}
            prob_stack = []
            for name in self.student_names:
                pred = preds_filtered[name]
                if pred.dim() == 4 and pred.shape[1] > 1:
                    pred = pred[:, 0:1, :, :]
                elif pred.dim() == 3:
                    pred = pred.unsqueeze(1)
                standardized_preds[name] = pred
                prob_stack.append(torch.sigmoid(pred))
            probs = torch.stack(prob_stack, dim=1)  # (B, N, 1, H, W)

            weights = F.softmax(scores_filtered / getattr(self.cfg, "ensemble_temp", 0.5), dim=1)
            weights = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            P_target = (weights * probs).sum(dim=1).detach()

            teacher_fused_features = None
            student_concat_features = None
            if not skip_pl_learning:
                # CRITICAL: Use live teacher for KD, not EMA
                # EMA is only for validation/checkpointing to prevent over-smoothing
                teacher_outputs = self.teacher(
                    teacher_unlabeled_view_filtered,
                    teacher_student_feats_filtered,
                    return_dict=True
                )
                teacher_pred_filtered_logits = teacher_outputs["logits"]
                teacher_fused_features = teacher_outputs.get("fused")
                student_concat_features = teacher_outputs.get("student_kv")
                if P_target.dim() == 3:
                    P_target = P_target.unsqueeze(1)
                if teacher_pred_filtered_logits.dim() == 4 and teacher_pred_filtered_logits.shape[1] > 1:
                    teacher_pred_filtered_logits = teacher_pred_filtered_logits[:, 0:1, :, :]
                elif teacher_pred_filtered_logits.dim() == 3:
                    teacher_pred_filtered_logits = teacher_pred_filtered_logits.unsqueeze(1)
                # CRITICAL FIX: Always clamp logits
                teacher_pred_filtered_logits = teacher_pred_filtered_logits.clamp(-clamp_val, clamp_val)
                # CRITICAL FIX: Temperature annealing to prevent confidence collapse
                # Early: tau=2.0 stabilizes training
                # Mid: tau=6.0 after epoch 40 prevents saturation
                # Late: tau=12.0 after epoch 80 forces softer distributions
                # This breaks overconfidence and re-enables SSL influence
                base_temp = getattr(self.cfg, "teacher_distillation_temp", 2.0)
                temp_epoch_40 = getattr(self.cfg, "teacher_distillation_temp_epoch_40", 6.0)
                temp_epoch_80 = getattr(self.cfg, "teacher_distillation_temp_epoch_80", 12.0)
                
                if self.current_epoch < 40:
                    teacher_temp = base_temp  # 2.0 early
                elif self.current_epoch < 80:
                    # Linear interpolation between epoch 40 and 80
                    progress = (self.current_epoch - 40) / 40.0
                    teacher_temp = base_temp + (temp_epoch_40 - base_temp) * progress
                else:
                    # Linear interpolation after epoch 80
                    progress = min(1.0, (self.current_epoch - 80) / 40.0)  # Ramp over 40 epochs
                    teacher_temp = temp_epoch_40 + (temp_epoch_80 - temp_epoch_40) * progress
                P_target_logits = torch.logit(P_target.clamp(1e-7, 1 - 1e-7))
                teacher_pred_soft = torch.sigmoid(teacher_pred_filtered_logits / teacher_temp).clamp(1e-6, 1 - 1e-6)
                P_target_soft = torch.sigmoid(P_target_logits / teacher_temp).clamp(1e-6, 1 - 1e-6)
                diff = F.mse_loss(teacher_pred_soft, P_target_soft, reduction='none').view(P_target_soft.size(0), -1).mean(dim=1)
                teacher_pl_loss = (diff * quality_weights_filtered).mean() * (teacher_temp ** 2)
                
                # CRITICAL FIX: Asymmetric logit regularization (only penalize large positive logits)
                # See _forward_labeled_batch for explanation - symmetric reg is counterproductive
                logit_reg_weight = getattr(self.cfg, "logit_reg_weight", 0.01)
                if hasattr(self, '_reduced_logit_reg') and self._reduced_logit_reg:
                    # Recovery mode: disable logit reg entirely
                    effective_reg_weight = 0.0
                elif self.current_epoch < 30:
                    effective_reg_weight = logit_reg_weight
                else:
                    effective_reg_weight = logit_reg_weight * 0.1
                
                # ASYMMETRIC: Only penalize positive logits (allow negative recovery)
                with torch.no_grad():
                    pos_frac_batch = float((teacher_pred_filtered_logits > 0).float().mean().item())
                if pos_frac_batch < 0.05 and torch.median(teacher_pred_filtered_logits.detach()).item() < 0:
                    logit_reg = torch.tensor(0.0, device=teacher_pred_filtered_logits.device)
                else:
                    positive_logits = torch.clamp(teacher_pred_filtered_logits, min=0.0)
                    logit_reg = effective_reg_weight * (positive_logits ** 2).mean()
                teacher_pl_loss = teacher_pl_loss + logit_reg
                
                current_pl_weight = self._get_teacher_pl_weight()
                teacher_pred_consistency = torch.sigmoid(teacher_pred_filtered_logits).clamp(1e-6, 1 - 1e-6).detach()
            else:
                quality_weights_filtered = None
                # CRITICAL: Use live teacher for consistency pseudo-labels, not EMA
                teacher_pred_consistency_logits = self.teacher(
                    teacher_unlabeled_view_filtered,
                    teacher_student_feats_filtered
                )
                # CRITICAL FIX: Always clamp consistency logits to prevent saturation
                teacher_pred_consistency_logits = teacher_pred_consistency_logits.clamp(-clamp_val, clamp_val)
                teacher_pred_consistency = torch.sigmoid(teacher_pred_consistency_logits).clamp(1e-6, 1 - 1e-6).detach()

            student_names = self.student_names
            for b in range(teacher_pred_consistency.shape[0]):
                sample_scores = scores_filtered[b]
                best_student_idx = sample_scores.argmax().item()
                teacher_pseudo_sample = teacher_pred_consistency[b:b+1].detach()
                best_score = sample_scores[best_student_idx].item()
                for idx, name in enumerate(student_names):
                    student_pred_logits = standardized_preds[name][b:b+1]
                    student_pred_prob = torch.sigmoid(student_pred_logits).clamp(1e-6, 1 - 1e-6)
                    is_winner = (idx == best_student_idx)
                    gap = max(0.0, best_score - sample_scores[idx].item())
                    relative_gap = gap / (self.cfg.consistency_gap_margin + 1e-8) if self.cfg.consistency_gap_margin > 0 else (1.0 if gap > 0 else 0.0)
                    student_factor = float(np.clip(1.0 - relative_gap, self.cfg.consistency_min_factor, 1.0))
                    if is_winner:
                        student_factor *= self.cfg.consistency_winner_factor
                    # Include confidence weight for this sample (for soft confidence weighting)
                    sample_confidence_weight = float(quality_weights_filtered[b].item()) if quality_weights_filtered is not None else 1.0
                    loser_preds_by_student[name].append(
                        (student_pred_prob, teacher_pseudo_sample, raw_quality_filtered[b].item(), is_winner, student_factor, sample_confidence_weight)
                    )
        else:
            for b in range(unlabeled_images.shape[0]):
                total_quality_logs.append(scores_smooth[b].mean().item())
                best_quality_logs.append(raw_quality_scores[b].item())

        if raw_quality_scores is not None and raw_quality_scores.numel() > 0 and batch_best_quality == 0.0:
            batch_best_quality = raw_quality_scores.max().item()
        self._update_quality_trackers(batch_avg_quality, batch_best_quality, batch_std_quality)
        
        # Collect diagnostics for unlabeled batch
        self._collect_unlabeled_diagnostics(
            unlabeled_images, teacher_pred_consistency, student_preds_unlabeled,
            quality_weights_filtered, raw_quality_scores, scores_filtered
        )

        result = UnlabeledBatchResult(
            has_data=teacher_student_feats_filtered is not None,
            teacher_pl_loss=teacher_pl_loss,
            current_pl_weight=current_pl_weight,
            loser_preds_by_student=loser_preds_by_student,
            teacher_pred_consistency=teacher_pred_consistency,
            quality_weights_filtered=quality_weights_filtered,
            raw_quality_scores=raw_quality_scores,
            quality_logs=(total_quality_logs, best_quality_logs),
            quality_stats=(batch_avg_quality, batch_median_quality, batch_std_quality),
            teacher_fused_features=teacher_fused_features,
            student_concat_features=student_concat_features
        )
        return result, unlabeled_iter, warned_no_unlabeled

    def _populate_consistency_losses(self, cons_losses_by_student, loser_preds_by_student, teacher_consistency_factors_for_batch):
        weight_cache = {name: self._get_consistency_weight(name) for name in self.student_names}
        for name in self.student_names:
            entries = loser_preds_by_student[name]
            if not entries:
                cons_losses_by_student[name] = torch.tensor(0.0, device=self.device)
                continue
            per_sample_losses = []
            for entry in entries:
                # Ignore quality, fg scaling, and confidence; always use raw consistency error
                student_prob, teacher_prob = entry[0], entry[1]
                per_pixel = (teacher_prob - student_prob).pow(2)
                per_sample = per_pixel.view(per_pixel.size(0), -1).mean(dim=1)
                per_sample_losses.append(per_sample)
            losses = torch.cat(per_sample_losses)
            avg_loss = losses.mean()
            total_weight = self.cfg.consistency_alpha * weight_cache.get(name, 0.0)
            cons_losses_by_student[name] = avg_loss * total_weight

    def _update_students(self, sup_losses, cons_losses_by_student, student_updates_skipped, optimizer_step_flags):
        batch_total_loss = 0.0
        batch_sup_loss = 0.0
        batch_cons_loss = 0.0
        if student_updates_skipped:
            for name in self.students:
                loss_sup = sup_losses[name]
                loss_cons = cons_losses_by_student[name]
                batch_total_loss += (loss_sup + loss_cons).item()
                batch_sup_loss += loss_sup.item()
                batch_cons_loss += loss_cons.item()
        else:
            for name, student in self.students.items():
                if name in self.frozen_students:
                    loss_sup = sup_losses[name]
                    loss_cons = cons_losses_by_student[name]
                    batch_total_loss += (loss_sup + loss_cons).item()
                    batch_sup_loss += loss_sup.item()
                    batch_cons_loss += loss_cons.item()
                    continue
                optimizer = self.optimizers[name]
                optimizer.zero_grad()
                loss_sup = sup_losses[name]
                loss_cons = cons_losses_by_student[name]
                total_student_loss = loss_sup + loss_cons
                total_student_loss.backward()
                optimizer.step()
                optimizer_step_flags[name] = True
                batch_total_loss += total_student_loss.item()
                batch_sup_loss += loss_sup.item()
                batch_cons_loss += loss_cons.item()
        return {"total": batch_total_loss, "sup": batch_sup_loss, "cons": batch_cons_loss}

    def _update_teacher(self, sup_term, unlabeled_term, grad_scale, optimizer_step_flags):
        self._sync_student_projectors_to_clones()
        teacher_optimizer = self.optimizers["teacher"]
        teacher_optimizer.zero_grad()

        retain = unlabeled_term is not None and grad_scale != 0.0 and unlabeled_term.requires_grad
        sup_term.backward(retain_graph=retain)

        if retain:
            (unlabeled_term * grad_scale).backward()

        max_norm = getattr(self.cfg, "teacher_max_grad_norm", 1.0)
        pre_clip_norm = torch.nn.utils.clip_grad_norm_(self.teacher.parameters(), max_norm)

        # clip_grad_norm_ returns the total norm BEFORE clipping
        # After clipping: if pre_clip_norm > max_norm, gradients are scaled down (post_clip = max_norm)
        #                 if pre_clip_norm <= max_norm, gradients unchanged (post_clip = pre_clip_norm)
        pre_clip_val = float(pre_clip_norm.item() if isinstance(pre_clip_norm, torch.Tensor) else pre_clip_norm)
        post_clip_val = float(min(pre_clip_val, max_norm))  # Clipped value (max_norm if was above, else unchanged)
        self.last_teacher_grad_norm = (pre_clip_val, post_clip_val)

        teacher_optimizer.step()
        optimizer_step_flags["teacher"] = True

        self._update_teacher_ema()

        extra_steps = 1
        if self.current_epoch < getattr(self.cfg, "teacher_extra_steps_epochs", 0):
            extra_steps = max(1, getattr(self.cfg, "teacher_extra_steps", 1))
        for _ in range(extra_steps - 1):
            teacher_optimizer.step()
            self._update_teacher_ema()

    # ------------------------------------------------------------------
    # Logging / bookkeeping helpers
    # ------------------------------------------------------------------
    def _update_history(self, train_loss, train_sup, train_cons, train_teacher, avg_quality, avg_best_quality, val_losses):
        self.history["epochs"].append(self.current_epoch + 1)
        self.history["train_loss"].append(train_loss)
        self.history["train_sup_loss"].append(train_sup)
        self.history["train_cons_loss"].append(train_cons)
        self.history["train_teacher_loss"].append(train_teacher)
        self.history["val_loss"].append(val_losses["teacher"])
        for key in self.student_loss_keys.values():
            self.history[f"{key}_val_loss"].append(val_losses[key])
        self.history["teacher_val_loss"].append(val_losses["teacher"])
        self.history["teacher_live_val_loss"].append(val_losses.get("teacher_live"))
        self.history["teacher_ema_val_loss"].append(val_losses.get("teacher_ema_loss"))
        self.history["teacher_swa_val_loss"].append(val_losses.get("teacher_swa_loss"))
        self.history["avg_quality_score"].append(avg_quality)
        self.history["best_quality_score"].append(avg_best_quality)

    def _log_epoch(self, train_loss, train_sup, train_cons, train_teacher, avg_quality, avg_best_quality, val_losses):
        current_lr = self.optimizers["A"].param_groups[0]["lr"]
        teacher_lr = self.optimizers["teacher"].param_groups[0]["lr"]
        current_cons_weight = self._get_consistency_weight()
        unlabeled_grad_scale = self.last_unlabeled_grad_scale
        print(f"\nEpoch {self.current_epoch + 1}/{self.cfg.num_epochs}")
        if self.current_epoch < getattr(self.cfg, "warmup_epochs", 0):
            print(f"  [WARM-UP] Teacher learning from labeled data only (epochs {self.current_epoch + 1}/{self.cfg.warmup_epochs})")
        print(f"Train Loss: {train_loss:.4f} (Sup: {train_sup:.4f}, Cons: {train_cons:.4f}, Teacher: {train_teacher:.4f})")
        student_log = ", ".join(
            f"{name}: {val_losses[self.student_loss_keys[name]]:.4f}"
            for name in self.student_names
        )
        teacher_live = val_losses.get("teacher_live")
        teacher_ema = val_losses.get("teacher_ema_loss")
        if teacher_live is not None and teacher_ema is not None:
            print(f"Val Loss - Teacher: {val_losses['teacher']:.4f} (Live: {teacher_live:.4f}, EMA: {teacher_ema:.4f}), {student_log}")
        else:
            print(f"Val Loss - Teacher: {val_losses['teacher']:.4f}, {student_log}")
        print(f"Quality Scores - Avg: {avg_quality:.4f}, Best: {avg_best_quality:.4f}")
        print(f"LR: Student={current_lr:.6f}, Teacher={teacher_lr:.6f}, "
              f"Cons Weight: {current_cons_weight:.4f}, Unlabeled Grad Scale: {unlabeled_grad_scale:.2f}")
        self._log_teacher_diagnostics(val_losses)

        if self.writer:
            self.writer.add_scalar("Loss/Train", train_loss, self.current_epoch)
            self.writer.add_scalar("Loss/Train_Sup", train_sup, self.current_epoch)
            self.writer.add_scalar("Loss/Train_Cons", train_cons, self.current_epoch)
            self.writer.add_scalar("Loss/Train_Teacher", train_teacher, self.current_epoch)
            self.writer.add_scalar("Loss/Val", val_losses["teacher"], self.current_epoch)
            for name in self.student_names:
                key = self.student_loss_keys[name]
                self.writer.add_scalar(f"Loss/Val_Student_{name}", val_losses[key], self.current_epoch)
            self.writer.add_scalar("Loss/Val_Teacher", val_losses["teacher"], self.current_epoch)
            self.writer.add_scalar("Quality/Avg_Score", avg_quality, self.current_epoch)
            self.writer.add_scalar("Quality/Best_Score", avg_best_quality, self.current_epoch)

    def _step_schedulers(self, optimizer_step_flags):
        for name, scheduler in self.schedulers.items():
            if optimizer_step_flags.get(name, False):
                if name == "teacher" and self.swa_enabled and self.swa_scheduler is not None:
                    self.swa_scheduler.step()
                else:
                    scheduler.step() 

    def _maybe_save_checkpoint(self, epoch, val_loss):
        health_live = getattr(self, "_last_teacher_health", None)
        health_ema = getattr(self, "_last_teacher_ema_health", None)
        health_live_ok = bool(health_live.get("ok", False)) if health_live is not None else False
        health_ema_ok = bool(health_ema.get("ok", False)) if health_ema is not None else False
        health_ok_all = health_live_ok and health_ema_ok

        dice_floor = getattr(self.cfg, "checkpoint_dice_floor", 0.7)
        teacher_dice = getattr(self, "_last_teacher_dice", None)
        dice_ok = True if teacher_dice is None else (teacher_dice >= dice_floor)

        if not health_ok_all:
            print(f"[CHECKPOINT] Skipping save: health failed (live_ok={health_live_ok}, ema_ok={health_ema_ok}, "
                  f"live_var={health_live.get('var') if health_live else 'n/a'}, "
                  f"live_pos={health_live.get('pos_frac') if health_live else 'n/a'}, "
                  f"ema_var={health_ema.get('var') if health_ema else 'n/a'}, "
                  f"ema_pos={health_ema.get('pos_frac') if health_ema else 'n/a'})")
            return
        if not dice_ok:
            print(f"[CHECKPOINT] Skipping save: teacher Dice {teacher_dice:.4f} < floor {dice_floor:.2f}")
            return

        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss

        teacher_state_to_save = getattr(self, "_teacher_state_for_checkpoint", None)
        teacher_state_source = getattr(self, "_teacher_state_source", None)
        teacher_state_preval = getattr(self, "_teacher_state_preval", None)
        teacher_ema_state_to_save = getattr(self, "_teacher_ema_state_for_checkpoint", None)

        # Fallbacks if cache is missing
        if teacher_state_to_save is None:
            import copy
            def safe_state_for_save(model):
                sd = model.state_dict()
                safe = copy.deepcopy(sd)
                for k, v in safe.items():
                    if isinstance(v, torch.Tensor):
                        safe[k] = v.detach().cpu().clone()
                return safe
            teacher_state_to_save = safe_state_for_save(self.teacher)
            teacher_state_source = "live"
        if teacher_ema_state_to_save is None:
            import copy
            def safe_state_for_save(model):
                sd = model.state_dict()
                safe = copy.deepcopy(sd)
                for k, v in safe.items():
                    if isinstance(v, torch.Tensor):
                        safe[k] = v.detach().cpu().clone()
                return safe
            teacher_ema_state_to_save = safe_state_for_save(self.teacher_ema)

        should_save = ((epoch + 1) % getattr(self.cfg, "save_freq", 10) == 0) or is_best
        if not should_save:
            return  # Exit early if we shouldn't save
        
        # Safe save for EMA and students
        # CRITICAL FIX: Use deepcopy to handle non-tensor buffers (lists, floats, etc.)
        # This prevents shallow copy issues where buffers get mutated after save
        import copy
        def safe_state_for_save(model):
            sd = model.state_dict()
            # Deep copy the entire state dict to handle non-tensor buffers
            safe = copy.deepcopy(sd)
            # Then ensure all tensors are detached and on CPU
            for k, v in safe.items():
                if isinstance(v, torch.Tensor):
                    safe[k] = v.detach().cpu().clone()
            return safe
        
        # DIAGNOSTIC: ALWAYS save both pre- and post-validation states for diagnosis
        teacher_dice = getattr(self, "_last_teacher_dice", None)
        teacher_ema_dice = getattr(self, "_last_teacher_ema_dice", None)
        best_teacher_dice = getattr(self, "_teacher_best_dice", None)

        checkpoint = {
            "epoch": epoch,
            "students": {name: safe_state_for_save(student) for name, student in self.students.items()},
            "teacher": teacher_state_to_save,  # Best state (live or EMA) chosen by Dice
            "teacher_preval": teacher_state_preval,  # Pre-validation state (for diagnosis if live was chosen)
            "teacher_postval": teacher_state_to_save,  # Same as teacher (for backward compatibility)
            "teacher_source": teacher_state_source,
            "teacher_dice": teacher_dice,
            "teacher_ema_dice": teacher_ema_dice,
            "best_teacher_dice": best_teacher_dice,
            "teacher_ema": teacher_ema_state_to_save,
            "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items()},
            "best_val_loss": self.best_val_loss,
            "best_val_losses": self.best_val_losses,
            "early_stopping_counter": self.early_stopping_counter,
            "history": self.history,
            "best_threshold": getattr(self, '_last_best_threshold', 0.5),  # Store best threshold
            "best_threshold_dice": getattr(self, '_last_best_threshold_dice', 0.0),
            "best_temperature": getattr(self, '_last_best_temperature', 1.0),  # Store best temperature
            "best_temperature_dice": getattr(self, '_last_best_temperature_dice', 0.0),
            "calibration": getattr(self, '_last_calibration', None),  # Store calibration (T, b, thr)
            "teacher_health": health_live,
            "teacher_ema_health": health_ema,
            "teacher_clamp_occupancy": self.last_teacher_clamp_occupancy
        }
        
        # Log diagnostic info
        if hasattr(self, '_teacher_state_preval') and self._teacher_state_preval is not None:
            self.safe_debug_print(f"  [DIAG] Saved both pre- and post-validation states for diagnosis")
        else:
            self.safe_debug_print(f"  [DIAG] Warning: Pre-validation state not available (teacher may have collapsed before validation)")
        
        # ATOMIC SAVE: Write to temp file first, then rename (prevents corruption)
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        import shutil
        latest_path = os.path.join(self.cfg.checkpoint_dir, "checkpoint_latest.pth")
        tmp_path = latest_path + ".tmp"
        torch.save(checkpoint, tmp_path)
        shutil.move(tmp_path, latest_path)  # Atomic on most filesystems
        
        if is_best:
            best_path = os.path.join(self.cfg.checkpoint_dir, "checkpoint_best.pth")
            tmp_best_path = best_path + ".tmp"
            torch.save(checkpoint, tmp_best_path)
            shutil.move(tmp_best_path, best_path)  # Atomic save
            print(f"Saved best checkpoint at epoch {epoch}")
        plot_learning_curves(self.history, save_path=os.path.join(self.cfg.checkpoint_dir, "learning_curves.png"))
        save_history(self.history, os.path.join(self.cfg.checkpoint_dir, "training_history.json"))

    def _find_best_threshold(self):
        """
        Find best threshold on validation set that maximizes Dice.
        Returns: (best_threshold, best_dice)
        """
        if not hasattr(self, '_val_logits_for_calibration') or len(self._val_logits_for_calibration) == 0:
            return 0.5, 0.0
        
        # Concatenate all validation logits and masks
        all_logits = torch.cat(self._val_logits_for_calibration, dim=0)
        all_masks = torch.cat(self._val_masks_for_calibration, dim=0)
        
        # Convert to probabilities
        probs = torch.sigmoid(all_logits)
        
        # Test thresholds from 0.1 to 0.9
        thresholds = np.linspace(0.1, 0.9, 17)
        best_threshold = 0.5
        best_dice = -1.0
        
        for t in thresholds:
            pred_binary = (probs > t).float()
            # Compute Dice
            intersection = (pred_binary * all_masks).sum(dim=(1, 2, 3))
            union = pred_binary.sum(dim=(1, 2, 3)) + all_masks.sum(dim=(1, 2, 3))
            dice = (2.0 * intersection / (union + 1e-6)).mean().item()
            
            if dice > best_dice:
                best_dice = dice
                best_threshold = float(t)
        
        return best_threshold, best_dice
    
    def _calibrate_logits_on_val(self, logits, masks):
        """
        Calibrate logits using temperature + bias search on validation set.
        Returns best (T, b, thr, dice) tuple.
        """
        if logits is None or masks is None or len(logits) == 0:
            return {'T': 1.0, 'b': 0.0, 'thr': 0.5, 'dice': 0.0}
        
        # Flatten logits and masks for batch processing
        logits_flat = logits.view(-1).cpu()
        masks_flat = masks.view(-1).cpu()
        
        best = None
        best_dice = -1.0
        
        # Search grid for temperature and bias
        temperatures = [0.5, 0.7, 1.0, 1.5, 2.0]
        biases = [-1.0, -0.5, 0.0, 0.5, 1.0]
        # CRITICAL FIX: Include lower thresholds for bimodal logit distributions
        # With p50=-4.4, we need thresholds as low as 0.1-0.15 to properly segment
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        
        for T in temperatures:
            for b in biases:
                # Apply calibration: (logits - b) / T
                calibrated_logits = (logits_flat - b) / T
                probs = torch.sigmoid(calibrated_logits)
                
                # Search threshold
                for thr in thresholds:
                    pred_binary = (probs > thr).float()
                    intersection = (pred_binary * masks_flat).sum()
                    union = pred_binary.sum() + masks_flat.sum()
                    dice = (2.0 * intersection / (union + 1e-6)).item()
                    
                    if dice > best_dice:
                        best_dice = dice
                        best = {'T': T, 'b': b, 'thr': thr, 'dice': dice}
        
        return best if best is not None else {'T': 1.0, 'b': 0.0, 'thr': 0.5, 'dice': 0.0}
    
    def _find_best_temperature(self):
        """
        Find best temperature for logit calibration that maximizes Dice.
        Temperature scaling: probs = sigmoid(logits / T)
        Returns: (best_temperature, best_dice)
        """
        if not hasattr(self, '_val_logits_for_calibration') or len(self._val_logits_for_calibration) == 0:
            return 1.0, 0.0
        
        # Concatenate all validation logits and masks
        all_logits = torch.cat(self._val_logits_for_calibration, dim=0)
        all_masks = torch.cat(self._val_masks_for_calibration, dim=0)
        
        # Test temperatures from 0.1 to 10.0 (log space)
        temperatures = np.logspace(-1, 1, 20)  # 0.1 to 10.0
        best_temp = 1.0
        best_dice = -1.0
        
        for T in temperatures:
            # Apply temperature scaling
            scaled_logits = all_logits / T
            probs = torch.sigmoid(scaled_logits)
            
            # Compute Dice at threshold 0.5
            pred_binary = (probs > 0.5).float()
            intersection = (pred_binary * all_masks).sum(dim=(1, 2, 3))
            union = pred_binary.sum(dim=(1, 2, 3)) + all_masks.sum(dim=(1, 2, 3))
            dice = (2.0 * intersection / (union + 1e-6)).mean().item()
            
            if dice > best_dice:
                best_dice = dice
                best_temp = float(T)
        
        return best_temp, best_dice
    
    def _check_early_stopping(self):
        patience = getattr(self.cfg, "early_stopping_patience", 20)
        min_delta = getattr(self.cfg, "early_stopping_min_delta", 1e-4)
        plateaued_models = []
        for model_name in self.best_val_losses:
            current_loss = self.last_val_losses.get(model_name, float("inf"))
            if current_loss < (self.best_val_losses[model_name] - min_delta):
                self.best_val_losses[model_name] = current_loss
                self.early_stopping_counter[model_name] = 0
            else:
                self.early_stopping_counter[model_name] += 1
            if self.early_stopping_counter[model_name] >= patience // 2:
                plateaued_models.append(model_name)
        if plateaued_models:
            print(f"  ⚠ Models plateauing: {', '.join(plateaued_models)} ({max(self.early_stopping_counter[m] for m in plateaued_models)}/{patience} epochs)")
        all_plateaued = all(counter >= patience for counter in self.early_stopping_counter.values())
        if all_plateaued:
            print("=" * 60)
            print("Early Stopping Triggered!")
            print("Best validation losses:")
            for model_name, best_loss in self.best_val_losses.items():
                print(f"  {model_name}: {best_loss:.6f}")
            print("=" * 60)
        return all_plateaued

    def _finalize_training(self):
        if self.use_swa and self.swa_model is not None:
            print("[SWA] Updating BatchNorm statistics for SWA snapshot (final evaluation only)...")
            self.teacher_swa = copy.deepcopy(self.swa_model)
            update_bn(self.train_loader, self.teacher_swa, device=self.device)
            self.swa_eval_ready = True
        if self.writer:
            self.writer.close()
        print("=" * 60)
        print(f"Training completed after {self.current_epoch + 1} epochs")
        print("Final best validation losses:")
        for model_name, best_loss in self.best_val_losses.items():
            print(f"  {model_name}: {best_loss:.6f}")
        print("=" * 60)
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        plot_learning_curves(self.history, save_path=os.path.join(self.cfg.checkpoint_dir, "learning_curves_final.png"))
        save_history(self.history, os.path.join(self.cfg.checkpoint_dir, "training_history_final.json"))

    def _next_unlabeled_batch(self, unlabeled_iter):
        if unlabeled_iter is None:
            return None, None
        try:
            batch = next(unlabeled_iter)
            return batch, unlabeled_iter
        except StopIteration:
            unlabeled_iter = iter(self.unlabeled_loader)
            try:
                batch = next(unlabeled_iter)
                return batch, unlabeled_iter
            except StopIteration:
                return None, None

    # ------------------------------------------------------------------
    # Augmentation helpers
    # ------------------------------------------------------------------
    def _apply_view_transform(self, images, cfg):
        if not cfg:
            return images
        out = images
        b = out.shape[0]
        device = out.device
        if cfg.get("brightness", 0) > 0:
            factors = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * cfg["brightness"]
            out = out * factors
        if cfg.get("contrast", 0) > 0:
            means = out.mean(dim=[2, 3], keepdim=True)
            factors = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * cfg["contrast"]
            out = (out - means) * factors + means
        if cfg.get("color_shift", 0) > 0:
            shifts = (torch.rand(b, out.shape[1], 1, 1, device=device) * 2 - 1) * cfg["color_shift"]
            out = out + shifts
        if cfg.get("noise", 0) > 0:
            out = out + torch.randn_like(out) * cfg["noise"]
        if cfg.get("dropout", 0) > 0:
            mask = (torch.rand_like(out) > cfg["dropout"]).float()
            out = out * mask
        blur_prob = cfg.get("blur_prob", 0)
        if blur_prob > 0 and torch.rand(1).item() < blur_prob:
            out = F.avg_pool2d(out, kernel_size=3, stride=1, padding=1)
        if cfg.get("gaussian_blur_prob", 0) > 0 and torch.rand(1).item() < cfg["gaussian_blur_prob"]:
            kernel = int(cfg.get("gaussian_blur_kernel", 5))
            kernel = kernel if kernel % 2 == 1 else kernel + 1
            out = F.avg_pool2d(out, kernel_size=kernel, stride=1, padding=kernel // 2)
        if cfg.get("rand_gamma"):
            gamma = float(torch.empty(1, device=device).uniform_(cfg["rand_gamma"][0], cfg["rand_gamma"][1]))
            out = torch.clamp(out, 1e-6, 1.0) ** gamma
        cutout_prob = cfg.get("cutout_prob", 0)
        if cutout_prob > 0 and torch.rand(1).item() < cutout_prob:
            h, w = out.shape[2:]
            max_frac = cfg.get("cutout_max_fraction", 0.25)
            cut_h = max(1, int(h * torch.rand(1).item() * max_frac))
            cut_w = max(1, int(w * torch.rand(1).item() * max_frac))
            y0 = torch.randint(0, max(1, h - cut_h + 1), (1,)).item()
            x0 = torch.randint(0, max(1, w - cut_w + 1), (1,)).item()
            out[:, :, y0:y0 + cut_h, x0:x0 + cut_w] = 0.0
        return torch.clamp(out, 0.0, 1.0)

    def _extract_student_feature(self, student):
        feat = getattr(student, "last_decoder_features", None)
        if feat is None:
            return None
        return feat.detach()

    def _apply_student_view(self, images, student_name):
        cfg = self.student_view_configs.get(student_name, {})
        return self._apply_view_transform(images, cfg)

    def _apply_teacher_view(self, images, strength="strong"):
        if self.current_epoch < getattr(self.cfg, "warmup_epochs", 0):
            cfg = self.teacher_view_configs.get("weak", {})
        elif strength == "weak":
            cfg = self.teacher_view_configs.get("weak", {})
        elif self.current_epoch < getattr(self.cfg, "teacher_aug_ramp_epochs", 20):
            cfg = self.teacher_view_configs.get("weak", {})
        else:
            cfg = self.teacher_view_configs.get("strong", self.teacher_view_configs.get("weak", {}))
        return self._apply_view_transform(images, cfg)

    def _build_feature_list(self, feature_dict, mask=None):
        feature_list = []
        self.teacher.feature_name_order = self.student_names
        for name in self.student_names:
            feat = feature_dict.get(name)
            if feat is None:
                feature_list.append(None)
            else:
                feature_list.append(feat[mask] if mask is not None else feat)
        return feature_list

    def _normalize_quality_tensor(self, quality_tensor):
        if quality_tensor.numel() == 0:
            return quality_tensor
        q_min = quality_tensor.min()
        q_max = quality_tensor.max()
        denom = (q_max - q_min).clamp(min=1e-6)
        normalized = (quality_tensor - q_min) / denom
        return normalized.clamp(min=self.cfg.consistency_quality_min, max=1.0)

    def _compute_feature_distillation_loss(self, teacher_fused, student_concat):
        weight = self._get_feature_distil_weight()
        if weight <= 0 or teacher_fused is None or student_concat is None:
            return torch.tensor(0.0, device=self.device)
        aligned = self.teacher.align_student_features(student_concat)
        teacher_norm = F.normalize(teacher_fused, dim=1)
        student_norm = F.normalize(aligned, dim=1)
        return F.mse_loss(teacher_norm, student_norm) * weight

    def _compute_teacher_kd_gate(self):
        if self.current_epoch < getattr(self.cfg, "teacher_kd_force_epochs", 0):
            return 1.0

        teacher_val = self.last_val_losses.get('teacher', float('inf'))
        student_vals = [
            self.last_val_losses.get(self.student_loss_keys[name], float('inf'))
            for name in self.student_names
        ]
        best_student = min(student_vals)
        advantage_gate = 1.0
        if not (math.isinf(teacher_val) or math.isinf(best_student)):
            advantage = best_student - teacher_val
            sharpness = getattr(self.cfg, "teacher_kd_gate_sharpness", 8.0)
            bias = getattr(self.cfg, "teacher_kd_gate_bias", 0.0)
            logits = sharpness * advantage + bias
            advantage_gate = 1.0 / (1.0 + math.exp(-logits))

        quality = self._get_quality_signal()
        q_low = self._get_epoch_quality_floor(
            prefix="kd_quality_low",
            start=getattr(self.cfg, "kd_quality_low_start", 0.5),
            end=getattr(self.cfg, "kd_quality_low_end", 0.62),
            ramp_epochs=getattr(self.cfg, "kd_quality_low_ramp_epochs", 40),
            margin=getattr(self.cfg, "kd_quality_margin", 0.05)
        )
        margin = getattr(self.cfg, "kd_quality_margin", 0.05)
        q_high = getattr(self.cfg, "kd_quality_high", q_low + 0.15)

        judge_confidence = self._soft_confidence(
            quality,
            max(0.0, q_low - margin),
            q_high,
            getattr(self.cfg, "kd_confidence_min", 0.2),
            getattr(self.cfg, "kd_confidence_max", 1.0)
        )

        adaptive_min = getattr(self.cfg, "teacher_kd_gate_min", 0.2)
        adaptive_max = getattr(self.cfg, "teacher_kd_gate_max", 0.95)
        loss_conf = self._get_overall_student_confidence()
        combined_conf = judge_confidence * loss_conf
        gate = (combined_conf + advantage_gate) * 0.5
        gate = max(combined_conf, gate)

        gate = float(np.clip(gate, adaptive_min, adaptive_max))
        return gate

    def _get_teacher_pl_weight(self):
        # CRITICAL FIX: Gradual KD ramp-up instead of instant jump
        # Use linear ramp: min(teacher_pl_weight_max, epoch * 0.05) to prevent logit explosion
        ramp_epochs = max(1, getattr(self.cfg, "teacher_pl_ramp_epochs", 20))
        progress = min(1.0, self.current_epoch / ramp_epochs)
        cosine = 0.5 * (1 - math.cos(math.pi * progress))
        weight = self.cfg.teacher_pl_weight + (self.cfg.teacher_pl_weight_max - self.cfg.teacher_pl_weight) * cosine
        # Additional gradual ramp: cap at epoch * 0.05 to prevent instant jump
        gradual_cap = min(self.cfg.teacher_pl_weight_max, self.current_epoch * 0.05)
        weight = min(weight, gradual_cap)
        # Early safety cap to avoid KD dominating before teacher stabilizes
        if self.current_epoch < 15:
            weight = min(weight, 0.05)
        # Global cap to prevent KD/cons from overpowering supervision
        kd_cap = getattr(self.cfg, "kd_weight_cap", 0.1)
        weight = min(weight, kd_cap)
        # Clamp-aware gate: if logits are near clamp, disable KD to let teacher recover
        clamp_val = getattr(self, "clamp_val", getattr(self.cfg, "clamp_logits", 4.0))
        pcts = getattr(self, "last_teacher_logit_percentiles", None)
        if pcts and len(pcts) >= 2:
            p25 = pcts[1] if len(pcts) == 6 else pcts[2] if len(pcts) >= 3 else None
            p75 = pcts[3] if len(pcts) == 6 else pcts[4] if len(pcts) >= 5 else None
            if p25 is not None and p75 is not None:
                if p25 <= -clamp_val + 0.01 or p75 >= clamp_val - 0.01:
                    weight = 0.0
        clamp_frac = getattr(self, "last_teacher_clamp_occupancy", None)
        if clamp_frac is not None and clamp_frac >= 0.2:
            weight = 0.0
        health = getattr(self, "_last_teacher_health", None)
        if health and not health.get("ok", True):
            weight = 0.0

        quality = self._get_quality_signal()
        quality_floor = self._get_epoch_quality_floor(
            prefix="pl_quality_floor",
            start=getattr(self.cfg, "pl_quality_floor_start", 0.45),
            end=getattr(self.cfg, "pl_quality_floor_end", 0.6),
            ramp_epochs=getattr(self.cfg, "pl_quality_floor_ramp_epochs", 40),
            margin=getattr(self.cfg, "pl_quality_margin", 0.03)
        )
        margin = getattr(self.cfg, "pl_quality_margin", 0.03)
        confidence = self._soft_confidence(
            quality,
            max(0.0, quality_floor - margin),
            quality_floor + margin,
            getattr(self.cfg, "pl_confidence_min", 0.2),
            getattr(self.cfg, "pl_confidence_max", 1.0)
        )
        loss_conf = self._get_overall_student_confidence()
        weight *= confidence * loss_conf

        kd_floor = min(self._get_kd_weight_floor(), kd_cap)
        if weight < kd_floor:
            weight = kd_floor

        return float(max(0.0, weight))

    def _compute_teacher_consistency_factors(self):
        student_losses = {
            name: self.last_val_losses.get(self.student_loss_keys[name], float('inf'))
            for name in self.student_names
        }
        if any(loss == float('inf') for loss in student_losses.values()):
            return {name: 1.0 for name in student_losses}
        best_loss = min(student_losses.values())
        factors = {}
        for name, loss in student_losses.items():
            if loss <= best_loss + 1e-8:
                factors[name] = max(self.cfg.consistency_min_factor, self.cfg.consistency_winner_factor)
            else:
                gap = loss - best_loss
                if self.cfg.consistency_gap_margin > 0:
                    norm_gap = min(1.0, gap / (self.cfg.consistency_gap_margin + 1e-8))
                else:
                    norm_gap = 1.0
                factor = 1.0 - 0.5 * norm_gap
                factors[name] = max(self.cfg.consistency_min_factor, factor)
        return factors

    def _sync_student_projectors_to_clones(self):
        if not hasattr(self.teacher, "student_projectors"):
            return
        clones = [self.teacher_ema, getattr(self, "teacher_swa", None)]
        for clone in clones:
            if clone is None:
                continue
            if not hasattr(clone, "student_projectors"):
                continue
            for idx, projector in enumerate(self.teacher.student_projectors):
                clone.student_projectors[idx] = copy.deepcopy(projector).to(self.device)

    def _log_teacher_diagnostics(self, val_losses):
        epoch_idx = self.current_epoch + 1
        
        # Teacher diagnostics
        teacher_lr = self.optimizers["teacher"].param_groups[0]["lr"]
        unlabeled_grad_scale = self.last_unlabeled_grad_scale
        ema_decay = self._get_current_teacher_ema_decay()
        
        # Show EMA tracking status
        teacher_live = val_losses.get("teacher_live")
        teacher_ema = val_losses.get("teacher_ema_loss")
        ema_gap = (teacher_ema - teacher_live) if (teacher_live is not None and teacher_ema is not None) else None
        
        gap_str = f", EMA Gap: {ema_gap:.4f}" if ema_gap is not None else ""
        self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Teacher LR: {teacher_lr:.6f}, "
                             f"Unlabeled Grad Scale: {unlabeled_grad_scale:.2f}, EMA Decay: {ema_decay:.4f}{gap_str}")
        
        feature_stats = getattr(self.teacher, 'last_feature_stats', {})
        if feature_stats:
            self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Teacher fusion input stats:")
            for label, stats in feature_stats.items():
                mean, std, max_abs = stats
                self.safe_debug_print(f"  {label}: mean={mean:.4f}, std={std:.4f}, max_abs={max_abs:.4f}")
        attn_stats = getattr(self.teacher, 'last_attention_stats', [])
        if attn_stats:
            self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Cross-attention score ranges per fusion block:")
            for idx, (smin, smax) in enumerate(attn_stats):
                self.safe_debug_print(f"  Block {idx+1}: min={smin:.3f}, max={smax:.3f}")
        # Diagnostic: Check attention logits to detect collapse
        if hasattr(self.teacher, 'fusion_blocks') and len(self.teacher.fusion_blocks) > 0:
            for idx, block in enumerate(self.teacher.fusion_blocks):
                if hasattr(block.cross_attn, 'last_logit_mean'):
                    logit_mean = block.cross_attn.last_logit_mean
                    logit_std = block.cross_attn.last_logit_std
                    if abs(logit_mean) > 0.001 or abs(logit_std) > 0.001:  # Only print if non-zero
                        self.safe_debug_print(f"  Block {idx+1} logits: mean={logit_mean:.3f}, std={logit_std:.3f}")
                        if logit_mean < -10.0 or logit_std > 20.0:
                            self.safe_debug_print(f"  ⚠️  Block {idx+1} attention may be collapsing (mean={logit_mean:.1f}, std={logit_std:.1f})")
        if self.last_fusion_scale is not None:
            self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Fusion residual scale: {self.last_fusion_scale:.3f}")
        if hasattr(self.teacher, "last_student_skip_stats"):
            self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Student skip activation mean: {self.teacher.last_student_skip_stats:.4f}")
        grad_pre, grad_post = self.last_teacher_grad_norm
        if grad_pre is not None:
            self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Teacher grad norm pre-clip={grad_pre:.4f}, post-clip={grad_post:.4f}")
        if self.last_teacher_logit_percentiles:
            # Handle both old format (3 values) and new format (7 values)
            if len(self.last_teacher_logit_percentiles) == 7:
                p1, p5, p25, p50, p75, p95, p99 = self.last_teacher_logit_percentiles
                self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Teacher logit percentiles: p1={p1:.3f}, p5={p5:.3f}, p25={p25:.3f}, p50={p50:.3f}, p75={p75:.3f}, p95={p95:.3f}, p99={p99:.3f}")
            elif len(self.last_teacher_logit_percentiles) == 6:
                p1, p25, p50, p75, p95, p99 = self.last_teacher_logit_percentiles
                self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Teacher logit percentiles: p1={p1:.3f}, p25={p25:.3f}, p50={p50:.3f}, p75={p75:.3f}, p95={p95:.3f}, p99={p99:.3f}")
            else:
                # Fallback for old format
                p1, p50, p99 = self.last_teacher_logit_percentiles
                self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Teacher logit percentiles: p1={p1:.3f}, p50={p50:.3f}, p99={p99:.3f}")
            # CRITICAL: Warn if logits are all negative (collapse indicator)
            if p99 < -4.0:
                self.safe_debug_print(f"  ⚠️  CRITICAL: Teacher logits all negative! p99={p99:.3f} < -4.0. Teacher may have collapsed.")
            if p50 < -5.0:
                self.safe_debug_print(f"  ⚠️  CRITICAL: Teacher median logit={p50:.3f} < -5.0. Teacher is predicting all background!")
        if self.last_teacher_aux_losses:
            aux = self.last_teacher_aux_losses
            self.safe_debug_print(
                f"[DIAG][Epoch {epoch_idx}] Aux losses - KD Gate: {aux.get('kd_gate', 1.0):.2f}, "
                f"KD Weight: {aux.get('kd_weight', 0.0):.4f}, "
                f"KD Loss: {aux.get('kd_loss', 0.0):.4f}, "
                f"Feat: {aux.get('feat', 0.0):.4f}"
            )
        
        # Log unlabeled diagnostics
        self._log_unlabeled_diagnostics(epoch_idx)
        
        # Ensure block2 attention is inspected
        if hasattr(self.teacher, 'fusion_blocks') and len(self.teacher.fusion_blocks) > 1:
            block2 = self.teacher.fusion_blocks[1]
            if hasattr(block2, 'cross_attn'):
                self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Block 2 attention: min={block2.cross_attn.last_score_min:.3f}, max={block2.cross_attn.last_score_max:.3f}")
                if hasattr(block2.cross_attn, 'last_logit_mean'):
                    self.safe_debug_print(f"  Block 2 logits: mean={block2.cross_attn.last_logit_mean:.3f}, std={block2.cross_attn.last_logit_std:.3f}")
        
        # CRITICAL DIAGNOSTIC: Deep analysis of teacher collapse
        self._deep_teacher_diagnosis()

    def _compute_teacher_health(self, logits, clamp_val):
        """
        Health check for teacher logits.
        Criteria:
          - variance above epsilon
          - p10 < p50 < p90 (non-degenerate)
          - clamp occupancy below 0.3
          - polarity mix: some positives and some negatives (pos_frac in [0.05, 0.95])
          - not all-negative: p99 > -0.5
          - not all-positive: p01 < 0.5
        """
        info = {"ok": False, "var": None, "p10": None, "p50": None, "p90": None, "p99": None, "p01": None, "clamp_frac": None, "pos_frac": None}
        if logits is None:
            return info
        if not isinstance(logits, torch.Tensor):
            logits = torch.as_tensor(logits)
        flat = logits.detach().float().view(-1)
        if flat.numel() == 0 or torch.isnan(flat).any():
            return info
        var = float(flat.var(unbiased=False).item())
        q = torch.quantile(flat, torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], device=flat.device))
        p01, p10, p50, p90, p99 = [float(x.item()) for x in q]
        clamp_v = clamp_val if isinstance(clamp_val, (int, float)) else 4.0
        clamp_frac = float((flat.abs() >= (clamp_v - 1e-4)).float().mean().item())
        pos_frac = float((flat > 0).float().mean().item())
        ok = (
            (var > 1e-4)
            and (p10 < p50 < p90)
            and (clamp_frac < 0.3)
            and (0.01 < pos_frac < 0.95)  # allow small early positives, still reject all-negative/all-positive
            and (p99 > -0.5)   # avoid all-negative
            and (p01 < 0.5)    # avoid all-positive
        )
        info.update({"ok": bool(ok), "var": var, "p10": p10, "p50": p50, "p90": p90, "p99": p99, "p01": p01, "clamp_frac": clamp_frac, "pos_frac": pos_frac})
        return info

    def _enforce_bce_stabilizer(self, health_info):
        if health_info is None:
            return
        clamp_frac = health_info.get("clamp_frac") or 0.0
        p50 = health_info.get("p50", None)
        unhealthy = (clamp_frac >= 0.2) or (p50 is not None and p50 <= -1.0) or (not health_info.get("ok", True))
        # DWFP stabilizer path
        if getattr(self.supervised_loss, "use_dwfp", False):
            if unhealthy:
                self.supervised_loss.dwfp_bce_weight = max(
                    self.supervised_loss.dwfp_bce_weight,
                    max(self.base_dwfp_bce_weight, 0.02)
                )
            else:
                self.supervised_loss.dwfp_bce_weight = self.base_dwfp_bce_weight
        else:
            if unhealthy:
                self.supervised_loss.bce_stabilization_weight = max(
                    self.supervised_loss.bce_stabilization_weight,
                    max(self.base_bce_stabilization_weight, 0.05)
                )
            else:
                self.supervised_loss.bce_stabilization_weight = self.base_bce_stabilization_weight
    
    def _deep_teacher_diagnosis(self):
        """
        DEEP DIAGNOSTIC: Analyze exactly why teacher predicts all background.
        This function examines all loss components, gradients, and training dynamics.
        """
        epoch_idx = self.current_epoch + 1
        
        # 1. Check teacher logit statistics (CRITICAL INDICATOR)
        if self.last_teacher_logit_percentiles:
            if len(self.last_teacher_logit_percentiles) >= 7:
                p1, p5, p25, p50, p75, p95, p99 = self.last_teacher_logit_percentiles[:7]
            elif len(self.last_teacher_logit_percentiles) == 6:
                p1, p25, p50, p75, p95, p99 = self.last_teacher_logit_percentiles
                p5 = p25
            else:
                # Fallback for old format
                p1, p50, p99 = self.last_teacher_logit_percentiles
                p5, p25, p75, p95 = p1, p1, p50, p99
            
            self.safe_debug_print(f"\n{'='*80}")
            self.safe_debug_print(f"[DEEP DIAG][Epoch {epoch_idx}] TEACHER LOGIT ANALYSIS")
            self.safe_debug_print(f"{'='*80}")
            self.safe_debug_print(f"  Logit percentiles: p1={p1:.3f}, p5={p5:.3f}, p25={p25:.3f}, p50={p50:.3f}, p75={p75:.3f}, p95={p95:.3f}, p99={p99:.3f}")
            if hasattr(self, 'last_teacher_logit_mean') and self.last_teacher_logit_mean is not None:
                self.safe_debug_print(f"  Logit mean: {self.last_teacher_logit_mean:.3f}, std: {self.last_teacher_logit_std:.3f}")
            
            # Check for collapse
            if p99 < -4.0:
                self.safe_debug_print(f"  ⚠️  COLLAPSE DETECTED: p99={p99:.3f} < -4.0")
                self.safe_debug_print(f"     → All logits are negative → sigmoid → all zeros → all background")
            if p50 < -5.0:
                self.safe_debug_print(f"  ⚠️  SEVERE COLLAPSE: p50={p50:.3f} < -5.0")
                self.safe_debug_print(f"     → Median logit is very negative → teacher is confident about background")
            if p99 - p1 < 0.1:
                self.safe_debug_print(f"  ⚠️  Very low logit variance (range={p99-p1:.3f}) → teacher is highly certain about its (wrong) predictions")
            
            # Compute what sigmoid gives
            prob_p1 = torch.sigmoid(torch.tensor(p1)).item()
            prob_p50 = torch.sigmoid(torch.tensor(p50)).item()
            prob_p99 = torch.sigmoid(torch.tensor(p99)).item()
            self.safe_debug_print(f"  Sigmoid probabilities: p1→{prob_p1:.6f}, p50→{prob_p50:.6f}, p99→{prob_p99:.6f}")
            if prob_p99 < 0.01:
                self.safe_debug_print(f"  ⚠️  Even highest logit maps to <1% probability → all background prediction")
            
            # Check teacher confidence distribution
            if hasattr(self, 'last_teacher_conf_high') and self.last_teacher_conf_high is not None:
                self.safe_debug_print(f"  Teacher confidence > 0.9: {self.last_teacher_conf_high*100:.1f}% of pixels")
                self.safe_debug_print(f"  Teacher confidence > 0.7: {self.last_teacher_conf_medium*100:.1f}% of pixels")
                # Collapse condition: high confidence (>60%) but low Dice (<0.25)
                if self.last_teacher_conf_high > 0.6:
                    self.safe_debug_print(f"  ⚠️  COLLAPSE RISK: >60% pixels have confidence >0.9")
                    # Check if Dice is low (would need validation metrics, but log warning anyway)
        
        # 2. Analyze loss components (WHAT IS DRIVING THE TEACHER?)
        self.safe_debug_print(f"\n[DEEP DIAG][Epoch {epoch_idx}] TEACHER LOSS BREAKDOWN")
        self.safe_debug_print(f"{'='*80}")
        
        # Get last batch loss components (if available)
        if hasattr(self, 'last_teacher_sup_loss_raw'):
            if getattr(self.supervised_loss, "use_dwfp", False):
                self.safe_debug_print(f"  Supervised Loss (raw, DWFP): {self.last_teacher_sup_loss_raw:.6f}")
                self.safe_debug_print(f"    → Component: DWFP (distance-weighted BCE)")
            else:
                self.safe_debug_print(f"  Supervised Loss (raw): {self.last_teacher_sup_loss_raw:.6f}")
                if self.supervised_loss.dice_weight > 0 or self.supervised_loss.bce_weight > 0:
                    self.safe_debug_print(f"    → Component: BCE + Dice (dice_weight={self.supervised_loss.dice_weight:.2f}, bce_weight={self.supervised_loss.bce_weight:.2f})")
                else:
                    self.safe_debug_print(f"    → Component: Tversky Loss (legacy fallback)")
        if hasattr(self, 'last_teacher_sup_loss_clamped'):
            self.safe_debug_print(f"  Supervised Loss (clamped): {self.last_teacher_sup_loss_clamped:.6f}")
        if hasattr(self, 'last_teacher_logit_reg'):
            self.safe_debug_print(f"  Logit Regularization: {self.last_teacher_logit_reg:.6f}")
        if hasattr(self, 'last_teacher_confidence_penalty'):
            self.safe_debug_print(f"  Confidence Penalty: {self.last_teacher_confidence_penalty:.6f}")
        
        # Get weighted loss terms
        teacher_sup_weight = getattr(self.cfg, "teacher_sup_weight", 0.4)
        self.safe_debug_print(f"  Teacher Sup Weight: {teacher_sup_weight:.4f}")
        
        if self.last_teacher_aux_losses:
            aux = self.last_teacher_aux_losses
            kd_weight = aux.get("kd_weight", 0.0)
            kd_loss = aux.get("kd_loss", 0.0)
            feat_loss = aux.get("feat", 0.0)
            self.safe_debug_print(f"  KD Loss: {kd_loss:.6f} (weight: {kd_weight:.4f})")
            self.safe_debug_print(f"  Feature Distillation: {feat_loss:.6f}")
            
            # Compute total unlabeled term
            unlabeled_term_estimate = kd_weight * kd_loss + feat_loss
            self.safe_debug_print(f"  Estimated Unlabeled Term: {unlabeled_term_estimate:.6f}")
            
            # Check if unlabeled term dominates
            if hasattr(self, 'last_teacher_sup_loss_raw'):
                sup_term_estimate = teacher_sup_weight * self.last_teacher_sup_loss_raw
                self.safe_debug_print(f"  Estimated Supervised Term: {sup_term_estimate:.6f}")
                if unlabeled_term_estimate > sup_term_estimate * 2.0:
                    self.safe_debug_print(f"  ⚠️  UNLABELED TERM DOMINATES: {unlabeled_term_estimate:.6f} > {sup_term_estimate:.6f} * 2")
                    self.safe_debug_print(f"     → Teacher is driven by KD/consistency, not segmentation")
        
        # 3. Check gradient flow
        grad_pre, grad_post = self.last_teacher_grad_norm
        if grad_pre is not None:
            self.safe_debug_print(f"\n[DEEP DIAG][Epoch {epoch_idx}] GRADIENT ANALYSIS")
            self.safe_debug_print(f"{'='*80}")
            self.safe_debug_print(f"  Pre-clip grad norm: {grad_pre:.6f}")
            self.safe_debug_print(f"  Post-clip grad norm: {grad_post:.6f}")
            if grad_pre > 10.0:
                self.safe_debug_print(f"  ⚠️  Very large gradients → unstable training → possible collapse")
            if grad_pre < 0.001:
                self.safe_debug_print(f"  ⚠️  Very small gradients → teacher not learning → possible collapse")
        
        # 4. Loss configuration (DWFP-first)
        self.safe_debug_print(f"\n[DEEP DIAG][Epoch {epoch_idx}] LOSS CONFIGURATION & BREAKDOWN")
        self.safe_debug_print(f"{'='*80}")
        if getattr(self.supervised_loss, "use_dwfp", False):
            self.safe_debug_print(f"  Loss Components: DWFP (Distance-Weighted Pixel Loss)")
            self.safe_debug_print(f"    DWFP alpha: {getattr(self.supervised_loss.dwfp, 'alpha', 0.0):.2f}")
            if hasattr(self, 'last_teacher_sup_loss_raw'):
                self.safe_debug_print(f"  Teacher Supervised Loss (raw, DWFP): {self.last_teacher_sup_loss_raw:.6f}")
        else:
            self.safe_debug_print(f"  Loss Components (legacy path):")
            self.safe_debug_print(f"    Dice Weight: {self.supervised_loss.dice_weight:.2f}")
            self.safe_debug_print(f"    BCE Weight: {self.supervised_loss.bce_weight:.2f}")
            self.safe_debug_print(f"    BCE Pos Weight: {self.supervised_loss.pos_weight_value:.2f}")
            tversky_loss = getattr(self.supervised_loss, 'tversky_loss', None)
            if tversky_loss is not None and self.supervised_loss.dice_weight == 0 and self.supervised_loss.bce_weight == 0:
                self.safe_debug_print(f"    Tversky Alpha: {tversky_loss.alpha:.2f}")
                self.safe_debug_print(f"    Tversky Beta:  {tversky_loss.beta:.2f}")
                self.safe_debug_print(f"    Tversky Gamma: {tversky_loss.gamma:.2f}")
            if hasattr(self, 'last_teacher_sup_loss_raw'):
                self.safe_debug_print(f"  Teacher Supervised Loss (raw): {self.last_teacher_sup_loss_raw:.6f}")
        
        # 5. Check if teacher is actually being updated
        teacher_lr = self.optimizers["teacher"].param_groups[0]["lr"]
        self.safe_debug_print(f"  Teacher LR: {teacher_lr:.8f}")
        if teacher_lr < 1e-6:
            self.safe_debug_print(f"  ⚠️  Teacher LR too low → teacher barely learning")
        
        # 6. Check validation metrics
        if hasattr(self, 'last_val_losses') and 'teacher' in self.last_val_losses:
            val_loss = self.last_val_losses['teacher']
            self.safe_debug_print(f"  Validation Loss: {val_loss:.6f}")
            if val_loss < 0.1:
                self.safe_debug_print(f"  ⚠️  Very low validation loss → possible collapse (predicting all background = low loss)")
        
        self.safe_debug_print(f"{'='*80}\n")

    def _validate_student_features(self, feature_dict, tag=""):
        if self.feature_stream_validated:
            return
        for name in self.student_names:
            feat = feature_dict.get(name)
            if feat is None:
                raise RuntimeError(f"[CATN] Missing decoder features for student {name} during {tag} pass.")
            if torch.isnan(feat).any():
                raise RuntimeError(f"[CATN] NaNs detected in {name} features during {tag} pass.")
            max_abs = float(feat.abs().max().item())
            if max_abs < 1e-5:
                raise RuntimeError(f"[CATN] Student {name} features collapsed to ~0 during {tag} pass.")
        self.safe_debug_print(f"[CATN] Student feature stream validated ({tag}).")
        self.feature_stream_validated = True

    def _get_consistency_weight(self, student_name=None):
        """
        Consistency weight with no gating/thresholds/suppression.
        Always apply on unlabeled data, but ramp smoothly to avoid early domination.
        """
        start = float(getattr(self.cfg, "cons_weight_start", getattr(self.cfg, "cons_weight", 0.05)))
        end = float(getattr(self.cfg, "cons_weight_end", max(start, 0.15)))
        ramp_start = int(getattr(self.cfg, "cons_weight_ramp_start_epoch", 1))
        ramp_epochs = max(1, int(getattr(self.cfg, "cons_weight_ramp_epochs", 30)))
        early_cap = getattr(self.cfg, "cons_early_cap", None)
        cap_epochs = int(getattr(self.cfg, "cons_cap_epochs", 0))
        epoch = self.current_epoch + 1  # 1-based
        if epoch <= ramp_start:
            weight = start
        else:
            progress = min(1.0, (epoch - ramp_start) / ramp_epochs)
            weight = start + (end - start) * progress
        if early_cap is not None and epoch <= cap_epochs:
            weight = min(weight, float(early_cap))
        # Clamp-aware gate: if logits are near clamp, turn off consistency to let teacher recover
        clamp_val = getattr(self, "clamp_val", getattr(self.cfg, "clamp_logits", 4.0))
        pcts = getattr(self, "last_teacher_logit_percentiles", None)
        if pcts and len(pcts) >= 2:
            p25 = pcts[1] if len(pcts) == 6 else pcts[2] if len(pcts) >= 3 else None
            p75 = pcts[3] if len(pcts) == 6 else pcts[4] if len(pcts) >= 5 else None
            if p25 is not None and p75 is not None:
                if p25 <= -clamp_val + 0.01 or p75 >= clamp_val - 0.01:
                    weight = 0.0
        clamp_frac = getattr(self, "last_teacher_clamp_occupancy", None)
        if clamp_frac is not None and clamp_frac >= 0.2:
            weight = 0.0
        health = getattr(self, "_last_teacher_health", None)
        if health and not health.get("ok", True):
            weight = 0.0
        return float(max(0.0, weight))

    def _get_eval_teacher_model(self):
        """
        Returns teacher model for evaluation/validation.
        Uses EMA for smoother, more stable validation metrics.
        NOTE: KD and consistency use live teacher (self.teacher), not EMA.
        """
        if self.swa_eval_ready and self.teacher_swa is not None:
            return self.teacher_swa
        return self.teacher_ema

    def _maybe_reset_teacher_ema(self, val_losses):
        delta = getattr(self.cfg, "teacher_ema_reset_delta", 0.0)
        patience = getattr(self.cfg, "teacher_ema_reset_patience", 0)
        if delta <= 0 or patience <= 0 or self.teacher_ema is None:
            self.ema_reset_counter = 0
            return
        
        # Disable EMA reset during warmup phase
        warmup_epochs = getattr(self.cfg, "warmup_epochs", 0)
        if self.current_epoch < warmup_epochs:
            # During warmup, let EMA track naturally with aggressive decay
            self.ema_reset_counter = 0
            return
        
        live = val_losses.get("teacher_live")
        ema = val_losses.get("teacher_ema_loss")
        if live is None or ema is None:
            self.ema_reset_counter = 0
            return
        
        # Reset if EMA gap exceeds threshold (default 0.02)
        # This prevents EMA from lagging too far behind live teacher improvements
        gap = ema - live
        if gap > delta:
            self.ema_reset_counter += 1
            if self.ema_reset_counter >= patience:
                self.teacher_ema.load_state_dict(self.teacher.state_dict())
                self.ema_reset_counter = 0
                print(f"[EMA] ✅ Reset EMA to live teacher (gap={gap:.4f}, epoch {self.current_epoch + 1})")
        else:
            if self.ema_reset_counter > 0:
                self.ema_reset_counter = 0

    def _update_teacher_fusion_scale(self):
        if not hasattr(self.teacher, 'set_fusion_residual_scale'):
            return
        min_scale = max(0.05, getattr(self.cfg, "teacher_fusion_scale_min", 0.1))
        max_scale = getattr(self.cfg, "teacher_fusion_scale_max", 1.0)
        activation_scale = max(min_scale, getattr(self.cfg, "teacher_fusion_activation_scale", 0.4))
        activation_epoch = max(1, getattr(self.cfg, "teacher_fusion_activation_epoch", 15))
        ramp_epochs = max(activation_epoch, getattr(self.cfg, "teacher_fusion_ramp_epochs", 60))
        epoch = self.current_epoch + 1

        if epoch <= activation_epoch:
            progress = min(1.0, epoch / activation_epoch)
            target_scale = min_scale + (activation_scale - min_scale) * progress
        else:
            ramp_progress = min(1.0, (epoch - activation_epoch) / max(1, ramp_epochs - activation_epoch))
            target_scale = activation_scale + (max_scale - activation_scale) * ramp_progress

        quality = self._get_quality_signal()
        q_low = self._get_epoch_quality_floor(
            prefix="fusion_quality_low",
            start=getattr(self.cfg, "fusion_quality_low_start", 0.48),
            end=getattr(self.cfg, "fusion_quality_low_end", 0.58),
            ramp_epochs=getattr(self.cfg, "fusion_quality_low_ramp_epochs", 40),
            margin=getattr(self.cfg, "fusion_quality_margin", 0.05)
        )
        q_high = getattr(self.cfg, "fusion_quality_high", 0.62)
        decay = getattr(self.cfg, "fusion_low_quality_decay", 0.03)
        q_span = max(1e-3, q_high - q_low)
        quality_factor = float(np.clip((quality - q_low) / q_span, 0.0, 1.0))
        if quality < q_low:
            target_scale = max(min_scale, self.last_fusion_scale - decay)
        else:
            quality_cap = min_scale + (activation_scale - min_scale) * quality_factor
            target_scale = min(target_scale, quality_cap)
            if quality > q_high:
                boost = (quality - q_high) / max(1e-6, (1.0 - q_high))
                quality_bonus = getattr(self.cfg, "fusion_quality_bonus", 0.2) * max(0.0, boost)
                target_scale = min(max_scale, target_scale + quality_bonus)

        # CRITICAL FIX: Higher residual target (0.9-1.0) to ensure strong gradient flow
        residual_target = getattr(self.cfg, "teacher_fusion_residual_target", 0.9)  # Raised from min_scale (was 0.4)
        if epoch >= activation_epoch:
            target_scale = max(target_scale, residual_target)
        target_scale = float(np.clip(target_scale, min_scale, max_scale))
        self.last_fusion_scale = target_scale
        
        # CRITICAL FIX: Controlled activation of fusion residuals
        # Start at 0.3, ramp to 0.4 (not 0.6) to prevent attention explosion
        # 0.4 is stable but strong enough - prevents std > 100 while allowing learning
        if epoch < 10:
            fusion_residual_scale = 0.3  # Start low for stability
        elif epoch < 30:
            # Slowly ramp: 0.3 -> 0.4 over 20 epochs (reduced from 0.6 to prevent explosion)
            progress = (epoch - 10) / 20.0
            fusion_residual_scale = 0.3 + 0.1 * progress  # Ramp to 0.4
        else:
            # After epoch 30, use target_scale but cap at 0.4 (prevents explosion while allowing learning)
            fusion_residual_scale = min(target_scale, 0.4)
        
        # EMERGENCY FIX: Set student_kv_scale from config (not from target_scale)
        # This ensures student features are effective even if fusion scale is low
        student_kv_scale = getattr(self.cfg, "student_kv_scale", 1.0)
        
        skip_target = getattr(self.cfg, "teacher_student_skip_scale", 0.5)
        skip_ramp = getattr(self.cfg, "teacher_student_skip_ramp_epochs", activation_epoch)
        if epoch <= skip_ramp:
            skip_scale = skip_target * (epoch / max(1, skip_ramp))
        else:
            skip_scale = skip_target
        
        for model in [self.teacher, self.teacher_ema, self.teacher_swa]:
            if model is not None and hasattr(model, 'set_fusion_residual_scale'):
                model.set_fusion_residual_scale(fusion_residual_scale)
            if model is not None and hasattr(model, 'set_student_kv_scale'):
                model.set_student_kv_scale(student_kv_scale)
            if model is not None and hasattr(model, 'set_student_skip_scale'):
                model.set_student_skip_scale(skip_scale)
        if self.debug_mode and epoch % 5 == 0:
            self.safe_debug_print(f"[CATN] Fusion residual scale set to {target_scale:.3f} (quality={quality:.3f})")

    def _update_quality_trackers(self, avg_quality, best_quality, std_quality):
        value = avg_quality if avg_quality > 0 else best_quality
        if value <= 0:
            self.latest_quality_stats = (avg_quality, best_quality, std_quality)
            return
        momentum = getattr(self.cfg, "quality_smoothing_momentum", 0.8)
        if self.quality_score_ema is None:
            self.quality_score_ema = value
        else:
            self.quality_score_ema = momentum * self.quality_score_ema + (1 - momentum) * value
        self.latest_quality_stats = (avg_quality, best_quality, std_quality)

    def _get_quality_signal(self):
        if self.quality_score_ema is not None:
            return float(self.quality_score_ema)
        return float(self.latest_quality_stats[0])

    def _get_epoch_quality_floor(self, prefix, start, end, ramp_epochs, margin=0.05):
        ramp_epochs = max(1, ramp_epochs)
        progress = min(1.0, max(0.0, (self.current_epoch + 1) / ramp_epochs))
        ramp_value = float(start + (end - start) * progress)
        if margin is None:
            return max(0.0, ramp_value)
        quality_cap = self._get_quality_signal() + margin
        floor = min(ramp_value, quality_cap)
        return max(0.0, floor)

    def _soft_confidence(self, quality, low, high, min_scale, max_scale):
        if high <= low:
            return float(max_scale)
        ratio = (quality - low) / (high - low)
        ratio = float(np.clip(ratio, 0.0, 1.0))
        return float(min_scale + (max_scale - min_scale) * ratio)

    def _collect_unlabeled_diagnostics(self, unlabeled_images, teacher_pred_consistency, 
                                       student_preds_unlabeled, quality_weights_filtered, 
                                       raw_quality_scores, scores_filtered):
        """Collect diagnostic metrics for unlabeled batch."""
        if teacher_pred_consistency is None or unlabeled_images is None:
            return
        
        # Initialize diagnostic accumulators if not exists
        if not hasattr(self, '_unlabeled_diagnostics'):
            self._unlabeled_diagnostics = {
                'teacher_conf_high': [],  # > 0.9
                'teacher_conf_medium': [],  # > 0.7
                'teacher_entropy': [],
                'au_disagreement': [],
                'teacher_ema_gap': [],
                'num_samples': 0
            }
        
        with torch.no_grad():
            # 1. Teacher confidence > 0.9 and > 0.7
            teacher_probs = teacher_pred_consistency
            if teacher_probs.dim() == 4:
                teacher_probs = teacher_probs[:, 0]  # Remove channel dim if present
            elif teacher_probs.dim() == 3:
                teacher_probs = teacher_probs.squeeze(1)
            
            # Per-sample max confidence (for segmentation, use max over spatial dims)
            teacher_max_conf = teacher_probs.view(teacher_probs.size(0), -1).max(dim=1)[0]
            teacher_mean_conf = teacher_probs.view(teacher_probs.size(0), -1).mean(dim=1)
            
            conf_high = (teacher_max_conf > 0.9).float().mean().item()
            conf_medium = (teacher_max_conf > 0.7).float().mean().item()
            self._unlabeled_diagnostics['teacher_conf_high'].append(conf_high)
            self._unlabeled_diagnostics['teacher_conf_medium'].append(conf_medium)
            
            # 2. Mean prediction entropy
            # Entropy = -sum(p * log(p) + (1-p) * log(1-p))
            eps = 1e-7
            p_clamped = teacher_probs.clamp(eps, 1 - eps)
            entropy = -(p_clamped * torch.log(p_clamped) + (1 - p_clamped) * torch.log(1 - p_clamped))
            mean_entropy = entropy.view(entropy.size(0), -1).mean(dim=1).mean().item()
            self._unlabeled_diagnostics['teacher_entropy'].append(mean_entropy)
            
            # 3. AU disagreement: teacher vs majority student
            if student_preds_unlabeled and len(student_preds_unlabeled) > 0:
                student_probs_list = []
                for name in self.student_names:
                    if name in student_preds_unlabeled:
                        pred = student_preds_unlabeled[name]
                        if pred.dim() == 4:
                            pred = pred[:, 0] if pred.shape[1] > 1 else pred.squeeze(1)
                        elif pred.dim() == 3:
                            pred = pred.squeeze(1)
                        student_probs_list.append(torch.sigmoid(pred))
                
                if student_probs_list:
                    # Majority vote: average student predictions, threshold at 0.5
                    student_avg = torch.stack(student_probs_list).mean(dim=0)
                    student_majority = (student_avg > 0.5).float()
                    teacher_binary = (teacher_probs > 0.5).float()
                    
                    # Disagreement: pixels where teacher != majority student
                    disagreement = (teacher_binary != student_majority).float()
                    disagreement_ratio = disagreement.view(disagreement.size(0), -1).mean(dim=1).mean().item()
                    self._unlabeled_diagnostics['au_disagreement'].append(disagreement_ratio)
            
            # 4. Teacher vs EMA logit gap (if EMA available)
            if hasattr(self, 'teacher_ema') and self.teacher_ema is not None:
                try:
                    local_clamp = self.clamp_val
                    teacher_student_feats = self._build_feature_list({
                        name: self._extract_student_feature(self.students[name]) 
                        for name in self.students
                    })
                    teacher_live_logits = self.teacher(unlabeled_images, teacher_student_feats)
                    teacher_live_logits = teacher_live_logits.clamp(-local_clamp, local_clamp)
                    teacher_ema_logits = self.teacher_ema(unlabeled_images, teacher_student_feats)
                    teacher_ema_logits = teacher_ema_logits.clamp(-local_clamp, local_clamp)
                    
                    if teacher_live_logits.dim() == 4:
                        teacher_live_logits = teacher_live_logits[:, 0] if teacher_live_logits.shape[1] > 1 else teacher_live_logits.squeeze(1)
                    if teacher_ema_logits.dim() == 4:
                        teacher_ema_logits = teacher_ema_logits[:, 0] if teacher_ema_logits.shape[1] > 1 else teacher_ema_logits.squeeze(1)
                    
                    # Per-sample gap (L2 norm of logit difference)
                    gap = (teacher_live_logits - teacher_ema_logits).abs()
                    gap_per_sample = gap.view(gap.size(0), -1).mean(dim=1)
                    self._unlabeled_diagnostics['teacher_ema_gap'].extend(gap_per_sample.cpu().tolist())
                except Exception as e:
                    pass  # Skip if fails
            
            self._unlabeled_diagnostics['num_samples'] += unlabeled_images.size(0)
            
            # 6. Save sample images/logits for manual inspection (every 10 epochs, first 3 samples)
            if self.current_epoch % 10 == 0 and unlabeled_images.size(0) > 0:
                self._save_sample_diagnostics(
                    unlabeled_images[:min(3, unlabeled_images.size(0))],
                    teacher_pred_consistency[:min(3, teacher_pred_consistency.size(0))] if teacher_pred_consistency is not None else None,
                    student_preds_unlabeled,
                    quality_weights_filtered[:min(3, quality_weights_filtered.size(0))] if quality_weights_filtered is not None else None,
                    raw_quality_scores[:min(3, raw_quality_scores.size(0))] if raw_quality_scores is not None else None,
                    self.current_epoch
                )
    
    def _save_epoch_prediction_sample(self, image, mask, prediction_logits, metrics, epoch, threshold=None):
        """
        Save a sample prediction visualization each epoch for comparison.
        Shows: Original Image, Ground Truth Mask, Prediction, Overlay
        
        Args:
            threshold: Threshold to use for binarization (default: 0.25 for sharper edges)
        """
        save_dir = os.path.join(self.cfg.checkpoint_dir, "epoch_predictions")
        os.makedirs(save_dir, exist_ok=True)
        try:
            # Convert tensors to numpy
            img = image[0].cpu()
            gt_mask = mask[0].cpu()
            pred_logits = prediction_logits[0].cpu()
            pred_prob = torch.sigmoid(pred_logits)

            # Threshold for binarization
            if threshold is None:
                threshold = 0.25
            else:
                threshold = float(threshold)

            pred_binary = (pred_prob > threshold).float()
            pred_binary_np = pred_binary.squeeze().numpy()
            # Apply a light morphological closing (3x3) to tighten boundaries
            try:
                import scipy.ndimage as ndi
                pred_binary_np = ndi.binary_closing(pred_binary_np, structure=np.ones((3, 3))).astype(np.float32)
            except Exception:
                pred_binary_np = pred_binary_np.astype(np.float32)

            # Handle image format (RGB or grayscale)
            if img.shape[0] == 3:
                img_np = img.permute(1, 2, 0).numpy()
                if img_np.min() < 0:
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    img_np = img_np * std + mean
                img_np = np.clip(img_np, 0, 1)
                img_display = 0.299 * img_np[:, :, 0] + 0.587 * img_np[:, :, 1] + 0.114 * img_np[:, :, 2]
            else:
                img_display = img.squeeze().numpy()
                if img_display.min() < 0:
                    img_display = (img_display + 1.0) / 2.0
                img_display = np.clip(img_display, 0, 1)

            gt_mask_np = gt_mask.squeeze().numpy()

            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(img_display, cmap='gray')
            axes[0].set_title('Input Image')
            axes[0].axis('off')

            axes[1].imshow(gt_mask_np, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title('Ground Truth Mask')
            axes[1].axis('off')

            dice = metrics.get('dice', 0.0)
            iou = metrics.get('iou', 0.0)
            axes[2].imshow(pred_binary_np, cmap='gray', vmin=0, vmax=1)
            axes[2].set_title(f'Prediction (Dice: {dice:.3f}, IoU: {iou:.3f}, Thr: {threshold:.2f})')
            axes[2].axis('off')

            axes[3].imshow(img_display, cmap='gray')
            gt_overlay = np.zeros((*gt_mask_np.shape, 3))
            gt_overlay[:, :, 0] = gt_mask_np
            axes[3].imshow(gt_overlay, alpha=0.5, cmap='Reds')
            pred_overlay = np.zeros((*pred_binary_np.shape, 3))
            pred_overlay[:, :, 1] = pred_binary_np
            axes[3].imshow(pred_overlay, alpha=0.5, cmap='Greens')
            axes[3].set_title('Overlay (Red=GT, Green=Pred)')
            axes[3].axis('off')

            title = f'Epoch {epoch} - Dice: {dice:.4f}, IoU: {iou:.4f}'
            if 'hd95' in metrics and not np.isnan(metrics['hd95']):
                title += f', HD95: {metrics["hd95"]:.2f}'
            if "asd" in metrics and not np.isnan(metrics["asd"]):
                title += f", ASD: {metrics['asd']:.2f}"
            plt.suptitle(title, fontsize=12)
            plt.tight_layout()

            save_path = os.path.join(save_dir, f'epoch_{epoch:03d}_prediction.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[VISUAL] Saved prediction sample to {save_path}", flush=True)
        except Exception as e:
            print(f"[VISUAL] Failed to save prediction sample: {e}", flush=True)
    
    def _save_sample_diagnostics(self, images, teacher_probs, student_preds, quality_weights, quality_scores, epoch_idx):
        """Save sample unlabeled images, logits, and masks for manual inspection."""
        try:
            try:
                import torchvision.utils as vutils
            except ImportError:
                # Fallback if torchvision not available
                return
            save_dir = os.path.join(self.cfg.checkpoint_dir, "diagnostics", f"epoch_{epoch_idx}")
            os.makedirs(save_dir, exist_ok=True)
            
            # Save images
            if images is not None:
                vutils.save_image(images, os.path.join(save_dir, "unlabeled_images.png"), normalize=True)
            
            # Save teacher predictions
            if teacher_probs is not None:
                vutils.save_image(teacher_probs, os.path.join(save_dir, "teacher_probs.png"), normalize=False)
            
            # Save student predictions
            for name, pred in student_preds.items():
                if pred is not None:
                    pred_prob = torch.sigmoid(pred) if pred.dim() == 4 else torch.sigmoid(pred.unsqueeze(1))
                    if pred_prob.dim() == 4 and pred_prob.shape[1] > 1:
                        pred_prob = pred_prob[:, 0:1]
                    vutils.save_image(pred_prob[:min(3, pred_prob.size(0))], 
                                    os.path.join(save_dir, f"student_{name}_probs.png"), normalize=False)
            
            # Save judge weight mask (low quality regions)
            if quality_weights is not None:
                threshold = 0.5  # Configurable threshold
                low_quality_mask = (quality_weights < threshold).float()
                if low_quality_mask.dim() == 1:
                    # Expand to spatial dimensions for visualization
                    low_quality_mask = low_quality_mask.view(-1, 1, 1, 1).expand_as(images[:, 0:1])
                vutils.save_image(low_quality_mask[:min(3, low_quality_mask.size(0))], 
                                os.path.join(save_dir, "judge_low_quality_mask.png"), normalize=False)
            
            # Save quality scores as text
            if quality_scores is not None:
                with open(os.path.join(save_dir, "quality_scores.txt"), "w") as f:
                    for i, score in enumerate(quality_scores[:min(3, quality_scores.size(0))]):
                        f.write(f"Sample {i}: {score.item():.4f}\n")
        except Exception as e:
            # Don't fail training if saving fails
            pass
    
    def _log_unlabeled_diagnostics(self, epoch_idx):
        """Log accumulated unlabeled diagnostics."""
        if not hasattr(self, '_unlabeled_diagnostics') or self._unlabeled_diagnostics['num_samples'] == 0:
            return
        
        diag = self._unlabeled_diagnostics
        self.safe_debug_print(f"[DIAG][Epoch {epoch_idx}] Unlabeled Batch Diagnostics (n={diag['num_samples']}):")
        
        if diag['teacher_conf_high']:
            conf_high_avg = np.mean(diag['teacher_conf_high'])
            conf_medium_avg = np.mean(diag['teacher_conf_medium'])
            self.safe_debug_print(f"  Teacher confidence >0.9: {conf_high_avg:.1%}, >0.7: {conf_medium_avg:.1%}")
        
        if diag['teacher_entropy']:
            entropy_avg = np.mean(diag['teacher_entropy'])
            self.safe_debug_print(f"  Teacher mean entropy: {entropy_avg:.4f} (lower = more confident)")
        
        if diag['au_disagreement']:
            disagreement_avg = np.mean(diag['au_disagreement'])
            self.safe_debug_print(f"  AU disagreement (teacher vs majority student): {disagreement_avg:.1%}")
        
        if diag['teacher_ema_gap']:
            gaps = np.array(diag['teacher_ema_gap'])
            p25, p50, p75 = np.percentile(gaps, [25, 50, 75])
            self.safe_debug_print(f"  Teacher vs EMA logit gap: p25={p25:.4f}, p50={p50:.4f}, p75={p75:.4f}")
        
        # Reset for next epoch
        self._unlabeled_diagnostics = {
            'teacher_conf_high': [],
            'teacher_conf_medium': [],
            'teacher_entropy': [],
            'au_disagreement': [],
            'teacher_ema_gap': [],
            'num_samples': 0
        }

    def _collect_validation_diagnostics(self):
        """Collect teacher vs EMA logit gap during validation."""
        if not hasattr(self, '_val_diagnostics'):
            self._val_diagnostics = {'teacher_ema_gap': []}
        
        # This will be populated during validation if needed
        # For now, we collect it in unlabeled batch processing
        pass

    def _get_curriculum_keep_ratio(self):
        start = float(getattr(self.cfg, "curriculum_keep_ratio_start", 1.0))
        end = float(getattr(self.cfg, "curriculum_keep_ratio_end", 1.0))
        ramp_epochs = getattr(self.cfg, "curriculum_keep_ratio_ramp_epochs", 0)
        if ramp_epochs <= 0:
            ratio = end
        else:
            progress = min(1.0, max(0.0, (self.current_epoch + 1) / ramp_epochs))
            ratio = start + (end - start) * progress
        return float(np.clip(ratio, 0.0, 1.0))


    def _get_unlabeled_grad_scale(self):
        start = getattr(self.cfg, "unlabeled_grad_scale_start", 1.0)
        end = getattr(self.cfg, "unlabeled_grad_scale_end", 1.0)
        hold = max(0, getattr(self.cfg, "unlabeled_grad_scale_hold_epochs", 0))
        ramp_epochs = max(1, getattr(self.cfg, "unlabeled_grad_scale_ramp_epochs", 30))
        effective_epoch = self.current_epoch - getattr(self.cfg, "warmup_epochs", 0)
        if effective_epoch < hold:
            return float(start)
        progress = min(1.0, max(0.0, (effective_epoch - hold) / ramp_epochs))
        scale = start + (end - start) * progress
        return float(scale)

    def _get_feature_distil_weight(self):
        start = getattr(self.cfg, "feature_distil_weight_start", 0.0)
        end = getattr(self.cfg, "feature_distil_weight_end", 0.0)
        ramp_epochs = max(1, getattr(self.cfg, "feature_distil_ramp_epochs", 30))
        progress = min(1.0, max(0.0, (self.current_epoch - getattr(self.cfg, "warmup_epochs", 0)) / ramp_epochs))
        weight = start + (end - start) * progress
        return float(max(0.0, weight))

    def _get_kd_weight_floor(self):
        floor = getattr(self.cfg, "kd_weight_floor", 0.0)
        epochs = getattr(self.cfg, "kd_weight_floor_epochs", 0)
        if floor <= 0 or epochs <= 0:
            return 0.0
        return float(floor if self.current_epoch < epochs else 0.0)

    def _update_student_loss_ema(self, sup_losses):
        momentum = getattr(self.cfg, "loss_confidence_momentum", 0.9)
        for name, loss in sup_losses.items():
            value = float(loss.detach().mean().item())
            prev = self.student_loss_ema.get(name)
            if prev is None:
                ema = value
            else:
                ema = momentum * prev + (1 - momentum) * value
            self.student_loss_ema[name] = ema
            self.student_last_sup_loss[name] = value

    def _get_student_loss_confidence(self, student_name):
        ema = self.student_loss_ema.get(student_name)
        last = self.student_last_sup_loss.get(student_name)
        if ema is None or last is None:
            return float(getattr(self.cfg, "loss_confidence_default", 0.5))
        scale = getattr(self.cfg, "loss_confidence_scale", 5.0)
        improvement = (ema - last) / max(abs(ema) + 1e-6, 1e-6)
        confidence = 0.5 + 0.5 * math.tanh(scale * improvement)
        return float(np.clip(confidence, 0.0, 1.0))

    def _get_overall_student_confidence(self):
        if not self.students:
            return float(getattr(self.cfg, "loss_confidence_default", 0.5))
        confidences = [self._get_student_loss_confidence(name) for name in self.students.keys()]
        return float(sum(confidences) / len(confidences))


