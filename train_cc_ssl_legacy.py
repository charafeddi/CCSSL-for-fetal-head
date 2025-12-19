"""
Main Training Script for Competitive Collaborative Semi-Supervised Learning (CC-SSL)
Implements the full pipeline as described in the architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.tensorboard import SummaryWriter
import os
import copy
import math

# CRITICAL FIX: Enable CUDA memory optimization to prevent fragmentation
# This allows PyTorch to use expandable memory segments, reducing fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# CRITICAL FIX: Enable CUDA optimizations for better memory efficiency
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
import os
import argparse
from tqdm import tqdm
import numpy as np
import time

from models import UNet, SwinUNet, GeomAwareUNet
from models.teacher import CrossAttentionTeacher
from judge import DualScoringJudge
from losses import SupervisedLoss, ConsistencyLoss
from data import get_dataloaders
from utils.visualization import plot_learning_curves, save_history
from utils.metrics import SegmentationMetrics, compute_dice

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class UnlabeledBatchResult:
    has_data: bool
    teacher_pl_loss: torch.Tensor
    current_pl_weight: float
    teacher_view_consistency_loss: torch.Tensor
    loser_preds_by_student: Dict[str, List]
    teacher_unlabeled_view_filtered: Optional[torch.Tensor]
    teacher_unlabeled_view_weak_filtered: Optional[torch.Tensor]
    teacher_student_feats_filtered: Optional[List[torch.Tensor]]
    teacher_pred_consistency: Optional[torch.Tensor]
    quality_weights_filtered: Optional[torch.Tensor]
    raw_quality_scores: Optional[torch.Tensor]
    quality_logs: Tuple[List[float], List[float]]
    quality_stats: Tuple[float, float, float]


class CCSSLTrainer:
    """
    Competitive Collaborative Semi-Supervised Learning Trainer
    """
    
    def __init__(self, config):
        self.config = config
        
        # CRITICAL: Force GPU if requested, otherwise auto-detect
        force_device = getattr(config, 'device', None)
        if force_device:
            self.device = torch.device(force_device)
            print(f"Using device: {self.device} (forced by --device argument)")
            if force_device == 'cuda':
                # Verify GPU is actually working
                try:
                    test_tensor = torch.zeros(1).to(self.device)
                    print(f"  ✓ GPU verified: {torch.cuda.get_device_name(0)}")
                    print(f"  ✓ CUDA Version: {torch.version.cuda}")
                    print(f"  ✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
                    del test_tensor
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"  ⚠️  WARNING: GPU device specified but not working: {e}")
                    print(f"  Falling back to CPU...")
                    self.device = torch.device('cpu')
        else:
            # Auto-detect: prefer CUDA if available
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
                print(f"✓ Using device: {self.device}")
                try:
                    print(f"  GPU: {torch.cuda.get_device_name(0)}")
                    print(f"  CUDA Version: {torch.version.cuda}")
                    print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
                except Exception as e:
                    print(f"  ⚠️  Warning: Could not get GPU info: {e}")
            else:
                self.device = torch.device('cpu')
                print(f"⚠️  Using device: {self.device} (CUDA not available)")
                print(f"  CUDA available: {torch.cuda.is_available()}")
                try:
                    device_count = torch.cuda.device_count()
                    print(f"  CUDA device count: {device_count}")
                    if device_count > 0:
                        print(f"  ⚠️  WARNING: System has {device_count} GPU(s) but PyTorch can't use them!")
                        print(f"  This means PyTorch was installed WITHOUT CUDA support (CPU-only version)")
                        print(f"  To fix this, reinstall PyTorch with CUDA support:")
                        print(f"    1. Check your CUDA version: nvidia-smi")
                        print(f"    2. Install PyTorch with CUDA from: https://pytorch.org/get-started/locally/")
                        print(f"    3. Example for CUDA 11.8: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
                        print(f"    4. Example for CUDA 12.1: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
                except Exception as e:
                    print(f"  Could not check CUDA device count: {e}")
                print(f"  ⚠️  WARNING: Training will be very slow on CPU!")
                print(f"  💡 TIP: Use --device cuda to force GPU usage (if you have a GPU)")
        
        # CRITICAL: Optimize CPU performance for Swin-UNet
        if self.device.type == 'cpu':
            # Limit CPU threads to prevent hanging/overload
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            print(f"⚠️  CPU mode: Limited to {torch.get_num_threads()} threads for stability")
            # Option to skip unlabeled data on CPU (DEPRECATED: breaks ensemble distillation)
            # With ensemble distillation, we need all students to predict on unlabeled data
            self.skip_unlabeled_on_cpu = getattr(config, 'skip_unlabeled_on_cpu', False)
            if self.skip_unlabeled_on_cpu:
                print("⚠️  WARNING: --skip_unlabeled_on_cpu is enabled but will break ensemble distillation!")
                print("   Ensemble distillation requires all students to predict on unlabeled data.")
                print("   Consider using --cpu_unlabeled_batch_size to reduce batch size instead.")
            
            # CPU-specific optimizations for unlabeled data
            self.cpu_unlabeled_batch_size = getattr(config, 'cpu_unlabeled_batch_size', None)
            if self.cpu_unlabeled_batch_size:
                print(f"✓ CPU unlabeled batch size: {self.cpu_unlabeled_batch_size} (reduced for Swin-UNet)")
        else:
            self.skip_unlabeled_on_cpu = False
            # GPU memory optimization - clear cache at initialization
            torch.cuda.empty_cache()
            print(f"✓ GPU memory cache cleared")
            # GPU memory optimization
            torch.cuda.empty_cache()
            print(f"✓ GPU memory cache cleared")
        
        # Initialize models
        self.students = self._init_students()
        self.teacher = self._init_teacher()
        # CRITICAL FIX (Bug 6): Initialize EMA teacher for stable updates
        # EMA teacher is updated via exponential moving average, not gradients
        # This provides stability and is standard in SOTA teacher-student SSL systems
        self.teacher_ema = self._init_teacher_ema()
        self.teacher_swa = None  # Optional SWA snapshot for final evaluation/saving
        self.swa_eval_ready = False
        self.last_teacher_grad_norm = (None, None)
        self.last_teacher_logit_percentiles = None
        self.judge = self._init_judge()
        freeze_students_arg = getattr(config, 'freeze_students', '')
        if isinstance(freeze_students_arg, str):
            self.frozen_students = {
                name.strip().upper()
                for name in freeze_students_arg.split(',')
                if name.strip()
            }
        elif isinstance(freeze_students_arg, (list, tuple, set)):
            self.frozen_students = {str(name).strip().upper() for name in freeze_students_arg}
        else:
            self.frozen_students = set()
        for name in list(self.frozen_students):
            if name not in self.students:
                self.frozen_students.remove(name)
        
        # Initialize optimizers
        self.optimizers = self._init_optimizers()
        self.teacher_default_lr = self.optimizers['teacher'].param_groups[0]['lr']
        
        # Debug mode: Only print debug info in first epoch or when explicitly enabled
        # CRITICAL FIX: Disable debug logging after epoch 1 to prevent GPU memory fragmentation
        # Debug prints cause CPU-GPU syncs which fragment memory
        self.debug_mode = getattr(config, 'debug_mode', False)
        
        # CRITICAL FIX: Initialize current_epoch before using it in debug code
        self.current_epoch = 0
        
        # Helper function for safe debug printing (only prints in debug mode or first epoch)
        def safe_debug_print(*args, **kwargs):
            if self.debug_mode or self.current_epoch <= 1:
                print(*args, **kwargs)
        
        self.safe_debug_print = safe_debug_print
        
        # DEBUG: Verify teacher optimizer contains parameters (E - Optimizer Check)
        # Only print in debug mode or first epoch
        if self.debug_mode or self.current_epoch == 0:
            teacher_params = list(self.teacher.parameters())
            teacher_optimizer_params = len(self.optimizers['teacher'].param_groups[0]['params'])
            teacher_total_params = sum(1 for _ in self.teacher.parameters())
            self.safe_debug_print(f"[DEBUG] Teacher optimizer: {teacher_optimizer_params} param groups, {teacher_total_params} total parameters")
            if teacher_optimizer_params == 0:
                self.safe_debug_print("⚠️  WARNING: Teacher optimizer has no parameters! Teacher will not update!")
        
        # CRITICAL FIX (Collapse Fix): Use equal Dice + BCE weights (0.5/0.5) like the old model that reached 97% Dice
        # Previous: 0.67/0.33 caused collapse on sparse masks (1% foreground)
        # Equal weights ensure Dice forces shape prediction while BCE provides pixel-level supervision
        # This is the optimal loss for fetal head segmentation with sparse masks
        dice_weight = getattr(config, 'dice_weight', 0.5)  # CRITICAL FIX: Changed from 0.67 to 0.5 (equal with BCE)
        bce_weight = getattr(config, 'bce_weight', 0.5)   # CRITICAL FIX: Changed from 0.33 to 0.5 (equal with Dice)
        self.supervised_loss = SupervisedLoss(
            dice_weight=dice_weight,
            bce_weight=bce_weight
        )
        self.consistency_loss = ConsistencyLoss()
        
        # Consistency loss ramp-up parameters (slower ramp to prevent early collapse)
        self.cons_ramp_epochs = getattr(config, 'cons_ramp_epochs', 30)  # Ramp up over first 30 epochs (reduced from 50)
        self.cons_weight_max = config.cons_weight  # Maximum consistency weight
        self.cons_weight_early_max = getattr(config, 'cons_weight_early_max', 0.6)
        self.cons_early_ramp_epochs = getattr(config, 'cons_early_ramp_epochs', 10)
        self.consistency_alpha = getattr(config, 'consistency_alpha', 2.0)
        self.consistency_ramp_epochs = getattr(config, 'consistency_ramp_epochs', 10)
        self.consistency_min_factor = getattr(config, 'consistency_min_factor', 0.4)
        self.consistency_quality_min = getattr(config, 'consistency_quality_min', 0.05)
        self.consistency_fg_scale_power = getattr(config, 'consistency_fg_scale_power', 0.5)
        self.consistency_fg_scale_max = getattr(config, 'consistency_fg_scale_max', 10.0)
        self.consistency_gap_margin = getattr(config, 'consistency_gap_margin', 0.05)
        self.consistency_winner_factor = getattr(config, 'consistency_winner_factor', 0.7)
        self.student_view_configs = {
            'A': {'brightness': 0.05, 'contrast': 0.05, 'color_shift': 0.02, 'noise': 0.01, 'dropout': 0.0, 'blur_prob': 0.0},
            'B': {'brightness': 0.20, 'contrast': 0.25, 'color_shift': 0.05, 'noise': 0.06, 'dropout': 0.05, 'blur_prob': 0.40},
            'C': {'brightness': 0.10, 'contrast': 0.15, 'color_shift': 0.04, 'noise': 0.04, 'dropout': 0.02, 'blur_prob': 0.20},
        }
        self.teacher_view_configs = {
            'weak': {
                'brightness': 0.10,
                'contrast': 0.10,
                'color_shift': 0.04,
                'noise': 0.03,
                'dropout': 0.02,
                'blur_prob': 0.10
            },
            'strong': {
            'brightness': 0.25,
            'contrast': 0.30,
            'color_shift': 0.10,
            'noise': 0.10,
            'dropout': 0.10,
            'blur_prob': 0.20,
            'gaussian_blur_prob': 0.6,
            'gaussian_blur_kernel': 5,
            'rand_gamma': (0.7, 1.3),
            'cutout_prob': 0.5,
            'cutout_max_fraction': 0.35,
            'gridmask_prob': 0.4,
            'gridmask_tile': 32,
            'gridmask_ratio': 0.4
            }
        }
        self.teacher_aug_ramp_epochs = getattr(config, 'teacher_aug_ramp_epochs', 20)
        self.teacher_recon_weight = getattr(config, 'teacher_recon_weight', 0.5)
        self.teacher_recon_patch_size = getattr(config, 'teacher_recon_patch_size', 16)
        self.teacher_recon_mask_ratio = getattr(config, 'teacher_recon_mask_ratio', 0.4)
        self.teacher_view_consistency_weight = getattr(config, 'teacher_view_consistency_weight', 0.3)
        self.teacher_view_consistency_start = getattr(config, 'teacher_view_consistency_start', getattr(config, 'warmup_epochs', 3))
        self.teacher_kd_gate_sharpness = getattr(config, 'teacher_kd_gate_sharpness', 8.0)
        self.teacher_kd_gate_bias = getattr(config, 'teacher_kd_gate_bias', 0.0)
        self.teacher_kd_gate_min = getattr(config, 'teacher_kd_gate_min', 0.7)
        self.teacher_kd_force_epochs = getattr(config, 'teacher_kd_force_epochs', 40)
        self.teacher_pretrain_only = getattr(config, 'teacher_pretrain_only', False)
        self.teacher_extra_steps = getattr(config, 'teacher_extra_steps', 1)
        self.teacher_extra_steps_epochs = getattr(config, 'teacher_extra_steps_epochs', 0)
        self.teacher_pretrain_aug_ramp_epochs = getattr(config, 'teacher_pretrain_aug_ramp_epochs', 9999)
        self.freeze_students_during_warmup = getattr(config, 'freeze_students_during_warmup', False) or self.teacher_pretrain_only
        self.teacher_warmup_lr = getattr(config, 'teacher_warmup_lr', None)
        self.teacher_ema_decay_warm = getattr(config, 'teacher_ema_decay_warm', 0.97)
        self.teacher_ema_decay_switch_epoch = getattr(config, 'teacher_ema_decay_switch_epoch', 80)
        if self.teacher_ema_decay_warm is not None and self.teacher_ema_decay_switch_epoch is None:
            self.teacher_ema_decay_switch_epoch = max(self.warmup_epochs, 1)
        self.quality_force_epochs = getattr(config, 'quality_force_epochs', 60)
        self.quality_weight_floor = getattr(config, 'quality_weight_floor', 0.5)
        self.logit_clamp_value = getattr(config, 'logit_clamp_value', None)
        self.teacher_fusion_ramp_epochs = getattr(config, 'teacher_fusion_ramp_epochs', 30)
        self.teacher_fusion_scale_min = getattr(config, 'teacher_fusion_scale_min', 0.1)
        self.teacher_fusion_activation_threshold = getattr(config, 'teacher_fusion_activation_threshold', 0.1)
        
        # CRITICAL: Swin-UNet (Student B) needs special handling
        # Give it more time to learn before applying consistency loss
        self.swin_cons_ramp_epochs = getattr(config, 'swin_cons_ramp_epochs', 50)  # Longer ramp for Swin-UNet
        self.swin_cons_early_ramp_epochs = getattr(config, 'swin_cons_early_ramp_epochs', 30)  # Longer early ramp
        
        # Ensemble Distillation parameters
        self.ensemble_temp = getattr(config, 'ensemble_temp', 0.5)  # Temperature for softmax on judge scores
        self.sharpen_temp = getattr(config, 'sharpen_temp', 0.2)  # Temperature for prediction sharpening
        # CRITICAL FIX: Lower threshold to allow consistency loss to activate
        # Judge scores are typically 0.4-0.5, so threshold must be below that
        # CRITICAL FIX (Plateau Analysis): Raise quality threshold to force better pseudo-labels
        # Previous: 0.05 accepts ALL pseudo-labels (even very bad ones) → teacher learns from noise
        # New: 0.20 forces better pseudo-labels to be used, preventing teacher from learning from low-quality ensemble
        # This ensures teacher learns from higher-quality predictions, not plateaued student outputs
        self.ensemble_quality_threshold = getattr(config, 'ensemble_quality_threshold', 0.10)
        # CRITICAL FIX (Plateau Analysis): Reduce KD weight to prevent teacher from overfitting to noisy ensemble
        # Previous: 1.5-2.5 caused teacher to learn 80-90% from KD (noisy plateaued students) → deadlock
        # New: 0.3-0.6 ensures balanced learning: 40-60% KD, 40-60% supervised
        # This prevents teacher from being dominated by low-quality pseudo-labels from plateaued students
        # KD ramp: start modest, ramp over first 25 epochs toward balanced 40-60% contribution
        self.teacher_pl_weight = getattr(config, 'teacher_pl_weight', 0.3)
        self.teacher_pl_weight_max = getattr(config, 'teacher_pl_weight_max', 1.0)
        self.teacher_pl_ramp_epochs = getattr(config, 'teacher_pl_ramp_epochs', 15)
        self.teacher_sup_weight = getattr(config, 'teacher_sup_weight', 1.0)  # Teacher supervised loss weight
        # CRITICAL FIX (Plateau Analysis): Further reduce EMA decay to prevent teacher from freezing
        # Previous: 0.995 still too slow, teacher parameters barely change (change = 0.00000000)
        # New: 0.99 allows faster teacher adaptation and prevents parameter freezing
        # This ensures teacher can actually learn and improve, not just copy plateaued students
        self.teacher_ema_decay = getattr(config, 'teacher_ema_decay', 0.995)  # EMA decay rate (weaker EMA so teacher adapts faster)
        self.use_swa = getattr(config, 'use_swa', False)
        self.swa_start_epoch = getattr(config, 'swa_start_epoch', 30)
        swa_lr = getattr(config, 'swa_lr', None)
        self.swa_lr = swa_lr if swa_lr is not None else self.config.learning_rate
        self.swa_enabled = False
        self.swa_model = None
        self.swa_scheduler = None
        
        # Judge score smoothing (running average)
        self.judge_smoothing_momentum = getattr(config, 'judge_smoothing_momentum', 0.9)
        self.judge_score_running_avg = None  # Will be initialized per batch
        
        # Warm-up stage: Teacher only learns from labeled data for first N epochs
        self.warmup_epochs = getattr(config, 'warmup_epochs', 3)
        self.distillation_temp = getattr(config, 'distillation_temp', 5.0)  # Temperature for KD
        
        # Initialize data loaders
        self.train_loader, self.val_loader, self.unlabeled_loader = self._init_dataloaders()
        
        # Tensorboard writer
        self.writer = SummaryWriter(log_dir=config.log_dir) if config.log_dir else None
        
        # Training state (current_epoch already initialized above for debug code)
        self.best_val_loss = float('inf')
        
        # Early stopping: Track best losses for ALL models
        self.best_val_losses = {
            'teacher': float('inf'),
            'student_a': float('inf'),
            'student_b': float('inf'),
            'student_c': float('inf')
        }
        self.early_stopping_patience = getattr(config, 'early_stopping_patience', 20)
        self.early_stopping_min_delta = getattr(config, 'early_stopping_min_delta', 1e-4)
        self.early_stopping_counter = {model: 0 for model in self.best_val_losses.keys()}
        
        # Training history for learning curves
        self.history = {
            'epochs': [],
            'train_loss': [],
            'train_sup_loss': [],
            'train_cons_loss': [],
            'train_teacher_loss': [],
            'val_loss': [],
            'student_a_val_loss': [],
            'student_b_val_loss': [],
            'student_c_val_loss': [],
            'teacher_val_loss': [],
            'teacher_live_val_loss': [],
            'teacher_ema_val_loss': [],
            'teacher_swa_val_loss': [],
            'avg_quality_score': [],
            'best_quality_score': []
        }
        
        # Adaptive competitive learning: Track teacher strength relative to students
        # If teacher is weak, use cooperative mode (all students learn from teacher)
        # If teacher is strong, use competitive mode (only losers learn from teacher)
        self.last_val_losses = {
            'teacher': float('inf'),
            'student_a': float('inf'),
            'student_b': float('inf'),
            'student_c': float('inf')
        }
        self.competitive_mode = True  # Start with competitive mode (assume teacher is strong)
        self.feature_stream_validated = False
    
    def _init_students(self):
        """Initialize three student models with proper weight initialization"""
        # Images are converted to RGB (3 channels) in dataset
        # Swin-UNet: Use local pretrained weights if available, otherwise random init
        swin_pretrained_path = getattr(self.config, 'swin_pretrained_path', None)
        swin_pretrained = getattr(self.config, 'swin_pretrained', False)
        
        students = {
            'A': UNet(n_channels=3, n_classes=1).to(self.device),
            'B': SwinUNet(in_channels=3, num_classes=1, 
                         pretrained=swin_pretrained,
                         pretrained_path=swin_pretrained_path).to(self.device),
            'C': GeomAwareUNet(n_channels=3, n_classes=1).to(self.device)
        }
        
        # Apply proper weight initialization for better convergence
        # This helps prevent the "predicting background" collapse
        for name, student in students.items():
            self._initialize_weights(student, name)
        
        return students
    
    def _initialize_weights(self, model, model_name):
        """Initialize model weights with Xavier/Kaiming initialization for better convergence"""
        # Skip Swin-UNet (Student B) - it has its own initialization from timm
        # The encoder is initialized by timm, and decoder uses default PyTorch init
        # This is fine - we don't want to interfere with timm's initialization
        if model_name == 'B':
            return
        
        # For U-Net (A) and Geom-Aware U-Net (C), initialize all layers
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                # Use Kaiming initialization for ReLU activations
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        
        # Special handling for output layer: initialize to predict small positive values
        # This helps prevent initial collapse to all zeros
        for name, module in model.named_modules():
            if 'outc' in name or 'out' in name.lower() or 'final' in name.lower():
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                    # Initialize output layer to produce small positive values
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                    if module.bias is not None:
                        # Small positive bias to encourage initial predictions > 0
                        nn.init.constant_(module.bias, -2.0)  # After sigmoid, this gives ~0.12
    
    def _init_teacher(self):
        """Initialize teacher model (Ensemble Knowledge Distillation)"""
        teacher_base_channels = getattr(self.config, 'teacher_base_channels', 64)
        teacher_proj_channels = getattr(self.config, 'teacher_proj_channels', 64)
        teacher_student_channels = getattr(self.config, 'teacher_student_channels', 64)
        teacher_cross_heads = getattr(self.config, 'teacher_cross_heads', 4)
        teacher_num_fusion_blocks = getattr(self.config, 'teacher_num_fusion_blocks', 2)
        teacher = CrossAttentionTeacher(
            in_channels=3,
            num_classes=1,
            base_channels=teacher_base_channels,
            num_students=len(self.students),
            student_channels=teacher_student_channels,
            proj_channels=teacher_proj_channels,
            num_heads=teacher_cross_heads,
            num_fusion_blocks=teacher_num_fusion_blocks,
            bilinear=False
        ).to(self.device)
        return teacher
    
    def _init_teacher_ema(self):
        """
        Initialize EMA teacher model (Bug 6 Fix)
        
        EMA teacher is updated via exponential moving average, providing stability.
        Standard in SOTA teacher-student SSL systems (Mean Teacher, FixMatch, FlexMatch, etc.)
        """
        # Create EMA teacher as a deep copy of the regular teacher
        # EMA teacher will be updated via EMA, not gradients
        teacher_ema = copy.deepcopy(self.teacher).to(self.device)
        # Set EMA teacher to eval mode (no batch norm updates)
        teacher_ema.eval()
        # Disable gradients for EMA teacher (it's updated via EMA, not backprop)
        for param in teacher_ema.parameters():
            param.requires_grad = False
        return teacher_ema
    
    def _get_current_teacher_ema_decay(self):
        if hasattr(self.teacher, 'has_active_fusion'):
            active = self.teacher.has_active_fusion(self.teacher_fusion_activation_threshold)
        else:
            active = True
        if (not active) and self.teacher_ema_decay_warm is not None:
            return self.teacher_ema_decay_warm
        if self.teacher_ema_decay_warm is not None:
            switch_epoch = self.teacher_ema_decay_switch_epoch
            if switch_epoch is None:
                switch_epoch = self.warmup_epochs
            if self.current_epoch < switch_epoch:
                return self.teacher_ema_decay_warm
        return self.teacher_ema_decay
    
    def _update_teacher_ema(self):
        """
        Update EMA teacher via exponential moving average (Bug 6 Fix)
        
        EMA update: θ_ema = decay * θ_ema + (1 - decay) * θ
        This provides stable teacher updates without gradient noise.
        """
        with torch.no_grad():
            decay = self._get_current_teacher_ema_decay()
            # Update EMA teacher parameters
            for ema_param, param in zip(self.teacher_ema.parameters(), self.teacher.parameters()):
                ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)

    def _update_teacher_fusion_scale(self):
        """
        Gradually increase fusion residual gain so CATN actually injects student signals.
        """
        if not hasattr(self.teacher, 'set_fusion_residual_scale'):
            return
        ramp_epochs = max(1, self.teacher_fusion_ramp_epochs)
        progress = min(1.0, max(0.0, (self.current_epoch + 1) / ramp_epochs))
        target_scale = self.teacher_fusion_scale_min + (1.0 - self.teacher_fusion_scale_min) * progress
        for model in [self.teacher, self.teacher_ema, self.teacher_swa]:
            if model is not None and hasattr(model, 'set_fusion_residual_scale'):
                model.set_fusion_residual_scale(target_scale)
    
    def _init_judge(self):
        """Initialize Dual-Scoring Judge (GPU-accelerated, SSL-stable)"""
        # CRITICAL: Judge now handles logits internally (applies sigmoid)
        # Can disable contour regularity for early training stability
        use_contour = getattr(self.config, 'judge_use_contour', True)  # Default: enabled
        judge = DualScoringJudge(
            boundary_weight=self.config.boundary_weight,
            contour_weight=self.config.contour_weight,
            use_contour=use_contour  # Can disable for early training stability
        )
        # Set device for judge (it uses global DEVICE but we can override)
        judge.device = self.device
        return judge
    
    def _init_optimizers(self):
        """Initialize optimizers for each student and teacher"""
        optimizers = {}
        schedulers = {}
        
        # Optimizers for students
        for name, student in self.students.items():
            # CRITICAL: Swin-UNet (Student B) needs different hyperparameters
            # Transformers typically need lower learning rates and different weight decay
            if name == 'B':
                # Use lower LR for Swin-UNet (transformer-based models are more sensitive)
                # Also use lower weight decay to allow the encoder to adapt better
                lr_swin = getattr(self.config, 'swin_learning_rate', None)
                if lr_swin is None:
                    lr_swin = self.config.learning_rate * 0.5  # 50% of base LR
                wd_swin = getattr(self.config, 'swin_weight_decay', None)
                if wd_swin is None:
                    wd_swin = self.config.weight_decay * 0.5  # 50% of base WD
                optimizers[name] = optim.Adam(
                    student.parameters(),
                    lr=lr_swin,
                    weight_decay=wd_swin
                )
                print(f"Student B (Swin-UNet): Using LR={lr_swin:.6f}, WD={wd_swin:.6f} (different from other students)")
            else:
                optimizers[name] = optim.Adam(
                    student.parameters(),
                    lr=self.config.learning_rate,
                    weight_decay=self.config.weight_decay
                )
            
            # Add learning rate scheduler (Cosine Annealing)
            base_lr = optimizers[name].param_groups[0]['lr']
            schedulers[name] = optim.lr_scheduler.CosineAnnealingLR(
                optimizers[name],
                T_max=self.config.num_epochs,
                eta_min=base_lr * 0.01  # Minimum LR is 1% of initial
            )
        
        # Optimizer for teacher (pseudo-label based learning)
        # CRITICAL: Use lower LR for teacher (KD is more stable with lower LR)
        teacher_lr = getattr(self.config, 'teacher_learning_rate', None)
        if teacher_lr is None:
            teacher_lr = self.config.learning_rate * 0.5
        optimizers['teacher'] = optim.Adam(
            self.teacher.parameters(),  # This now works correctly with fixed TeacherModel
            lr=teacher_lr,
            weight_decay=self.config.weight_decay
        )
        
        # DEBUG: Verify teacher optimizer contains parameters (E - Optimizer Check)
        # CRITICAL FIX: Only print in debug mode to prevent memory fragmentation
        # Note: This is called during initialization, so we check config directly
        debug_mode = getattr(self.config, 'debug_mode', False) if hasattr(self, 'config') else False
        if debug_mode:
            teacher_optimizer_param_count = len(optimizers['teacher'].param_groups[0]['params'])
            teacher_total_params = sum(1 for _ in self.teacher.parameters())
            print(f"[DEBUG] Teacher optimizer initialized: {teacher_optimizer_param_count} param groups, {teacher_total_params} total parameters")
            if teacher_optimizer_param_count == 0:
                print("⚠️  WARNING: Teacher optimizer has no parameters! Teacher will not update!")
        
        if teacher_lr != self.config.learning_rate:
            print(f"Teacher: Using LR={teacher_lr:.6f} (50% of base LR for KD stability)")
        schedulers['teacher'] = optim.lr_scheduler.CosineAnnealingLR(
            optimizers['teacher'],
            T_max=self.config.num_epochs,
            eta_min=self.config.learning_rate * 0.01
        )
        
        self.schedulers = schedulers
        return optimizers
    
    def _init_dataloaders(self):
        """Initialize data loaders"""
        use_all_for_training = getattr(self.config, 'use_all_for_training', False)
        return get_dataloaders(
            labeled_image_dir=self.config.labeled_image_dir,
            labeled_mask_dir=self.config.labeled_mask_dir,
            unlabeled_image_dir=self.config.unlabeled_image_dir,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            img_size=self.config.img_size,
            train_split=self.config.train_split,
            use_all_for_training=use_all_for_training
        )
    
    def train_epoch(self):
        """Train for one epoch"""
        # Set models to training mode
        for student in self.students.values():
            student.train()
        self.teacher.train()
        self._update_teacher_fusion_scale()
        
        student_updates_skipped = self.teacher_pretrain_only or (
            self.freeze_students_during_warmup and self.current_epoch < self.warmup_epochs
        )
        target_teacher_lr = self.teacher_default_lr
        if self.teacher_warmup_lr and self.current_epoch < self.warmup_epochs:
            target_teacher_lr = self.teacher_warmup_lr
        for group in self.optimizers['teacher'].param_groups:
            group['lr'] = target_teacher_lr
        
        total_loss = 0.0
        total_sup_loss = 0.0
        total_cons_loss = 0.0
        total_teacher_loss = 0.0
        total_quality_scores = []
        best_quality_scores = []
        
        # Create iterator for unlabeled data
        unlabeled_iter = iter(self.unlabeled_loader) if self.unlabeled_loader else None
        if self.teacher_pretrain_only:
            unlabeled_iter = None
        optimizer_step_flags = {name: False for name in self.optimizers.keys()}
        warned_no_unlabeled = False
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (labeled_images, labeled_masks) in enumerate(pbar):
            # Cache clearing moved to end of batch (reduces overhead)
            labeled_images = labeled_images.to(self.device)
            labeled_masks = labeled_masks.to(self.device)
            
            # ========== SUPERVISED BRANCH ==========
            # Apply view-specific augmentations for each student/teacher
            student_labeled_views = {}
            for name in self.students.keys():
                student_labeled_views[name] = self._apply_student_view(labeled_images, name)
            teacher_view_strength = 'weak' if self.teacher_pretrain_only else 'strong'
            teacher_labeled_view_strong = self._apply_teacher_view(labeled_images, strength=teacher_view_strength)
            # Forward pass on labeled data
            student_preds_labeled = {}
            student_feats_labeled = {}
            for name, student in self.students.items():
                enable_grad = not (student_updates_skipped or name in self.frozen_students)
                # Swin-UNet (Student B) is slow on CPU, show progress
                if name == 'B' and self.device.type == 'cpu':
                    pbar.set_postfix({'status': f'Processing Student {name} (this may take a while on CPU)...'})
                with torch.set_grad_enabled(enable_grad):
                    student_preds_labeled[name] = student(student_labeled_views[name])
            student_feats_labeled[name] = self._extract_student_feature(student)

        if not self.feature_stream_validated and unlabeled_iter is None:
            self._validate_student_features(student_feats_labeled, tag='labeled')
            
            # Debug: Check prediction statistics (only on first batch of first epoch)
            # Removed to prevent blocking - can be re-enabled if needed for debugging
            # if batch_idx == 0 and self.current_epoch == 0:
            #     for name, pred in student_preds_labeled.items():
            #         pred_flat = pred.detach().cpu().flatten()
            #         pred_stats['min'].append(pred_flat.min().item())
            #         pred_stats['max'].append(pred_flat.max().item())
            #         pred_stats['mean'].append(pred_flat.mean().item())
            #         non_zero = (pred_flat > 0.1).sum().item()  # Threshold at 0.1
            #         pred_stats['non_zero_ratio'].append(non_zero / pred_flat.numel())
            #     print(f"\n[DEBUG] Initial Predictions - Student A: min={pred_stats['min'][0]:.4f}, max={pred_stats['max'][0]:.4f}, mean={pred_stats['mean'][0]:.4f}, non_zero_ratio={pred_stats['non_zero_ratio'][0]:.4f}")
            #     # Check ground truth statistics
            #     mask_flat = labeled_masks.detach().cpu().flatten()
            #     print(f"[DEBUG] Ground Truth - min={mask_flat.min().item():.4f}, max={mask_flat.max().item():.4f}, mean={mask_flat.mean().item():.4f}, non_zero_ratio={(mask_flat > 0.5).sum().item() / mask_flat.numel():.4f}")
            
            # Supervised loss for all students (compute but don't backprop yet)
            sup_losses = {}
            for name, pred in student_preds_labeled.items():
                sup_losses[name] = self.supervised_loss(pred, labeled_masks)
            
            # ========== COMPETITIVE SSL BRANCH ==========
            cons_losses_by_student = {name: torch.tensor(0.0, device=self.device) for name in self.students.keys()}
            teacher_consistency_factors = self._compute_teacher_consistency_factors()
            teacher_consistency_factors_for_batch = teacher_consistency_factors.copy()
            teacher_recon_loss = torch.tensor(0.0, device=self.device)
            teacher_view_consistency_loss = torch.tensor(0.0, device=self.device)
            skip_pl_learning = (self.current_epoch < self.warmup_epochs)

            unlabeled_result, unlabeled_iter, warned_no_unlabeled = self._process_unlabeled_batch(
                unlabeled_iter,
                batch_idx,
                pbar,
                warned_no_unlabeled,
                skip_pl_learning
            )
            total_quality_scores.extend(unlabeled_result.quality_logs[0])
            best_quality_scores.extend(unlabeled_result.quality_logs[1])
            teacher_pl_loss = unlabeled_result.teacher_pl_loss
            current_pl_weight = unlabeled_result.current_pl_weight
            loser_preds_by_student = unlabeled_result.loser_preds_by_student
            
            # ========== TEACHER SUPERVISED LOSS (ALWAYS COMPUTED) ==========
            # CRITICAL FIX: Teacher MUST ALWAYS learn from labeled data, regardless of unlabeled data
            # This was previously inside the unlabeled data block, causing teacher to never update!
            # Teacher supervised loss (on labeled data) - CRITICAL: NO no_grad()!
            # Teacher MUST learn from labeled data via backpropagation
            # CRITICAL: Teacher outputs logits, supervised_loss now handles logits internally
            # CRITICAL: Ensure teacher is in train mode and no_grad() is NOT used here
            teacher_labeled_features = self._build_feature_list(student_feats_labeled)
            teacher_outputs_main = self.teacher(
                teacher_labeled_view_strong,
                teacher_labeled_features,
                return_dict=True,
                return_recon=(self.teacher_recon_weight > 0)
            )
            teacher_pred_labeled_logits = teacher_outputs_main['logits']
            teacher_sup_loss = self.supervised_loss(teacher_pred_labeled_logits, labeled_masks)
            if self.teacher_recon_weight > 0 and 'recon' in teacher_outputs_main:
                recon_mask = self._sample_patch_mask(
                    labeled_images,
                    self.teacher_recon_patch_size,
                    self.teacher_recon_mask_ratio
                )
                teacher_recon_loss = self._compute_reconstruction_loss(
                    teacher_outputs_main['recon'],
                    labeled_images,
                    recon_mask
                )
            if self.current_epoch >= self.teacher_view_consistency_start:
                teacher_labeled_view_weak = self._apply_teacher_view(labeled_images, strength='weak')
                teacher_outputs_weak = self.teacher(
                    teacher_labeled_view_weak,
                    teacher_labeled_features,
                    return_dict=True
                )
                logits_main = teacher_pred_labeled_logits
                logits_weak = teacher_outputs_weak['logits']
                if self.logit_clamp_value and self.logit_clamp_value > 0:
                    clamp_val = self.logit_clamp_value
                    logits_main = logits_main.clamp(-clamp_val, clamp_val)
                    logits_weak = logits_weak.clamp(-clamp_val, clamp_val)
                teacher_view_consistency_loss = teacher_view_consistency_loss + \
                    self._compute_view_consistency_loss(
                        logits_main,
                        logits_weak
                    )

            teacher_view_consistency_loss = teacher_view_consistency_loss + unlabeled_result.teacher_view_consistency_loss
            
            kd_gate = 1.0
            effective_pl_weight = current_pl_weight
            if current_pl_weight > 0:
                kd_gate = self._compute_teacher_kd_gate()
                effective_pl_weight = current_pl_weight * kd_gate
            recon_term = self.teacher_recon_weight * teacher_recon_loss
            view_cons_term = self.teacher_view_consistency_weight * teacher_view_consistency_loss
            
            # DEBUG: Log teacher losses (B - Teacher Loss Logging)
            # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
            if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1):
                batch_avg_quality, batch_median_quality, batch_std_quality = unlabeled_result.quality_stats
                if batch_avg_quality > 0:
                    avg_quality_str = (f"avg={batch_avg_quality:.4f} "
                                       f"med={batch_median_quality:.4f} "
                                       f"std={batch_std_quality:.4f}")
                else:
                    avg_quality_str = "no unlabeled"
                sup_contribution = self.teacher_sup_weight * teacher_sup_loss.item()
                kd_contribution = effective_pl_weight * teacher_pl_loss.item()
                recon_contribution = recon_term.item()
                view_contribution = view_cons_term.item()
                total_contribution = sup_contribution + kd_contribution + recon_contribution + view_contribution
                def pct(val):
                    return (val / total_contribution * 100) if total_contribution > 0 else 0.0
                self.safe_debug_print(
                    f"[DEBUG] Teacher Losses - sup={teacher_sup_loss.item():.6f}, "
                    f"kd={teacher_pl_loss.item():.6f} (w={effective_pl_weight:.4f}, gate={kd_gate:.2f}), "
                    f"recon={teacher_recon_loss.item():.6f}, "
                    f"view_cons={teacher_view_consistency_loss.item():.6f}, "
                    f"avg_quality={avg_quality_str}"
                )
                self.safe_debug_print(
                    f"[DEBUG] Teacher Loss Contributions - Sup: {pct(sup_contribution):.1f}% ({sup_contribution:.4f}), "
                    f"KD: {pct(kd_contribution):.1f}% ({kd_contribution:.4f}), "
                    f"Recon: {pct(recon_contribution):.1f}% ({recon_contribution:.4f}), "
                    f"View: {pct(view_contribution):.1f}% ({view_contribution:.4f})"
                )
                self.safe_debug_print(
                    f"[DEBUG] Teacher Supervised Loss - loss={teacher_sup_loss.item():.6f}, "
                    f"pred_range=[{teacher_pred_labeled_logits.min().item():.3f}, {teacher_pred_labeled_logits.max().item():.3f}]"
                )
            
            # Clear intermediate tensors to free memory
            if self.device.type == 'cuda':
                del teacher_pred_labeled_logits
                torch.cuda.empty_cache()
            
            # Store teacher loss for later update (after students update)
            # This prevents teacher from learning from immature student predictions
            # CRITICAL: Teacher ALWAYS has supervised loss, even if no pseudo-label loss
            teacher_total_loss = (
                self.teacher_sup_weight * teacher_sup_loss +
                effective_pl_weight * teacher_pl_loss +
                recon_term +
                view_cons_term
            )
            teacher_total_loss_value = float(teacher_total_loss.item())
            self.last_teacher_aux_losses = {
                'recon': float(teacher_recon_loss.item()) if torch.is_tensor(teacher_recon_loss) else 0.0,
                'view': float(teacher_view_consistency_loss.item()) if torch.is_tensor(teacher_view_consistency_loss) else 0.0,
                'kd_gate': float(kd_gate),
                'kd_weight': float(effective_pl_weight)
            }
            
            # Store teacher update components for later (after student updates)
            # CRITICAL FIX: Always set teacher_update_pending so teacher learns from labeled data
            teacher_update_pending = {
                'loss': teacher_total_loss,
                'optimizer': self.optimizers['teacher'],
                'loss_value': teacher_total_loss_value
            }
            
            # ========== COMPUTE CONSISTENCY LOSSES FOR STUDENTS ==========
            # This happens if there were high-quality unlabeled samples and loser students
            # loser_preds_by_student is initialized above (line 402) so it's always accessible
            if unlabeled_iter is not None and not (self.device.type == 'cpu' and self.skip_unlabeled_on_cpu):
                # Check if we processed unlabeled data and had high-quality samples
                # loser_preds_by_student should be populated if use_mask.sum() > 0 was true
                if any(len(loser_preds_by_student[name]) > 0 for name in ['A', 'B', 'C']):
                    cons_activation_count = {'A': 0, 'B': 0, 'C': 0}
                    per_student_base_loss = {'A': 0.0, 'B': 0.0, 'C': 0.0}
                    all_quality_values = [
                        entry[2]
                        for name in ['A', 'B', 'C']
                        for entry in loser_preds_by_student[name]
                    ]
                    if all_quality_values:
                        q_tensor = torch.tensor(all_quality_values, device=self.device, dtype=torch.float32)
                        q_min = q_tensor.min().item()
                        q_max = q_tensor.max().item()
                    else:
                        q_min, q_max = 0.0, 1.0
                    
                    def normalize_quality(value):
                        if (q_max - q_min) > 1e-6:
                            return max(self.consistency_quality_min, (value - q_min) / (q_max - q_min))
                        return max(self.consistency_quality_min, value)
                    
                    consistency_ramp = min(1.0, self.current_epoch / max(1.0, float(self.consistency_ramp_epochs)))
                    for name in ['A', 'B', 'C']:
                        entries = loser_preds_by_student[name]
                        if entries:
                            per_sample_losses = []
                            for student_prob, teacher_prob, sample_quality_raw, is_winner, student_factor in entries:
                                per_pixel = (teacher_prob - student_prob).pow(2)
                                per_sample = per_pixel.view(per_pixel.size(0), -1).mean(dim=1)
                                quality_norm = torch.tensor(
                                    normalize_quality(sample_quality_raw),
                                    device=self.device,
                                    dtype=per_sample.dtype
                                )
                                if self.consistency_fg_scale_power > 0:
                                    fg_mask = (teacher_prob > 0.5).float()
                                    fg_ratio = fg_mask.view(fg_mask.size(0), -1).mean(dim=1)
                                    fg_scale = (1.0 / (fg_ratio + 1e-6)).clamp(min=1.0)
                                    fg_scale = fg_scale.pow(self.consistency_fg_scale_power)
                                    fg_scale = fg_scale.clamp(max=self.consistency_fg_scale_max)
                                else:
                                    fg_scale = torch.ones_like(per_sample)
                                student_factor_tensor = torch.tensor(
                                    student_factor,
                                    device=self.device,
                                    dtype=per_sample.dtype
                                )
                                weighted_sample = per_sample * quality_norm * fg_scale * student_factor_tensor
                                per_sample_losses.append(weighted_sample)
                            losses = torch.cat(per_sample_losses)
                            avg_loss = losses.mean()
                            phi_k = max(
                                self.consistency_min_factor,
                                teacher_consistency_factors_for_batch.get(name, self.consistency_min_factor)
                            )
                            total_weight = self.consistency_alpha * consistency_ramp * phi_k
                            cons_losses_by_student[name] = avg_loss * total_weight
                            cons_activation_count[name] = len(entries)
                            per_student_base_loss[name] = avg_loss.item()
                        else:
                            cons_losses_by_student[name] = torch.tensor(0.0, device=self.device)
                    
                    if self.debug_mode or self.current_epoch <= 1:
                        self.safe_debug_print(
                            f"[DEBUG] Consistency Activation - ramp={consistency_ramp:.3f}, "
                            f"factors={teacher_consistency_factors_for_batch}"
                        )
                        self.safe_debug_print(
                            f"         Samples -> A:{cons_activation_count['A']}, "
                            f"B:{cons_activation_count['B']}, C:{cons_activation_count['C']}"
                        )
                        self.safe_debug_print(
                            f"         Base losses -> "
                            f"A:{per_student_base_loss['A']:.5f} "
                            f"B:{per_student_base_loss['B']:.5f} "
                            f"C:{per_student_base_loss['C']:.5f}"
                        )
            
            # ========== STUDENT BACKPROPAGATION (Update students first) ==========
            # For each student, combine supervised + consistency loss, then backprop
            batch_total_loss = 0.0
            batch_sup_loss = 0.0
            batch_cons_loss = 0.0
            
            # CRITICAL: teacher_update_pending is set earlier (line 722) before student updates
            # DO NOT initialize it to None here, as that would overwrite the value!
            # teacher_update_pending is already set with teacher loss and optimizer
            
            if student_updates_skipped:
                for name in self.students.keys():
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
                    # Show progress for slow operations (especially Swin-UNet on CPU)
                    if name == 'B' and self.device.type == 'cpu':
                        pbar.set_postfix({'status': f'Updating Student {name} (Swin-UNet on CPU)...'})
                        pbar.refresh()
                    
                    optimizer = self.optimizers[name]
                    optimizer.zero_grad()
                    
                    # Get supervised loss for this student
                    loss_sup = sup_losses[name]
                    
                    # Get consistency loss for this student (only if it was a loser)
                    loss_cons = cons_losses_by_student[name]
                    
                    # Total loss for this student = supervised + consistency
                    total_student_loss = loss_sup + loss_cons
                    
                    # Backpropagate combined loss
                    total_student_loss.backward()
                    
                    # Update optimizer
                    optimizer.step()
                    optimizer_step_flags[name] = True
                    
                    # Accumulate metrics
                    batch_total_loss += total_student_loss.item()
                    batch_sup_loss += loss_sup.item()
                    batch_cons_loss += loss_cons.item()
            
            # ========== TEACHER BACKPROPAGATION (Update teacher AFTER students) ==========
            # Teacher learns from ensemble target AFTER students have updated
            # This prevents teacher from learning from immature student predictions
            # CRITICAL: teacher_update_pending is set at line 722 (before student updates)
            # It should ALWAYS be set, so this check should always pass
            if teacher_update_pending is not None:
                teacher_optimizer = teacher_update_pending['optimizer']
                
                # DEBUG: Check teacher parameters before update (A - Parameter Change Check)
                # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                param_mean_before = None
                if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1):
                    param_mean_before = float(torch.mean(torch.stack([p.data.mean() for p in self.teacher.parameters()])))
                    self.safe_debug_print(f"[DEBUG] Teacher param mean BEFORE update: {param_mean_before:.6f}")
                
                teacher_optimizer.zero_grad()
                teacher_update_pending['loss'].backward()
                max_norm = getattr(self.config, 'teacher_max_grad_norm', 1.0)
                pre_clip_norm = torch.nn.utils.clip_grad_norm_(self.teacher.parameters(), max_norm)
                with torch.no_grad():
                    post_clip_norm = torch.sqrt(sum(
                        (p.grad.detach().norm() ** 2) for p in self.teacher.parameters() if p.grad is not None
                    )).item() if any(p.grad is not None for p in self.teacher.parameters()) else 0.0
                self.last_teacher_grad_norm = (float(pre_clip_norm.item() if isinstance(pre_clip_norm, torch.Tensor) else pre_clip_norm),
                                               post_clip_norm)
                
                # DEBUG: Check teacher gradients after backward (E - Gradient Check)
                # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1):
                    grads = [p.grad.norm().item() if p.grad is not None else 0.0 
                            for p in self.teacher.parameters() if p.requires_grad]
                    grad_mean = np.mean(grads) if grads else 0.0
                    grad_max = max(grads) if grads else 0.0
                    self.safe_debug_print(f"[DEBUG] Teacher grad norms - mean={grad_mean:.6f}, max={grad_max:.6f}, "
                          f"non_zero_grads={sum(1 for g in grads if g > 1e-6)}/{len(grads)}")
                    if grad_mean < 1e-6:
                        self.safe_debug_print(f"  ⚠️  WARNING: Teacher gradients are near zero! Teacher may not be updating!")
                
                extra_steps = 1
                if self.current_epoch < self.teacher_extra_steps_epochs:
                    extra_steps = max(1, self.teacher_extra_steps)
                for _ in range(extra_steps):
                    teacher_optimizer.step()
                    optimizer_step_flags['teacher'] = True
                    # CRITICAL FIX (Bug 6): Update EMA teacher after gradient update
                    # EMA teacher provides stable predictions for consistency learning
                    self._update_teacher_ema()
                teacher_loss_scalar = teacher_update_pending.get('loss_value', 0.0)
                batch_total_loss += teacher_loss_scalar
                total_teacher_loss += teacher_loss_scalar
                
                # DEBUG: Check teacher parameters after update (A - Parameter Change Check)
                # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1) and param_mean_before is not None:
                    param_mean_after = float(torch.mean(torch.stack([p.data.mean() for p in self.teacher.parameters()])))
                    param_change = abs(param_mean_after - param_mean_before)
                    self.safe_debug_print(f"[DEBUG] Teacher param mean AFTER update: {param_mean_after:.6f}, "
                          f"change={param_change:.8f}")
                    if param_change < 1e-8:
                        self.safe_debug_print(f"  ⚠️  WARNING: Teacher parameters did not change! Teacher is not updating!")
                
                teacher_update_pending = None  # Clear after use
            else:
                # CRITICAL: This should NEVER happen - teacher_update_pending should always be set
                # If this warning appears, there's a bug in the code flow
                if batch_idx == 0:
                    print(f"⚠️  CRITICAL ERROR: teacher_update_pending is None! Teacher will not update this batch!")
                    print(f"   This indicates a bug - teacher_update_pending should be set at line 722")
            
            # Clear cache more frequently to prevent OOM
            if self.device.type == 'cuda':
                # Clear cache every batch to prevent memory accumulation
                torch.cuda.empty_cache()
                
                # Also clear every 5 batches for extra safety
                if batch_idx % 5 == 0:
                    torch.cuda.synchronize()  # Ensure all operations complete
                    torch.cuda.empty_cache()
            
            # Average metrics across students
            num_students = len(self.students)
            total_loss += batch_total_loss / num_students
            total_sup_loss += batch_sup_loss / num_students
            total_cons_loss += batch_cons_loss / num_students
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{total_loss / (batch_idx + 1):.4f}',
                'sup': f'{total_sup_loss / (batch_idx + 1):.4f}',
                'cons': f'{total_cons_loss / (batch_idx + 1):.4f}'
            })
        
        # Average losses
        avg_loss = total_loss / len(self.train_loader)
        avg_sup_loss = total_sup_loss / len(self.train_loader)
        avg_cons_loss = total_cons_loss / len(self.train_loader)
        
        # Average quality scores
        avg_quality = np.mean(total_quality_scores) if total_quality_scores else 0.0
        avg_best_quality = np.mean(best_quality_scores) if best_quality_scores else 0.0
        
        avg_teacher_loss = total_teacher_loss / len(self.train_loader)
        return avg_loss, avg_sup_loss, avg_cons_loss, avg_teacher_loss, avg_quality, avg_best_quality, optimizer_step_flags
    
    def _sharpen_predictions(self, pred, temperature=0.2):
        """
        DEPRECATED (Bug 4 Fix): This function is no longer used.
        
        Previous behavior: Sharpened predictions before ensemble, then temperature scaled again in KD loss.
        This caused double sharpening, pushing predictions to 0/1, vanishing gradients, teacher never improves.
        
        Current behavior: Ensemble uses unsharpened predictions, temperature scaling applied once in KD loss.
        This provides proper gradients without double sharpening.
        
        Args:
            pred: Prediction tensor (B, 1, H, W) with values in [0, 1]
            temperature: Sharpening temperature (lower = sharper)
        
        Returns:
            Sharpened prediction tensor
        """
        # Clamp to avoid numerical issues
        pred = pred.clamp(1e-6, 1 - 1e-6)
        # Sharpen: p_sh = p^(1/T)
        pred_sh = pred ** (1.0 / temperature)
        # Renormalize for binary maps
        pred_sh = pred_sh / (pred_sh + (1 - pred_sh))
        return pred_sh
    
    def _get_teacher_pl_weight(self, avg_quality=0.0):
        """
        Epoch-based KD ramp: start small, smoothly increase toward max weight.
        """
        # Base ramp-up over epochs
        if self.current_epoch < self.teacher_pl_ramp_epochs:
            epoch_ramp_factor = self.current_epoch / self.teacher_pl_ramp_epochs
            base_weight = self.teacher_pl_weight + (self.teacher_pl_weight_max - self.teacher_pl_weight) * epoch_ramp_factor
        else:
            base_weight = self.teacher_pl_weight_max
        return base_weight
    
    def _get_consistency_weight(self, student_name=None):
        """
        Get current consistency loss weight with slow ramp-up to prevent early collapse.
        
        Strategy:
        - First 20 epochs: Ramp from 0.0 → 0.3 (very slow, prevents collapse)
        - Epochs 20-30: Ramp from 0.3 → max_weight (gradual increase)
        - After 30 epochs: Use max_weight
        
        For Swin-UNet (Student B): Use longer ramp to give it more time to learn.
        
        Args:
            student_name: Name of the student ('A', 'B', 'C') to get weight for
        """
        # Swin-UNet needs longer ramp-up period
        if student_name == 'B':
            early_ramp = self.swin_cons_early_ramp_epochs
            full_ramp = self.swin_cons_ramp_epochs
        else:
            early_ramp = self.cons_early_ramp_epochs
            full_ramp = self.cons_ramp_epochs
        
        if self.current_epoch < early_ramp:
            # Very slow ramp-up in early epochs: 0.0 → 0.3
            ramp_factor = self.current_epoch / early_ramp
            return self.cons_weight_early_max * ramp_factor
        elif self.current_epoch < full_ramp:
            # Gradual increase from 0.3 → max_weight
            early_weight = self.cons_weight_early_max
            remaining_epochs = full_ramp - early_ramp
            progress = (self.current_epoch - early_ramp) / remaining_epochs
            return early_weight + (self.cons_weight_max - early_weight) * progress
        else:
            return self.cons_weight_max

    def _apply_view_transform(self, images, cfg):
        if cfg is None or len(cfg) == 0:
            return images
        out = images
        b = out.shape[0]
        device = out.device
        if cfg.get('brightness', 0) > 0:
            factors = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * cfg['brightness']
            out = out * factors
        if cfg.get('contrast', 0) > 0:
            means = out.mean(dim=[2, 3], keepdim=True)
            factors = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * cfg['contrast']
            out = (out - means) * factors + means
        if cfg.get('color_shift', 0) > 0:
            shifts = (torch.rand(b, out.shape[1], 1, 1, device=device) * 2 - 1) * cfg['color_shift']
            out = out + shifts
        if cfg.get('noise', 0) > 0:
            out = out + torch.randn_like(out) * cfg['noise']
        if cfg.get('dropout', 0) > 0:
            mask = (torch.rand_like(out) > cfg['dropout']).float()
            out = out * mask
        blur_prob = cfg.get('blur_prob', 0)
        if blur_prob > 0 and torch.rand(1).item() < blur_prob:
            out = F.avg_pool2d(out, kernel_size=3, stride=1, padding=1)
        if cfg.get('gaussian_blur_prob', 0) > 0 and torch.rand(1).item() < cfg['gaussian_blur_prob']:
            kernel = int(cfg.get('gaussian_blur_kernel', 5))
            kernel = kernel if kernel % 2 == 1 else kernel + 1
            out = F.avg_pool2d(out, kernel_size=kernel, stride=1, padding=kernel // 2)
        gamma_range = cfg.get('rand_gamma', None)
        if gamma_range:
            gamma = float(torch.empty(1, device=device).uniform_(gamma_range[0], gamma_range[1]))
            out = torch.clamp(out, 1e-6, 1.0) ** gamma
        cutout_prob = cfg.get('cutout_prob', 0)
        if cutout_prob > 0 and torch.rand(1).item() < cutout_prob:
            h, w = out.shape[2:]
            max_frac = cfg.get('cutout_max_fraction', 0.25)
            cut_h = max(1, int(h * torch.rand(1).item() * max_frac))
            cut_w = max(1, int(w * torch.rand(1).item() * max_frac))
            y0 = torch.randint(0, max(1, h - cut_h + 1), (1,)).item()
            x0 = torch.randint(0, max(1, w - cut_w + 1), (1,)).item()
            out[:, :, y0:y0 + cut_h, x0:x0 + cut_w] = 0.0
        grid_prob = cfg.get('gridmask_prob', 0)
        if grid_prob > 0 and torch.rand(1).item() < grid_prob:
            tile = max(4, int(cfg.get('gridmask_tile', 32)))
            ratio = float(cfg.get('gridmask_ratio', 0.4))
            cut = max(1, int(tile * ratio))
            mask = torch.ones_like(out)
            offset_y = torch.randint(0, tile, (1,)).item()
            offset_x = torch.randint(0, tile, (1,)).item()
            for y in range(offset_y, out.shape[2], tile):
                for x in range(offset_x, out.shape[3], tile):
                    mask[:, :, y:y + cut, x:x + cut] = 0.0
            out = out * mask
        return torch.clamp(out, 0.0, 1.0)

    def _apply_student_view(self, images, student_name):
        cfg = self.student_view_configs.get(student_name)
        return self._apply_view_transform(images, cfg)

    def _apply_teacher_view(self, images, strength='strong'):
        if self.current_epoch < getattr(self, 'warmup_epochs', 0):
            cfg = self.teacher_view_configs.get('weak', {})
        elif strength == 'weak':
            cfg = self.teacher_view_configs.get('weak', {})
        elif self.current_epoch < self.teacher_aug_ramp_epochs:
            cfg = self.teacher_view_configs.get('weak', {})
        else:
            cfg = self.teacher_view_configs.get('strong', self.teacher_view_configs.get('weak', {}))
        return self._apply_view_transform(images, cfg)
    
    def _extract_student_feature(self, student):
        feat = getattr(student, 'last_decoder_features', None)
        if feat is None:
            return None
        return feat.detach()
    
    def _build_feature_list(self, feature_dict, mask=None):
        feature_list = []
        names = ['A', 'B', 'C']
        if hasattr(self, 'teacher'):
            self.teacher.feature_name_order = names
        for name in names:
            feat = feature_dict.get(name)
            if feat is None:
                feature_list.append(None)
            else:
                if mask is not None:
                    feature_list.append(feat[mask])
                else:
                    feature_list.append(feat)
        return feature_list

    def _next_unlabeled_batch(self, unlabeled_iter):
        """
        Fetch the next batch from the unlabeled loader, automatically cycling when the iterator
        is exhausted so we never silently skip unlabeled updates.
        """
        if self.teacher_pretrain_only or self.unlabeled_loader is None:
            return None, unlabeled_iter
        if unlabeled_iter is None:
            unlabeled_iter = iter(self.unlabeled_loader)
        try:
            batch = next(unlabeled_iter)
            return batch, unlabeled_iter
        except StopIteration:
            unlabeled_iter = iter(self.unlabeled_loader)
            try:
                batch = next(unlabeled_iter)
                return batch, unlabeled_iter
            except StopIteration:
                # Loader truly empty
                return None, None

    def _empty_unlabeled_result(self):
        zero = torch.tensor(0.0, device=self.device)
        loser_dict = {name: [] for name in self.students.keys()}
        return UnlabeledBatchResult(
            has_data=False,
            teacher_pl_loss=zero,
            current_pl_weight=0.0,
            teacher_view_consistency_loss=zero,
            loser_preds_by_student=loser_dict,
            teacher_unlabeled_view_filtered=None,
            teacher_unlabeled_view_weak_filtered=None,
            teacher_student_feats_filtered=None,
            teacher_pred_consistency=None,
            quality_weights_filtered=None,
            raw_quality_scores=None,
            quality_logs=([], []),
            quality_stats=(0.0, 0.0, 0.0)
        )

    def _process_unlabeled_batch(
        self,
        unlabeled_iter,
        batch_idx,
        pbar,
        warned_no_unlabeled,
        skip_pl_learning
    ):
        result = self._empty_unlabeled_result()
        if unlabeled_iter is None or (self.device.type == 'cpu' and self.skip_unlabeled_on_cpu):
            return result, unlabeled_iter, warned_no_unlabeled

        unlabeled_batch, unlabeled_iter = self._next_unlabeled_batch(unlabeled_iter)
        if unlabeled_batch is None:
            if not warned_no_unlabeled:
                self.safe_debug_print("⚠️  WARNING: Unlabeled loader returned no batches. Falling back to supervised-only updates.")
            return result, unlabeled_iter, True

        unlabeled_images = unlabeled_batch[0] if isinstance(unlabeled_batch, tuple) else unlabeled_batch
        unlabeled_images = unlabeled_images.to(self.device)

        if self.device.type == 'cpu' and hasattr(self, 'cpu_unlabeled_batch_size') and self.cpu_unlabeled_batch_size:
            original_batch_size = unlabeled_images.shape[0]
            if original_batch_size > self.cpu_unlabeled_batch_size:
                unlabeled_images = unlabeled_images[:self.cpu_unlabeled_batch_size]
                print(f"   [CPU] Reduced unlabeled batch size from {original_batch_size} to {self.cpu_unlabeled_batch_size} for Swin-UNet")

        student_unlabeled_views = {
            name: self._apply_student_view(unlabeled_images, name)
            for name in self.students.keys()
        }
        teacher_unlabeled_view = self._apply_teacher_view(unlabeled_images, strength='strong')
        teacher_unlabeled_view_weak = None
        if self.current_epoch >= self.teacher_view_consistency_start:
            teacher_unlabeled_view_weak = self._apply_teacher_view(unlabeled_images, strength='weak')

        student_preds_unlabeled = {}
        student_feats_unlabeled = {}
        for name, student in self.students.items():
            if name == 'B' and self.device.type == 'cpu':
                pbar.set_postfix({
                    'status': f'Student B (Swin-UNet) on CPU - processing...',
                    'note': 'This is slow but necessary for ensemble distillation'
                })
                pbar.refresh()
                start_time = time.time()

            with torch.no_grad():
                student_preds_unlabeled[name] = student(student_unlabeled_views[name])
                student_feats_unlabeled[name] = self._extract_student_feature(student)

            if name == 'B' and self.device.type == 'cuda':
                torch.cuda.empty_cache()

            if name == 'B' and self.device.type == 'cpu':
                elapsed = time.time() - start_time
                pbar.set_postfix({
                    'status': f'Student B completed in {elapsed:.1f}s',
                    'note': 'Ensemble distillation requires all students'
                })
                pbar.refresh()

            if self.device.type == 'cpu':
                pbar.refresh()

        if not self.feature_stream_validated:
            self._validate_student_features(student_feats_unlabeled, tag='unlabeled')
        teacher_student_feats_unlabeled = self._build_feature_list(student_feats_unlabeled)

        predictions_list = [student_preds_unlabeled['A'], student_preds_unlabeled['B'], student_preds_unlabeled['C']]
        scores = self.judge(predictions_list, unlabeled_images)

        if self.judge_score_running_avg is None:
            self.judge_score_running_avg = scores.mean(dim=0)
        else:
            batch_avg_per_student = scores.mean(dim=0)
            self.judge_score_running_avg = (
                self.judge_smoothing_momentum * self.judge_score_running_avg +
                (1 - self.judge_smoothing_momentum) * batch_avg_per_student
            )

        scores_smooth = scores
        raw_quality_scores = scores_smooth.max(dim=1)[0]
        quality_weights = self._normalize_quality_tensor(raw_quality_scores)
        if self.current_epoch < self.quality_force_epochs:
            quality_weights = torch.ones_like(quality_weights)
        else:
            quality_weights = quality_weights.clamp(min=self.quality_weight_floor, max=1.0)

        use_mask = torch.ones_like(raw_quality_scores, dtype=torch.bool)

        total_quality_logs: List[float] = []
        best_quality_logs: List[float] = []
        batch_avg_quality = 0.0
        batch_median_quality = 0.0
        batch_std_quality = 0.0
        loser_preds_by_student = {name: [] for name in self.students.keys()}
        teacher_pl_loss = torch.tensor(0.0, device=self.device)
        current_pl_weight = 0.0
        teacher_pred_consistency = None
        teacher_unlabeled_view_filtered = None
        teacher_unlabeled_view_weak_filtered = None
        teacher_student_feats_filtered = None
        teacher_view_consistency_loss = torch.tensor(0.0, device=self.device)

        if use_mask.sum() > 0:
            unlabeled_images_filtered = unlabeled_images[use_mask]
            teacher_unlabeled_view_filtered = teacher_unlabeled_view[use_mask]
            if teacher_unlabeled_view_weak is not None:
                teacher_unlabeled_view_weak_filtered = teacher_unlabeled_view_weak[use_mask]

            teacher_student_feats_filtered = self._build_feature_list(student_feats_unlabeled, mask=use_mask)
            preds_A_filtered = student_preds_unlabeled['A'][use_mask]
            preds_B_filtered = student_preds_unlabeled['B'][use_mask]
            preds_C_filtered = student_preds_unlabeled['C'][use_mask]
            scores_filtered = scores_smooth[use_mask]
            quality_weights_filtered = quality_weights[use_mask].detach()
            raw_quality_filtered = raw_quality_scores[use_mask]
            batch_size_filtered = unlabeled_images_filtered.shape[0]

            for b in range(unlabeled_images.shape[0]):
                total_quality_logs.append(scores_smooth[b].mean().item())
                best_quality_logs.append(raw_quality_scores[b].item())
            batch_avg_quality = raw_quality_scores.mean().item()
            batch_median_quality = raw_quality_scores.median().item()
            batch_std_quality = raw_quality_scores.std(unbiased=False).item() if raw_quality_scores.numel() > 1 else 0.0

            preds_A_filtered = preds_A_filtered[:, 0:1, :, :] if preds_A_filtered.dim() == 4 and preds_A_filtered.shape[1] > 1 else preds_A_filtered.unsqueeze(1) if preds_A_filtered.dim() == 3 else preds_A_filtered
            preds_B_filtered = preds_B_filtered[:, 0:1, :, :] if preds_B_filtered.dim() == 4 and preds_B_filtered.shape[1] > 1 else preds_B_filtered.unsqueeze(1) if preds_B_filtered.dim() == 3 else preds_B_filtered
            preds_C_filtered = preds_C_filtered[:, 0:1, :, :] if preds_C_filtered.dim() == 4 and preds_C_filtered.shape[1] > 1 else preds_C_filtered.unsqueeze(1) if preds_C_filtered.dim() == 3 else preds_C_filtered

            preds_A_prob = torch.sigmoid(preds_A_filtered)
            preds_B_prob = torch.sigmoid(preds_B_filtered)
            preds_C_prob = torch.sigmoid(preds_C_filtered)

            weights = F.softmax(scores_filtered / self.ensemble_temp, dim=1)
            weights = weights.unsqueeze(-1).unsqueeze(-1)

            P_target = (
                weights[:, 0] * preds_A_prob +
                weights[:, 1] * preds_B_prob +
                weights[:, 2] * preds_C_prob
            ).detach()

            if not skip_pl_learning:
                teacher_pred_filtered_logits = self.teacher(
                    teacher_unlabeled_view_filtered,
                    teacher_student_feats_filtered
                )

                if P_target.dim() == 4 and P_target.shape[1] > 1:
                    P_target = P_target[:, 0:1, :, :]
                elif P_target.dim() == 3:
                    P_target = P_target.unsqueeze(1)

                if teacher_pred_filtered_logits.dim() == 4 and teacher_pred_filtered_logits.shape[1] > 1:
                    teacher_pred_filtered_logits = teacher_pred_filtered_logits[:, 0:1, :, :]
                elif teacher_pred_filtered_logits.dim() == 3:
                    teacher_pred_filtered_logits = teacher_pred_filtered_logits.unsqueeze(1)
                if self.logit_clamp_value and self.logit_clamp_value > 0:
                    clamp_val = self.logit_clamp_value
                    teacher_pred_filtered_logits = teacher_pred_filtered_logits.clamp(-clamp_val, clamp_val)

                P_target_logits = torch.logit(P_target.clamp(1e-7, 1 - 1e-7))
                teacher_pred_soft = torch.sigmoid(teacher_pred_filtered_logits / self.distillation_temp).clamp(1e-6, 1 - 1e-6)
                P_target_soft = torch.sigmoid(P_target_logits / self.distillation_temp).clamp(1e-6, 1 - 1e-6)
                diff = F.mse_loss(teacher_pred_soft, P_target_soft, reduction='none')
                diff = diff.view(diff.size(0), -1).mean(dim=1)
                teacher_pl_loss = (diff * quality_weights_filtered).mean() * (self.distillation_temp ** 2)
                current_pl_weight = self._get_teacher_pl_weight()
            else:
                quality_weights_filtered = None

            with torch.no_grad():
                teacher_pred_consistency_logits = self.teacher(
                    teacher_unlabeled_view_filtered,
                    teacher_student_feats_filtered
                )
                if self.logit_clamp_value and self.logit_clamp_value > 0:
                    clamp_val = self.logit_clamp_value
                    teacher_pred_consistency_logits = teacher_pred_consistency_logits.clamp(-clamp_val, clamp_val)
                teacher_pred_consistency = torch.sigmoid(teacher_pred_consistency_logits).clamp(1e-6, 1 - 1e-6)

            if self.current_epoch >= self.teacher_view_consistency_start and teacher_unlabeled_view_weak_filtered is not None:
                teacher_outputs_unlabeled_strong = self.teacher(
                    teacher_unlabeled_view_filtered,
                    teacher_student_feats_filtered,
                    return_dict=True
                )
                teacher_outputs_unlabeled_weak = self.teacher(
                    teacher_unlabeled_view_weak_filtered,
                    teacher_student_feats_filtered,
                    return_dict=True
                )
                logits_strong = teacher_outputs_unlabeled_strong['logits']
                logits_weak = teacher_outputs_unlabeled_weak['logits']
                if self.logit_clamp_value and self.logit_clamp_value > 0:
                    clamp_val = self.logit_clamp_value
                    logits_strong = logits_strong.clamp(-clamp_val, clamp_val)
                    logits_weak = logits_weak.clamp(-clamp_val, clamp_val)
                teacher_view_consistency_loss = self._compute_view_consistency_loss(
                    logits_strong,
                    logits_weak
                )

            student_names = ['A', 'B', 'C']
            for b in range(batch_size_filtered):
                sample_scores = scores_filtered[b]
                best_student_idx = sample_scores.argmax().item()
                teacher_pseudo_sample = teacher_pred_consistency[b:b+1].detach()

                best_score = sample_scores[best_student_idx].item()
                for idx, name in enumerate(student_names):
                    student_pred_logits = student_preds_unlabeled[name][use_mask][b:b+1]
                    student_pred_prob = torch.sigmoid(student_pred_logits).clamp(1e-6, 1 - 1e-6)
                    is_winner = (idx == best_student_idx)
                    gap = max(0.0, best_score - sample_scores[idx].item())
                    relative_gap = gap / (self.consistency_gap_margin + 1e-8) if self.consistency_gap_margin > 0 else (1.0 if gap > 0 else 0.0)
                    student_factor = float(np.clip(1.0 - relative_gap, self.consistency_min_factor, 1.0))
                    if is_winner:
                        student_factor *= self.consistency_winner_factor
                    loser_preds_by_student[name].append(
                        (student_pred_prob, teacher_pseudo_sample, raw_quality_filtered[b].item(), is_winner, student_factor)
                    )
        else:
            for b in range(unlabeled_images.shape[0]):
                total_quality_logs.append(scores_smooth[b].mean().item())
                best_quality_logs.append(raw_quality_scores[b].item())

        result = UnlabeledBatchResult(
            has_data=teacher_student_feats_filtered is not None,
            teacher_pl_loss=teacher_pl_loss,
            current_pl_weight=current_pl_weight,
            teacher_view_consistency_loss=teacher_view_consistency_loss,
            loser_preds_by_student=loser_preds_by_student,
            teacher_unlabeled_view_filtered=teacher_unlabeled_view_filtered,
            teacher_unlabeled_view_weak_filtered=teacher_unlabeled_view_weak_filtered,
            teacher_student_feats_filtered=teacher_student_feats_filtered,
            teacher_pred_consistency=teacher_pred_consistency,
            quality_weights_filtered=quality_weights_filtered,
            raw_quality_scores=raw_quality_scores,
            quality_logs=(total_quality_logs, best_quality_logs),
            quality_stats=(batch_avg_quality, batch_median_quality, batch_std_quality)
        )
        return result, unlabeled_iter, warned_no_unlabeled

    def _validate_student_features(self, feature_dict, tag=""):
        if self.feature_stream_validated:
            return
        required = ['A', 'B', 'C']
        for name in required:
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
    
    def _normalize_quality_tensor(self, quality_tensor):
        """
        Normalize per-sample quality scores to [0, 1] range within the batch and apply floor.
        """
        if quality_tensor.numel() == 0:
            return quality_tensor
        q_min = quality_tensor.min()
        q_max = quality_tensor.max()
        denom = (q_max - q_min).clamp(min=1e-6)
        normalized = (quality_tensor - q_min) / denom
        return normalized.clamp(min=self.consistency_quality_min, max=1.0)

    def _sample_patch_mask(self, images, patch_size, mask_ratio):
        if mask_ratio <= 0:
            return None
        b, _, h, w = images.shape
        device = images.device
        ps = max(1, patch_size)
        gh = max(1, h // ps)
        gw = max(1, w // ps)
        total = gh * gw
        num = max(1, int(total * mask_ratio))
        mask = torch.zeros(b, 1, h, w, device=device)
        for bi in range(b):
            idx = torch.randperm(total, device=device)[:num]
            for idv in idx:
                yy = (idv // gw) * ps
                xx = (idv % gw) * ps
                mask[bi, :, yy:yy + ps, xx:xx + ps] = 1.0
        return mask.clamp(max=1.0)

    def _compute_reconstruction_loss(self, recon, target, mask=None):
        if mask is not None:
            denom = mask.sum() * target.shape[1]
            return ((recon - target) ** 2 * mask).sum() / (denom + 1e-6)
        return F.mse_loss(recon, target)

    def _compute_view_consistency_loss(self, logits_a, logits_b):
        prob_a = torch.sigmoid(logits_a)
        prob_b = torch.sigmoid(logits_b)
        return F.mse_loss(prob_a, prob_b)

    def _compute_teacher_kd_gate(self):
        if self.current_epoch < self.teacher_kd_force_epochs:
            return 1.0
        teacher_val = self.last_val_losses.get('teacher', float('inf'))
        student_vals = [
            self.last_val_losses.get('student_a', float('inf')),
            self.last_val_losses.get('student_b', float('inf')),
            self.last_val_losses.get('student_c', float('inf'))
        ]
        best_student = min(student_vals)
        if math.isinf(teacher_val) or math.isinf(best_student):
            return 1.0
        advantage = best_student - teacher_val
        gate = torch.sigmoid(torch.tensor(
            self.teacher_kd_gate_sharpness * advantage + self.teacher_kd_gate_bias,
            device=self.device
        )).item()
        gate = max(self.teacher_kd_gate_min, min(1.0, gate))
        return gate

    def _log_teacher_diagnostics(self, epoch, val_losses):
        epoch_idx = epoch + 1
        feature_stats = getattr(self.teacher, 'last_feature_stats', {})
        if feature_stats:
            print(f"[DIAG][Epoch {epoch_idx}] Teacher fusion input stats:")
            for label, stats in feature_stats.items():
                mean, std, max_abs = stats
                print(f"  {label}: mean={mean:.4f}, std={std:.4f}, max_abs={max_abs:.4f}")
        attn_stats = getattr(self.teacher, 'last_attention_stats', [])
        if attn_stats:
            print(f"[DIAG][Epoch {epoch_idx}] Cross-attention score ranges per fusion block:")
            for idx, (smin, smax) in enumerate(attn_stats):
                print(f"  Block {idx+1}: min={smin:.3f}, max={smax:.3f}")
        grad_pre, grad_post = self.last_teacher_grad_norm
        if grad_pre is not None:
            print(f"[DIAG][Epoch {epoch_idx}] Teacher grad norm pre-clip={grad_pre:.4f}, post-clip={grad_post:.4f}")
        live_loss = val_losses.get('teacher_live')
        ema_loss = val_losses.get('teacher_ema_loss')
        swa_loss = val_losses.get('teacher_swa_loss')
        if live_loss is not None and ema_loss is not None:
            swa_str = f"{swa_loss:.4f}" if swa_loss is not None else "N/A"
            print(f"[DIAG][Epoch {epoch_idx}] Teacher val losses -> live: {live_loss:.4f}, EMA: {ema_loss:.4f}, SWA: {swa_str}")
        if self.last_teacher_logit_percentiles:
            p1, p50, p99 = self.last_teacher_logit_percentiles
            print(f"[DIAG][Epoch {epoch_idx}] Teacher logit percentiles: p1={p1:.3f}, p50={p50:.3f}, p99={p99:.3f}")
        aux = getattr(self, 'last_teacher_aux_losses', None)
        if aux:
            print(
                f"[DIAG][Epoch {epoch_idx}] Aux losses - Recon: {aux.get('recon', 0.0):.4f}, "
                f"View: {aux.get('view', 0.0):.4f}, "
                f"KD Gate: {aux.get('kd_gate', 1.0):.2f}, "
                f"KD Weight: {aux.get('kd_weight', 0.0):.4f}"
            )

    def _compute_teacher_consistency_factors(self):
        """
        Compute per-student consistency scaling based on relative student strength (soft factors).
        Winners get a reduced factor (consistency_winner_factor). Losers get a soft factor based on
        their gap to the best student, clamped to [consistency_min_factor, 1.0]. No hard zeroing.
        """
        student_losses = {
            'A': self.last_val_losses['student_a'],
            'B': self.last_val_losses['student_b'],
            'C': self.last_val_losses['student_c'],
        }
        # If we don't have validation history yet, keep all factors at 1.0
        if any(loss == float('inf') for loss in student_losses.values()):
            return {'A': 1.0, 'B': 1.0, 'C': 1.0}
        
        best_loss = min(student_losses.values())
        factors = {}
        for name, loss in student_losses.items():
            if loss <= best_loss + 1e-8:
                # Winner (best validation loss) gets reduced factor but never below min_factor
                factor = max(self.consistency_min_factor, self.consistency_winner_factor)
            else:
                gap = loss - best_loss
                if self.consistency_gap_margin > 0:
                    norm_gap = min(1.0, gap / (self.consistency_gap_margin + 1e-8))
                else:
                    norm_gap = 1.0
                factor = 1.0 - 0.5 * norm_gap
                factor = max(self.consistency_min_factor, factor)
            factors[name] = factor
        return factors

    def _get_eval_teacher_model(self):
        """
        Return the teacher model to use for evaluation/validation.
        During training we always use the EMA teacher. If SWA is enabled, we only
        expose the SWA snapshot after training when swa_eval_ready is True.
        """
        if self.swa_eval_ready and self.teacher_swa is not None:
            return self.teacher_swa
        return self.teacher_ema
    
    def validate(self):
        """Validate on validation set - returns losses and metrics for all models"""
        # Initialize metrics calculator
        metrics_calc = SegmentationMetrics()
        
        # If no validation loader, use a small subset of training data for monitoring
        if self.val_loader is None:
            # Use first batch of training data for validation (no gradient computation)
            # This gives us a rough estimate of model performance
            try:
                # Get one batch from training data
                labeled_images, labeled_masks = next(iter(self.train_loader))
                labeled_images = labeled_images.to(self.device)
                labeled_masks = labeled_masks.to(self.device)
                eval_teacher = self._get_eval_teacher_model()
                eval_teacher.eval()
                
                # Set models to eval mode
                for student in self.students.values():
                    student.eval()
                self.teacher.eval()
                
                with torch.no_grad():
                    pred_a_logits = self.students['A'](labeled_images)
                    pred_b_logits = self.students['B'](labeled_images)
                    pred_c_logits = self.students['C'](labeled_images)
                    student_feats_val = {
                        'A': self._extract_student_feature(self.students['A']),
                        'B': self._extract_student_feature(self.students['B']),
                        'C': self._extract_student_feature(self.students['C'])
                    }
                    teacher_features = self._build_feature_list(student_feats_val)
                    pred_teacher_logits = eval_teacher(labeled_images, teacher_features)
                    # Use SupervisedLoss (same as training) for consistency
                    loss_teacher = self.supervised_loss(pred_teacher_logits, labeled_masks)
                    loss_a = self.supervised_loss(pred_a_logits, labeled_masks)
                    loss_b = self.supervised_loss(pred_b_logits, labeled_masks)
                    loss_c = self.supervised_loss(pred_c_logits, labeled_masks)
                    
                    # Convert to float
                    loss_teacher = loss_teacher.item()
                    loss_a = loss_a.item()
                    loss_b = loss_b.item()
                    loss_c = loss_c.item()
                
                # Set models back to train mode
                for student in self.students.values():
                    student.train()
                self.teacher.train()
                
                return {
                    'teacher': loss_teacher,
                    'student_a': loss_a,
                    'student_b': loss_b,
                    'student_c': loss_c
                }
            except Exception as e:
                # If something goes wrong, return zeros
                return {
                    'teacher': 0.0,
                    'student_a': 0.0,
                    'student_b': 0.0,
                    'student_c': 0.0
                }
        
        # Set models to eval mode
        for student in self.students.values():
            student.eval()
        self.teacher.eval()
        eval_teacher = self._get_eval_teacher_model()
        eval_teacher.eval()
        
        # Initialize loss accumulators (using SupervisedLoss, not Dice)
        total_loss_teacher = 0.0
        total_loss_a = 0.0
        total_loss_b = 0.0
        total_loss_c = 0.0
        num_batches = 0
        total_loss_teacher_live = 0.0
        total_loss_teacher_ema = 0.0
        total_loss_teacher_swa = 0.0
        swa_batches = 0
        
        with torch.no_grad():
            for labeled_images, labeled_masks in tqdm(self.val_loader, desc="Validation"):
                labeled_images = labeled_images.to(self.device)
                labeled_masks = labeled_masks.to(self.device)
                
                # Validate each model
                pred_a = self.students['A'](labeled_images)
                pred_b = self.students['B'](labeled_images)
                pred_c = self.students['C'](labeled_images)
                student_feats_val = {
                    'A': self._extract_student_feature(self.students['A']),
                    'B': self._extract_student_feature(self.students['B']),
                    'C': self._extract_student_feature(self.students['C'])
                }
                teacher_features = self._build_feature_list(student_feats_val)
                teacher_live_logits = self.teacher(labeled_images, teacher_features)
                teacher_ema_logits = self.teacher_ema(labeled_images, teacher_features)
                teacher_swa_logits = None
                if self.swa_eval_ready and self.teacher_swa is not None:
                    teacher_swa_logits = self.teacher_swa(labeled_images, teacher_features)
                pred_teacher_logits = eval_teacher(labeled_images, teacher_features)
                pred_teacher = torch.sigmoid(pred_teacher_logits)  # Convert to [0,1] for metrics
                
                # DEBUG: Validation sample stats (F - Validation Check)
                # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                if num_batches == 0 and (self.debug_mode or self.current_epoch <= 1):  # Only print for first batch
                    self.safe_debug_print(f"\n[DEBUG] Validation Sample Stats (first batch):")
                    self.safe_debug_print(f"  Teacher pred - mean={pred_teacher.mean().item():.6f}, "
                          f"min={pred_teacher.min().item():.6f}, max={pred_teacher.max().item():.6f}")
                    self.safe_debug_print(f"  Mask - mean={labeled_masks.float().mean().item():.6f}, "
                          f"min={labeled_masks.min().item():.6f}, max={labeled_masks.max().item():.6f}, "
                          f"non_zero_ratio={(labeled_masks > 0.5).float().mean().item():.6f}")
                    # Compute teacher loss inline for comparison
                    teacher_loss_inline = self.supervised_loss(pred_teacher_logits, labeled_masks)
                    self.safe_debug_print(f"  Teacher loss (computed inline): {teacher_loss_inline.item():.6f}")
                    if labeled_masks.float().mean().item() == 0.0:
                        self.safe_debug_print(f"  ⚠️  WARNING: All masks are zero! Check dataset mask inversion.")
                
                # CRITICAL FIX: Use the SAME loss function as training (SupervisedLoss)
                # This ensures training and validation are consistent
                # Training uses: dice_weight * DiceLoss(continuous) + bce_weight * BCELoss
                # Previous validation used: 1.0 - compute_dice(binarized) - MISMATCH!
                # Now validation uses: SupervisedLoss (same as training)
                
                # All models output logits, SupervisedLoss handles sigmoid internally
                val_loss_teacher = self.supervised_loss(pred_teacher_logits, labeled_masks)
                val_loss_a = self.supervised_loss(pred_a, labeled_masks)
                val_loss_b = self.supervised_loss(pred_b, labeled_masks)
                val_loss_c = self.supervised_loss(pred_c, labeled_masks)
                val_loss_live = self.supervised_loss(teacher_live_logits, labeled_masks)
                val_loss_ema = self.supervised_loss(teacher_ema_logits, labeled_masks)
                total_loss_teacher_live += val_loss_live.item()
                total_loss_teacher_ema += val_loss_ema.item()
                if teacher_swa_logits is not None:
                    val_loss_swa = self.supervised_loss(teacher_swa_logits, labeled_masks)
                    total_loss_teacher_swa += val_loss_swa.item()
                    swa_batches += 1
                
                # Accumulate losses (they're tensors, need .item() for float)
                total_loss_teacher += val_loss_teacher.item()
                total_loss_a += val_loss_a.item()
                total_loss_b += val_loss_b.item()
                total_loss_c += val_loss_c.item()
                num_batches += 1
        
        # Average losses
        if num_batches > 0:
            val_loss_teacher = total_loss_teacher / num_batches
            val_loss_a = total_loss_a / num_batches
            val_loss_b = total_loss_b / num_batches
            val_loss_c = total_loss_c / num_batches
            val_loss_teacher_live = total_loss_teacher_live / num_batches
            val_loss_teacher_ema = total_loss_teacher_ema / num_batches
            val_loss_teacher_swa = (total_loss_teacher_swa / swa_batches) if swa_batches > 0 else None
            
            # Also compute Dice scores for monitoring (but don't use for loss)
            # This helps understand model performance separately from loss
            with torch.no_grad():
                # Get one batch for Dice computation (for logging only)
                labeled_images_sample, labeled_masks_sample = next(iter(self.val_loader))
                labeled_images_sample = labeled_images_sample.to(self.device)
                labeled_masks_sample = labeled_masks_sample.to(self.device)
                
                logits_a_sample = self.students['A'](labeled_images_sample)
                logits_b_sample = self.students['B'](labeled_images_sample)
                logits_c_sample = self.students['C'](labeled_images_sample)
                student_feats_sample = {
                    'A': self._extract_student_feature(self.students['A']),
                    'B': self._extract_student_feature(self.students['B']),
                    'C': self._extract_student_feature(self.students['C'])
                }
                teacher_feats_sample = self._build_feature_list(student_feats_sample)
                pred_teacher_sample_logits = eval_teacher(labeled_images_sample, teacher_feats_sample)
                pred_teacher_sample = torch.sigmoid(pred_teacher_sample_logits)
                pred_a_sample = torch.sigmoid(logits_a_sample)
                pred_b_sample = torch.sigmoid(logits_b_sample)
                pred_c_sample = torch.sigmoid(logits_c_sample)
                flat = pred_teacher_sample_logits.detach().view(-1)
                if flat.numel() > 0:
                    q = torch.quantile(flat, torch.tensor([0.01, 0.5, 0.99], device=flat.device))
                    self.last_teacher_logit_percentiles = tuple(float(x.item()) for x in q)
                
                dice_teacher = compute_dice(pred_teacher_sample, labeled_masks_sample)
                dice_a = compute_dice(pred_a_sample, labeled_masks_sample)
                dice_b = compute_dice(pred_b_sample, labeled_masks_sample)
                dice_c = compute_dice(pred_c_sample, labeled_masks_sample)
            
            # DEBUG: Print validation metrics to diagnose flat line issue
            # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
            if (self.current_epoch % 5 == 0) and (self.debug_mode or self.current_epoch <= 1):
                self.safe_debug_print(f"\n[DEBUG] Validation Losses (SupervisedLoss) - Teacher: {val_loss_teacher:.4f}, A: {val_loss_a:.4f}, B: {val_loss_b:.4f}, C: {val_loss_c:.4f}")
                self.safe_debug_print(f"[DEBUG] Validation Dice Scores (for monitoring) - Teacher: {dice_teacher:.4f}, A: {dice_a:.4f}, B: {dice_b:.4f}, C: {dice_c:.4f}")
        else:
            # CRITICAL FIX: Return actual losses, not zeros
            # If no batches, use a default high loss to indicate no validation
            val_loss_teacher = 1.0
            val_loss_a = 1.0
            val_loss_b = 1.0
            val_loss_c = 1.0
            val_loss_teacher_live = 1.0
            val_loss_teacher_ema = 1.0
            val_loss_teacher_swa = None
        
        # Store validation losses for adaptive competitive learning
        self.last_val_losses = {
            'teacher': val_loss_teacher,
            'student_a': val_loss_a,
            'student_b': val_loss_b,
            'student_c': val_loss_c
        }
        
        return {
            'teacher': val_loss_teacher,
            'student_a': val_loss_a,
            'student_b': val_loss_b,
            'student_c': val_loss_c,
            'teacher_live': val_loss_teacher_live,
            'teacher_ema_loss': val_loss_teacher_ema,
            'teacher_swa_loss': val_loss_teacher_swa
        }
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint with training history"""
        checkpoint = {
            'epoch': epoch,
            'students': {name: student.state_dict() for name, student in self.students.items()},
            'teacher': self.teacher.get_state_dict(),
            'optimizers': {name: opt.state_dict() for name, opt in self.optimizers.items()},
            'best_val_loss': self.best_val_loss,
            'best_val_losses': self.best_val_losses,  # Save best losses for all models
            'early_stopping_counter': self.early_stopping_counter,  # Save early stopping state
            'history': self.history,  # Save training history
        }
        
        checkpoint_path = os.path.join(self.config.checkpoint_dir, 'checkpoint_latest.pth')
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.config.checkpoint_dir, 'checkpoint_best.pth')
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint at epoch {epoch}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        for name, student in self.students.items():
            student.load_state_dict(checkpoint['students'][name])
        
        self.teacher.load_state_dict(checkpoint['teacher'])
        # CRITICAL FIX (Bug 6): Load EMA teacher if available (backward compatible)
        if 'teacher_ema' in checkpoint:
            self.teacher_ema.load_state_dict(checkpoint['teacher_ema'])
        else:
            # Backward compatibility: Initialize EMA teacher from regular teacher
            print("⚠️  WARNING: Checkpoint doesn't contain EMA teacher. Initializing from regular teacher.")
            self.teacher_ema.load_state_dict(self.teacher.get_state_dict())
        
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(checkpoint['optimizers'][name])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        # Load best losses for all models if available
        if 'best_val_losses' in checkpoint:
            self.best_val_losses = checkpoint['best_val_losses']
            print(f"Loaded best validation losses for all models")
        
        # Load early stopping counter if available
        if 'early_stopping_counter' in checkpoint:
            self.early_stopping_counter = checkpoint['early_stopping_counter']
            print(f"Loaded early stopping state")
        
        # Load training history if available
        if 'history' in checkpoint:
            self.history = checkpoint['history']
            print(f"Loaded training history from checkpoint")
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop"""
        print("Starting CC-SSL Training...")
        if self.device.type == 'cpu':
            print("⚠️  WARNING: Training on CPU. Swin-UNet (Student B) will be slow.")
            print("   Consider using GPU for faster training.")
            if self.skip_unlabeled_on_cpu:
                print("   ⚠️  WARNING: --skip_unlabeled_on_cpu is enabled but BREAKS ensemble distillation!")
                print("   Ensemble distillation requires all students to predict on unlabeled data.")
                print("   Training will proceed but teacher won't learn from ensemble.")
            else:
                print("   ✓ Ensemble distillation enabled: All students will process unlabeled data.")
                if hasattr(self, 'cpu_unlabeled_batch_size') and self.cpu_unlabeled_batch_size:
                    print(f"   ✓ Using reduced unlabeled batch size: {self.cpu_unlabeled_batch_size} (faster)")
                else:
                    print("   💡 TIP: Use --cpu_unlabeled_batch_size 2 to reduce batch size for faster CPU training.")
        print(f"Students: {list(self.students.keys())}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        else:
            print("Validation: Using all data for training (no separate validation set)")
        if self.unlabeled_loader:
            print(f"Unlabeled samples: {len(self.unlabeled_loader.dataset)}")
        
        for epoch in range(self.current_epoch, self.config.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_sup_loss, train_cons_loss, train_teacher_loss, avg_quality, avg_best_quality, optimizer_step_flags = self.train_epoch()
            
            # Initialize SWA when reaching the flat region
            if self.use_swa and not self.swa_enabled and epoch >= self.swa_start_epoch:
                print(f"[SWA] Enabling Stochastic Weight Averaging at epoch {epoch + 1}")
                self.swa_enabled = True
                self.swa_model = AveragedModel(self.teacher_ema)
                self.swa_scheduler = SWALR(self.optimizers['teacher'], swa_lr=self.swa_lr)
            
            if self.swa_enabled and self.swa_model is not None:
                self.swa_model.update_parameters(self.teacher_ema)
            
            # Validate
            val_losses = self.validate()
            val_loss = val_losses['teacher']  # Use teacher loss for best model selection
            
            # Update best losses for each model and check for improvement
            models_improved = {}
            for model_name in self.best_val_losses.keys():
                current_loss = val_losses[model_name]
                best_loss = self.best_val_losses[model_name]
                
                # Check if this model improved (loss decreased by at least min_delta)
                if current_loss < (best_loss - self.early_stopping_min_delta):
                    self.best_val_losses[model_name] = current_loss
                    self.early_stopping_counter[model_name] = 0
                    models_improved[model_name] = True
                else:
                    self.early_stopping_counter[model_name] += 1
                    models_improved[model_name] = False
            
            # Check if ALL models have plateaued (early stopping condition)
            all_plateaued = all(
                counter >= self.early_stopping_patience 
                for counter in self.early_stopping_counter.values()
            )
            
            # Update history
            self.history['epochs'].append(epoch + 1)
            self.history['train_loss'].append(train_loss)
            self.history['train_sup_loss'].append(train_sup_loss)
            self.history['train_cons_loss'].append(train_cons_loss)
            self.history['train_teacher_loss'].append(train_teacher_loss)
            self.history['val_loss'].append(val_loss)
            self.history['student_a_val_loss'].append(val_losses['student_a'])
            self.history['student_b_val_loss'].append(val_losses['student_b'])
            self.history['student_c_val_loss'].append(val_losses['student_c'])
            self.history['teacher_val_loss'].append(val_losses['teacher'])
            self.history['teacher_live_val_loss'].append(val_losses.get('teacher_live'))
            self.history['teacher_ema_val_loss'].append(val_losses.get('teacher_ema_loss'))
            self.history['teacher_swa_val_loss'].append(val_losses.get('teacher_swa_loss'))
            self.history['avg_quality_score'].append(avg_quality)
            self.history['best_quality_score'].append(avg_best_quality)
            
            # Log metrics
            if self.writer:
                self.writer.add_scalar('Loss/Train', train_loss, epoch)
                self.writer.add_scalar('Loss/Train_Sup', train_sup_loss, epoch)
                self.writer.add_scalar('Loss/Train_Cons', train_cons_loss, epoch)
                self.writer.add_scalar('Loss/Train_Teacher', train_teacher_loss, epoch)
                self.writer.add_scalar('Loss/Val', val_loss, epoch)
                self.writer.add_scalar('Loss/Val_Student_A', val_losses['student_a'], epoch)
                self.writer.add_scalar('Loss/Val_Student_B', val_losses['student_b'], epoch)
                self.writer.add_scalar('Loss/Val_Student_C', val_losses['student_c'], epoch)
                self.writer.add_scalar('Loss/Val_Teacher', val_losses['teacher'], epoch)
                self.writer.add_scalar('Quality/Avg_Score', avg_quality, epoch)
                self.writer.add_scalar('Quality/Best_Score', avg_best_quality, epoch)
            
            # Get current learning rate and consistency weight for logging
            current_lr = self.optimizers['A'].param_groups[0]['lr']
            current_cons_weight = self._get_consistency_weight()  # Default (for Student A)
            
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            if epoch < self.warmup_epochs:
                print(f"  [WARM-UP] Teacher learning from labeled data only (epochs {epoch + 1}/{self.warmup_epochs})")
            print(f"Train Loss: {train_loss:.4f} (Sup: {train_sup_loss:.4f}, Cons: {train_cons_loss:.4f}, Teacher: {train_teacher_loss:.4f})")
            print(f"Val Loss - Teacher: {val_losses['teacher']:.4f}, A: {val_losses['student_a']:.4f}, B: {val_losses['student_b']:.4f}, C: {val_losses['student_c']:.4f}")
            print(f"Quality Scores - Avg: {avg_quality:.4f}, Best: {avg_best_quality:.4f}")
            print(f"LR: {current_lr:.6f}, Cons Weight: {current_cons_weight:.4f}")
            self._log_teacher_diagnostics(epoch, val_losses)
            
            # Update learning rate schedulers (handle SWA separately for teacher)
            for name, scheduler in self.schedulers.items():
                if not optimizer_step_flags.get(name, False):
                    continue
                if name == 'teacher' and self.swa_enabled and self.swa_scheduler is not None:
                    self.swa_scheduler.step()
                else:
                    scheduler.step()
            
            # Log learning rate and consistency weight to tensorboard
            if self.writer:
                self.writer.add_scalar('Hyperparams/Learning_Rate', current_lr, epoch)
                self.writer.add_scalar('Hyperparams/Consistency_Weight', current_cons_weight, epoch)
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % self.config.save_freq == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
                
                # Save learning curves
                curve_path = os.path.join(self.config.checkpoint_dir, 'learning_curves.png')
                plot_learning_curves(self.history, save_path=curve_path)
                
                # Save history as JSON
                history_path = os.path.join(self.config.checkpoint_dir, 'training_history.json')
                save_history(self.history, history_path)
            
            # Early stopping: Check if ALL models have plateaued
            if all_plateaued:
                print(f"\n{'='*60}")
                print("Early Stopping Triggered!")
                print(f"All models have plateaued for {self.early_stopping_patience} epochs.")
                print(f"Best validation losses:")
                for model_name, best_loss in self.best_val_losses.items():
                    print(f"  {model_name}: {best_loss:.6f}")
                print(f"{'='*60}")
                break
            
            # Print improvement status for each model (every 5 epochs or when any model improves)
            if epoch % 5 == 0 or any(models_improved.values()):
                improved_models = [name for name, improved in models_improved.items() if improved]
                if improved_models:
                    print(f"  ✓ Models improved: {', '.join(improved_models)}")
                plateaued_models = [
                    name for name, counter in self.early_stopping_counter.items() 
                    if counter >= self.early_stopping_patience // 2
                ]
                if plateaued_models:
                    max_counter = max(self.early_stopping_counter[m] for m in plateaued_models)
                    print(f"  ⚠ Models plateauing: {', '.join(plateaued_models)} ({max_counter}/{self.early_stopping_patience} epochs)")
        
        if self.use_swa and self.swa_enabled and self.swa_model is not None:
            print("[SWA] Updating BatchNorm statistics for SWA snapshot (final evaluation only)...")
            self.teacher_swa = copy.deepcopy(self.swa_model)
            update_bn(self.train_loader, self.teacher_swa, device=self.device)
            self.swa_eval_ready = True
        
        if self.writer:
            self.writer.close()
        
        print(f"\n{'='*60}")
        print(f"Training completed after {self.current_epoch + 1} epochs")
        print(f"Final best validation losses:")
        for model_name, best_loss in self.best_val_losses.items():
            print(f"  {model_name}: {best_loss:.6f}")
        print(f"{'='*60}")
        
        # Final save of learning curves and history
        final_curve_path = os.path.join(self.config.checkpoint_dir, 'learning_curves_final.png')
        plot_learning_curves(self.history, save_path=final_curve_path)
        
        final_history_path = os.path.join(self.config.checkpoint_dir, 'training_history_final.json')
        save_history(self.history, final_history_path)
        
        if self.writer:
            self.writer.close()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='CC-SSL Training')
    
    # Device selection
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu', 'auto'],
                       help='Device to use: cuda (force GPU), cpu (force CPU), or auto (auto-detect). Default: auto')
    
    # Data paths
    parser.add_argument('--labeled_image_dir', type=str, 
                       default='dataset/training/labeled/images',
                       help='Directory with labeled images')
    parser.add_argument('--labeled_mask_dir', type=str,
                       default='dataset/training/labeled/masks',
                       help='Directory with labeled masks')
    parser.add_argument('--unlabeled_image_dir', type=str,
                       default='dataset/training/unlabeled/images',
                       help='Directory with unlabeled images')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size (default: 2, reduced for GPU memory with 3 students + teacher)')
    parser.add_argument('--num_epochs', type=int, default=300, help='Number of epochs (default: 300)')
    parser.add_argument('--early_stopping_patience', type=int, default=20, 
                       help='Early stopping patience - epochs to wait before stopping when all models plateau (default: 20)')
    parser.add_argument('--early_stopping_min_delta', type=float, default=1e-4,
                       help='Minimum change in validation loss to qualify as improvement (default: 1e-4)')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--img_size', type=int, nargs='+', default=[256, 256], 
                       help='Image size [height, width] (default: [256, 256])')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--train_split', type=float, default=0.8, help='Train/val split ratio')
    parser.add_argument('--use_all_for_training', action='store_true', 
                       help='Use all labeled data for training (no validation split)')
    
    # Loss weights
    parser.add_argument('--dice_weight', type=float, default=0.5, help='Dice loss weight (default: 0.5, equal with BCE - optimal for fetal head segmentation)')
    parser.add_argument('--bce_weight', type=float, default=0.5, help='BCE loss weight (default: 0.5, equal with Dice - optimal for fetal head segmentation)')
    parser.add_argument('--cons_weight', type=float, default=1.0, help='Maximum consistency loss weight (ramps up from 0)')
    parser.add_argument('--cons_ramp_epochs', type=int, default=30, help='Epochs to ramp up consistency weight (default: 30, reduced to prevent collapse)')
    parser.add_argument('--cons_early_ramp_epochs', type=int, default=20, help='Early ramp period: ramp from 0.0 to 0.3 over first N epochs (default: 20)')
    parser.add_argument('--cons_weight_early_max', type=float, default=0.6, help='Maximum consistency weight in early epochs (default: 0.6)')
    parser.add_argument('--consistency_alpha', type=float, default=2.0, help='Global scale for consistency losses')
    parser.add_argument('--consistency_ramp_epochs', type=int, default=10, help='Epochs to ramp consistency contribution')
    parser.add_argument('--consistency_min_factor', type=float, default=0.4, help='Minimum per-student consistency factor')
    parser.add_argument('--consistency_quality_min', type=float, default=0.05, help='Minimum quality weight for consistency samples')
    parser.add_argument('--consistency_fg_scale_power', type=float, default=0.5, help='Power for optional foreground scaling (0 disables)')
    parser.add_argument('--consistency_fg_scale_max', type=float, default=10.0, help='Maximum foreground scaling factor')
    parser.add_argument('--consistency_gap_margin', type=float, default=0.05,
                       help='Score margin used to compute per-student consistency factors')
    parser.add_argument('--consistency_winner_factor', type=float, default=0.7,
                       help='Additional down-weight applied to winner samples during consistency loss')
    parser.add_argument('--use_swa', action='store_true', default=False,
                       help='Enable stochastic weight averaging for the teacher (default: False)')
    parser.add_argument('--swa_start_epoch', type=int, default=30,
                       help='Epoch to start SWA averaging (default: 30)')
    parser.add_argument('--swa_lr', type=float, default=None,
                       help='Learning rate to use for SWA scheduler (default: base learning rate)')
    
    # Judge parameters
    parser.add_argument('--boundary_weight', type=float, default=0.5, help='Boundary consistency weight')
    parser.add_argument('--contour_weight', type=float, default=0.5, help='Contour regularity weight')
    parser.add_argument('--judge_use_contour', action='store_true', default=True,
                       help='Enable contour regularity scoring (default: True, can disable for early training stability)')
    
    # Teacher parameters
    parser.add_argument('--alpha_reward', type=float, default=0.999, help='Fast EMA rate (reward)')
    parser.add_argument('--alpha_penalty', type=float, default=0.9999, help='Slow EMA rate (penalty)')
    parser.add_argument('--quality_threshold', type=float, default=0.7, help='Quality threshold for gating')
    
    # Swin-UNet pretrained weights
    parser.add_argument('--swin_pretrained', action='store_true', 
                       help='Use pretrained weights for Swin-UNet (requires internet)')
    parser.add_argument('--swin_pretrained_path', type=str, default=None,
                       help='Path to local pretrained weights for Swin-UNet (e.g., ./swinv2_256_local)')
    parser.add_argument('--swin_learning_rate', type=float, default=None,
                       help='Learning rate for Swin-UNet (default: 50%% of base LR)')
    parser.add_argument('--swin_weight_decay', type=float, default=None,
                       help='Weight decay for Swin-UNet (default: 50%% of base WD)')
    parser.add_argument('--swin_cons_ramp_epochs', type=int, default=50,
                       help='Epochs to ramp up consistency weight for Swin-UNet (default: 50, longer than others)')
    parser.add_argument('--swin_cons_early_ramp_epochs', type=int, default=30,
                       help='Early ramp period for Swin-UNet consistency weight (default: 30)')
    parser.add_argument('--skip_unlabeled_on_cpu', action='store_true', default=False,
                       help='Skip unlabeled data processing on CPU (much faster, supervised-only training)')
    
    # Ensemble Distillation parameters
    parser.add_argument('--ensemble_temp', type=float, default=0.5,
                       help='Temperature for softmax on judge scores (default: 0.5)')
    parser.add_argument('--sharpen_temp', type=float, default=0.2,
                       help='Temperature for prediction sharpening (default: 0.2, lower = sharper)')
    parser.add_argument('--ensemble_quality_threshold', type=float, default=0.10,
                       help='Baseline quality threshold (soft weighting uses this only for monitoring)')
    parser.add_argument('--teacher_pl_weight', type=float, default=0.3,
                       help='Initial teacher pseudo-label loss weight (default: 0.3, starts low then ramps).')
    parser.add_argument('--teacher_pl_weight_max', type=float, default=1.0,
                       help='Maximum teacher pseudo-label loss weight (default: 1.0, keeps KD strong).')
    parser.add_argument('--teacher_pl_ramp_epochs', type=int, default=15,
                       help='Epochs to ramp up teacher pseudo-label loss weight (default: 15)')
    parser.add_argument('--teacher_sup_weight', type=float, default=1.0,
                       help='Teacher supervised loss weight (default: 1.0)')
    parser.add_argument('--teacher_base_channels', type=int, default=64,
                       help='Base channel width for cross-attention teacher backbone')
    parser.add_argument('--teacher_proj_channels', type=int, default=64,
                       help='Projected channel width for student feature fusion')
    parser.add_argument('--teacher_student_channels', type=int, default=64,
                       help='Expected channel width of student decoder features')
    parser.add_argument('--teacher_cross_heads', type=int, default=4,
                       help='Number of attention heads in teacher cross-attention module')
    parser.add_argument('--teacher_num_fusion_blocks', type=int, default=2,
                       help='Number of stacked cross-attention fusion blocks')
    parser.add_argument('--teacher_aug_ramp_epochs', type=int, default=20,
                       help='Epochs to ramp teacher augmentations from mild to strong')
    parser.add_argument('--teacher_recon_weight', type=float, default=0.5,
                       help='Weight for teacher self-supervised reconstruction loss')
    parser.add_argument('--teacher_recon_patch_size', type=int, default=16,
                       help='Patch size for teacher reconstruction masking')
    parser.add_argument('--teacher_recon_mask_ratio', type=float, default=0.4,
                       help='Fraction of patches to mask for teacher reconstruction')
    parser.add_argument('--teacher_view_consistency_weight', type=float, default=0.3,
                       help='Weight for teacher dual-view consistency loss')
    parser.add_argument('--teacher_view_consistency_start', type=int, default=3,
                       help='Epoch to start applying teacher view consistency')
    parser.add_argument('--teacher_kd_gate_sharpness', type=float, default=8.0,
                       help='Sharpness for KD gating sigmoid based on teacher advantage')
    parser.add_argument('--teacher_kd_gate_bias', type=float, default=0.0,
                       help='Bias for KD gating sigmoid')
    parser.add_argument('--teacher_kd_gate_min', type=float, default=0.7,
                       help='Minimum multiplier for teacher KD weight after gating')
    parser.add_argument('--teacher_kd_force_epochs', type=int, default=40,
                       help='Force KD gate to 1.0 for the first N epochs')
    parser.add_argument('--teacher_pretrain_only', action='store_true',
                       help='Train only the teacher (no unlabeled data, no student updates)')
    parser.add_argument('--freeze_students_during_warmup', action='store_true', default=False,
                       help='Skip student optimizer updates during warmup to let teacher catch up')
    parser.add_argument('--teacher_warmup_lr', type=float, default=None,
                       help='Learning rate to use for teacher optimizer during warmup epochs')
    parser.add_argument('--teacher_ema_decay_warm', type=float, default=0.97,
                       help='EMA decay to use before teacher_ema_decay_switch_epoch (faster EMA)')
    parser.add_argument('--teacher_ema_decay_switch_epoch', type=int, default=80,
                       help='Epoch to switch from warm EMA decay to base decay')
    parser.add_argument('--quality_force_epochs', type=int, default=60,
                       help='Force KD/consistency quality weights to 1.0 for first N epochs')
    parser.add_argument('--quality_weight_floor', type=float, default=0.5,
                       help='Minimum quality weight after the force window')
    parser.add_argument('--logit_clamp_value', type=float, default=15.0,
                       help='Clamp absolute value for teacher logits in KD/consistency (<=0 disables)')
    parser.add_argument('--teacher_fusion_ramp_epochs', type=int, default=30,
                       help='Epochs to ramp cross-attention residual scale from min to 1.0')
    parser.add_argument('--teacher_fusion_scale_min', type=float, default=0.1,
                       help='Initial residual scale for fusion blocks')
    parser.add_argument('--teacher_fusion_activation_threshold', type=float, default=0.1,
                       help='Attention max threshold indicating fusion is active for EMA scheduling')
    parser.add_argument('--teacher_extra_steps', type=int, default=1,
                       help='Number of teacher optimizer steps per batch during early epochs')
    parser.add_argument('--teacher_extra_steps_epochs', type=int, default=0,
                       help='Number of epochs to apply teacher_extra_steps')
    parser.add_argument('--freeze_students', type=str, default='',
                       help='Comma-separated list of students (A,B,C) to freeze (no optimizer updates)')
    parser.add_argument('--teacher_ema_decay', type=float, default=0.995,
                       help='EMA decay rate for teacher (default: 0.995)')
    parser.add_argument('--teacher_strength_margin', type=float, default=0.015,  # CRITICAL FIX (Plateau Analysis)
                       help='Margin for teacher strength criterion (default: 0.015, increased from 0.01). Teacher is considered strong if val_loss <= best_student_val_loss + margin. Prevents deadlock when teacher is close to best student.')
    parser.add_argument('--teacher_learning_rate', type=float, default=None,
                       help='Learning rate for teacher (default: 50%% of base LR for KD stability)')
    parser.add_argument('--teacher_max_grad_norm', type=float, default=1.0,
                       help='Maximum gradient norm for teacher gradient clipping (default: 1.0)')
    parser.add_argument('--distillation_temp', type=float, default=5.0,
                       help='Temperature for distillation soft targets (default: 5.0, higher = softer)')
    parser.add_argument('--warmup_epochs', type=int, default=0,  # CRITICAL FIX: Reduced from 10 to 0
                       help='Warm-up epochs: teacher learns from labeled data only (default: 10)')
    parser.add_argument('--judge_smoothing_momentum', type=float, default=0.9,
                       help='Momentum for judge score smoothing (default: 0.9)')
    
    # Debug mode: Disable debug logging after epoch 1 to prevent GPU memory fragmentation
    parser.add_argument('--debug_mode', action='store_true', default=False,
                       help='Enable debug logging (default: False, only prints in first epoch to prevent memory fragmentation)')
    
    # Logging and saving
    parser.add_argument('--log_dir', type=str, default='logs', help='Tensorboard log directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--save_freq', type=int, default=10, help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Handle device selection
    if args.device == 'auto' or args.device is None:
        # Auto-detect: use CUDA if available
        args.device = None  # Let trainer auto-detect
    elif args.device == 'cuda':
        # Force CUDA - verify it's available
        if not torch.cuda.is_available():
            print("⚠️  ERROR: --device cuda specified but CUDA is not available!")
            print("   This usually means:")
            print("   1. PyTorch was installed without CUDA support (CPU-only version)")
            print("   2. CUDA drivers are not installed or not compatible")
            print("   3. GPU is not accessible")
            print("\n   Diagnostic information:")
            try:
                device_count = torch.cuda.device_count()
                print(f"   - CUDA device count: {device_count}")
                if device_count > 0:
                    print(f"   ⚠️  System has {device_count} GPU(s) but PyTorch can't use them!")
                    print(f"   → PyTorch was installed WITHOUT CUDA support")
                    print(f"   → Solution: Reinstall PyTorch with CUDA support")
                    print(f"   → Check CUDA version: nvidia-smi")
                    print(f"   → Install from: https://pytorch.org/get-started/locally/")
            except:
                pass
            print("\n   To check CUDA availability, run: python -c 'import torch; print(torch.cuda.is_available())'")
            print("   Falling back to CPU...")
            args.device = 'cpu'
        else:
            print(f"✓ Forcing GPU usage: {torch.cuda.get_device_name(0)}")
    elif args.device == 'cpu':
        print("✓ Forcing CPU usage (as requested)")
    
    # Convert img_size to tuple if it's a list
    if isinstance(args.img_size, list):
        if len(args.img_size) == 1:
            args.img_size = (args.img_size[0], args.img_size[0])
        else:
            args.img_size = tuple(args.img_size)
    
    # Create directories 
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
    
    # Create trainer
    trainer = CCSSLTrainer(args)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train  
    trainer.train()

if __name__ == '__main__':
    main()