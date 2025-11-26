"""
Main Training Script for Competitive Collaborative Semi-Supervised Learning (CC-SSL)
Implements the full pipeline as described in the architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os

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
from models.teacher import TeacherModel
from judge import DualScoringJudge
from losses import SupervisedLoss, ConsistencyLoss
from data import get_dataloaders
from utils.visualization import plot_learning_curves, save_history
from utils.metrics import SegmentationMetrics, compute_dice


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
        self.judge = self._init_judge()
        
        # Initialize optimizers
        self.optimizers = self._init_optimizers()
        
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
        
        # Initialize losses
        # CRITICAL FIX: Use Dice-dominant loss (2*Dice + BCE) for sparse foreground masks
        # This prevents models from defaulting to "all black" predictions
        dice_weight = getattr(config, 'dice_weight', 0.67)  # Default: 0.67 (was 0.5)
        bce_weight = getattr(config, 'bce_weight', 0.33)   # Default: 0.33 (was 0.5)
        self.supervised_loss = SupervisedLoss(
            dice_weight=dice_weight,
            bce_weight=bce_weight
        )
        self.consistency_loss = ConsistencyLoss()
        
        # Consistency loss ramp-up parameters (slower ramp to prevent early collapse)
        self.cons_ramp_epochs = getattr(config, 'cons_ramp_epochs', 30)  # Ramp up over first 30 epochs (reduced from 50)
        self.cons_weight_max = config.cons_weight  # Maximum consistency weight
        self.cons_weight_early_max = getattr(config, 'cons_weight_early_max', 0.3)  # Max weight in early epochs (0.0 → 0.3)
        self.cons_early_ramp_epochs = getattr(config, 'cons_early_ramp_epochs', 20)  # Early ramp period (20 epochs)
        
        # CRITICAL: Swin-UNet (Student B) needs special handling
        # Give it more time to learn before applying consistency loss
        self.swin_cons_ramp_epochs = getattr(config, 'swin_cons_ramp_epochs', 50)  # Longer ramp for Swin-UNet
        self.swin_cons_early_ramp_epochs = getattr(config, 'swin_cons_early_ramp_epochs', 30)  # Longer early ramp
        
        # Ensemble Distillation parameters
        self.ensemble_temp = getattr(config, 'ensemble_temp', 0.5)  # Temperature for softmax on judge scores
        self.sharpen_temp = getattr(config, 'sharpen_temp', 0.2)  # Temperature for prediction sharpening
        # CRITICAL FIX: Lower threshold to allow consistency loss to activate
        # Judge scores are typically 0.4-0.5, so threshold must be below that
        # CRITICAL FIX: Lower threshold significantly to ensure teacher always gets KD learning
        # Previous: 0.15 was still too high, blocking many batches
        # New: 0.05 allows most samples through while still filtering very poor predictions
        self.ensemble_quality_threshold = getattr(config, 'ensemble_quality_threshold', 0.05)  # CRITICAL FIX: Lowered from 0.15 to 0.05
        # CRITICAL FIX (Bug 3): Increase KD weight significantly to match supervised loss influence
        # Previous: 0.5-0.75 was too small compared to supervised (1.0 * 0.7 = 0.7)
        # New: 1.5-2.5 ensures KD has equal or greater influence than supervised
        # This allows teacher to learn from ensemble and surpass students
        self.teacher_pl_weight = getattr(config, 'teacher_pl_weight', 1.5)  # CRITICAL FIX: Increased from 0.5 to 1.5
        self.teacher_pl_weight_max = getattr(config, 'teacher_pl_weight_max', 2.5)  # CRITICAL FIX: Increased from 0.75 to 2.5
        self.teacher_pl_ramp_epochs = getattr(config, 'teacher_pl_ramp_epochs', 50)  # Epochs to ramp up teacher PL weight
        self.teacher_sup_weight = getattr(config, 'teacher_sup_weight', 1.0)  # Teacher supervised loss weight
        # CRITICAL FIX (Bug 6 + Plateau Fix): EMA decay rate for teacher stability
        # Previous: 0.999 (too slow, causes deadlock - teacher can't catch up to students)
        # New: 0.995 (faster adaptation, allows teacher to catch up and break deadlock)
        # Standard values: 0.999 (Mean Teacher - too slow for this case), 0.995 (FlexMatch - better for deadlock)
        self.teacher_ema_decay = getattr(config, 'teacher_ema_decay', 0.995)  # EMA decay rate (increased from 0.999)
        
        # Judge score smoothing (running average)
        self.judge_smoothing_momentum = getattr(config, 'judge_smoothing_momentum', 0.9)
        self.judge_score_running_avg = None  # Will be initialized per batch
        
        # Warm-up stage: Teacher only learns from labeled data for first N epochs
        self.warmup_epochs = getattr(config, 'warmup_epochs', 0)  # CRITICAL FIX: Reduced from 10 to 0 to enable KD from start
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
            'val_loss': [],
            'student_a_val_loss': [],
            'student_b_val_loss': [],
            'student_c_val_loss': [],
            'teacher_val_loss': [],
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
        # Initialize teacher with Student A (UNet architecture)
        # Teacher learns from weighted ensemble of all students' predictions
        # CRITICAL: Teacher outputs logits (not sigmoid) for proper knowledge distillation
        max_grad_norm = getattr(self.config, 'teacher_max_grad_norm', 1.0)  # Gradient clipping
        teacher = TeacherModel(
            self.students['A'],
            use_logits=True,  # Output logits for KD (prevents gradient saturation)
            max_grad_norm=max_grad_norm
        ).to(self.device)
        return teacher
    
    def _init_teacher_ema(self):
        """
        Initialize EMA teacher model (Bug 6 Fix)
        
        EMA teacher is updated via exponential moving average, providing stability.
        Standard in SOTA teacher-student SSL systems (Mean Teacher, FixMatch, FlexMatch, etc.)
        """
        import copy
        # Create EMA teacher as a deep copy of the regular teacher
        # EMA teacher will be updated via EMA, not gradients
        teacher_ema = copy.deepcopy(self.teacher).to(self.device)
        # Set EMA teacher to eval mode (no batch norm updates)
        teacher_ema.eval()
        # Disable gradients for EMA teacher (it's updated via EMA, not backprop)
        for param in teacher_ema.parameters():
            param.requires_grad = False
        return teacher_ema
    
    def _update_teacher_ema(self):
        """
        Update EMA teacher via exponential moving average (Bug 6 Fix)
        
        EMA update: θ_ema = decay * θ_ema + (1 - decay) * θ
        This provides stable teacher updates without gradient noise.
        """
        with torch.no_grad():
            # Update EMA teacher parameters
            for ema_param, param in zip(self.teacher_ema.parameters(), self.teacher.parameters()):
                ema_param.data.mul_(self.teacher_ema_decay).add_(param.data, alpha=1 - self.teacher_ema_decay)
    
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
                lr_swin = getattr(self.config, 'swin_learning_rate', self.config.learning_rate * 0.5)  # 50% of base LR
                wd_swin = getattr(self.config, 'swin_weight_decay', self.config.weight_decay * 0.5)  # 50% of base WD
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
            teacher_lr = self.config.learning_rate * 0.5  # Default: 50% of base LR for stability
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
        
        total_loss = 0.0
        total_sup_loss = 0.0
        total_cons_loss = 0.0
        total_quality_scores = []
        best_quality_scores = []
        
        # Create iterator for unlabeled data
        unlabeled_iter = iter(self.unlabeled_loader) if self.unlabeled_loader else None
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (labeled_images, labeled_masks) in enumerate(pbar):
            # Cache clearing moved to end of batch (reduces overhead)
            labeled_images = labeled_images.to(self.device)
            labeled_masks = labeled_masks.to(self.device)
            
            # ========== SUPERVISED BRANCH ==========
            # Forward pass on labeled data
            student_preds_labeled = {}
            for name, student in self.students.items():
                # Swin-UNet (Student B) is slow on CPU, show progress
                if name == 'B' and self.device.type == 'cpu':
                    pbar.set_postfix({'status': f'Processing Student {name} (this may take a while on CPU)...'})
                student_preds_labeled[name] = student(labeled_images)
            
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
            # Initialize consistency losses per student
            cons_losses_by_student = {name: torch.tensor(0.0, device=self.device) for name in self.students.keys()}
            
            # CRITICAL FIX: Initialize loser_preds_by_student early so it's always accessible
            # It will be populated inside the if use_mask.sum() > 0 block if we have high-quality samples
            loser_preds_by_student = {'A': [], 'B': [], 'C': []}
            
            # ========== ENSEMBLE DISTILLATION (requires all students on unlabeled data) ==========
            # NOTE: With ensemble distillation, we MUST process unlabeled data with all students
            # Skipping unlabeled data breaks ensemble distillation (no ensemble target can be created)
            if unlabeled_iter is not None and not (self.device.type == 'cpu' and self.skip_unlabeled_on_cpu):
                try:
                    unlabeled_images = next(unlabeled_iter)
                    if isinstance(unlabeled_images, tuple):
                        unlabeled_images = unlabeled_images[0]
                    unlabeled_images = unlabeled_images.to(self.device)
                    
                    # CPU optimization: Use smaller batch size for unlabeled data if specified
                    if self.device.type == 'cpu' and hasattr(self, 'cpu_unlabeled_batch_size') and self.cpu_unlabeled_batch_size:
                        original_batch_size = unlabeled_images.shape[0]
                        if original_batch_size > self.cpu_unlabeled_batch_size:
                            # Process in smaller chunks
                            unlabeled_images = unlabeled_images[:self.cpu_unlabeled_batch_size]
                            print(f"   [CPU] Reduced unlabeled batch size from {original_batch_size} to {self.cpu_unlabeled_batch_size} for Swin-UNet")
                    
                    # Forward pass on unlabeled data
                    student_preds_unlabeled = {}
                    for name, student in self.students.items():
                        # Swin-UNet (Student B) is extremely slow on CPU - show detailed progress
                        if name == 'B' and self.device.type == 'cpu':
                            pbar.set_postfix({
                                'status': f'Student B (Swin-UNet) on CPU - processing...',
                                'note': 'This is slow but necessary for ensemble distillation'
                            })
                            pbar.refresh()
                            start_time = time.time()
                        
                        # Use no_grad for inference to save memory
                        with torch.no_grad():
                            student_preds_unlabeled[name] = student(unlabeled_images)
                        
                        # Clear cache after Swin-UNet (Student B) - it's memory-intensive
                        if name == 'B' and self.device.type == 'cuda':
                            torch.cuda.empty_cache()
                        
                        # Show timing for Swin-UNet on CPU
                        if name == 'B' and self.device.type == 'cpu':
                            elapsed = time.time() - start_time
                            pbar.set_postfix({
                                'status': f'Student B completed in {elapsed:.1f}s',
                                'note': 'Ensemble distillation requires all students'
                            })
                            pbar.refresh()
                        
                        # Update progress after each student on CPU
                        if self.device.type == 'cpu':
                            pbar.refresh()
                        
                        # Cache clearing moved to batch end (reduces overhead)
                    
                    # ========== ENSEMBLE KNOWLEDGE DISTILLATION ==========
                    # Get predictions from all students
                    preds_A = student_preds_unlabeled['A']  # (B, 1, H, W)
                    preds_B = student_preds_unlabeled['B']  # (B, 1, H, W)
                    preds_C = student_preds_unlabeled['C']  # (B, 1, H, W)
                    
                    # Judge evaluates predictions and returns scores
                    predictions_list = [preds_A, preds_B, preds_C]
                    scores = self.judge(predictions_list, unlabeled_images)  # (B, 3) - scores for each student
                    
                    # Apply judge score smoothing (per-student running average) for stability
                    # Store per-student average, NOT per-sample average (preserves per-sample differences)
                    if self.judge_score_running_avg is None:
                        # Initialize: average across batch for each student (shape: (3,))
                        self.judge_score_running_avg = scores.mean(dim=0)  # (3,) - one avg per student
                    else:
                        # Update running average per student (not per sample)
                        batch_avg_per_student = scores.mean(dim=0)  # (3,)
                        self.judge_score_running_avg = (
                            self.judge_smoothing_momentum * self.judge_score_running_avg +
                            (1 - self.judge_smoothing_momentum) * batch_avg_per_student
                        )
                    
                    # Use original scores (per-sample differences are critical for competition!)
                    # Smoothing is only used for monitoring/temperature, not score replacement
                    scores_smooth = scores  # Keep per-sample scores intact
                    
                    # Quality filtering: only use samples where max quality >= threshold
                    # CRITICAL FIX: Use soft gating - reduce weight for low-quality samples instead of blocking
                    # This ensures teacher always gets some KD learning, even from lower quality samples
                    max_scores = scores_smooth.max(dim=1)[0]  # (B,)
                    use_mask = max_scores >= self.ensemble_quality_threshold  # (B,)
                    
                    # CRITICAL FIX: If no samples pass threshold, use ALL samples but with reduced weight
                    # This prevents teacher from getting zero KD learning (which causes SSL collapse)
                    force_all_samples = False
                    if use_mask.sum() == 0:
                        # All samples below threshold - use all but with warning
                        use_mask = torch.ones_like(max_scores, dtype=torch.bool)
                        force_all_samples = True
                    
                    # DEBUG: Check quality gating (C - Quality Gating Check)
                    # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                    if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1):
                        high_quality_count = int(use_mask.sum().item())
                        self.safe_debug_print(f"[DEBUG] Quality Gating - unlabeled batch size={unlabeled_images.size(0)}, "
                              f"high_quality_count={high_quality_count}, "
                              f"threshold={self.ensemble_quality_threshold:.3f}, "
                              f"max_score_range=[{max_scores.min().item():.3f}, {max_scores.max().item():.3f}]")
                        if force_all_samples:
                            self.safe_debug_print(f"  ⚠️  WARNING: All samples below threshold! Using ALL samples with reduced weight to ensure teacher gets KD learning.")
                        elif high_quality_count == 0:
                            self.safe_debug_print(f"  ⚠️  WARNING: No high-quality samples! Consider lowering threshold below {self.ensemble_quality_threshold:.3f}")
                    
                    if use_mask.sum() > 0:
                        # Filter to high-quality samples only
                        unlabeled_images_filtered = unlabeled_images[use_mask]
                        preds_A_filtered = preds_A[use_mask]
                        preds_B_filtered = preds_B[use_mask]
                        preds_C_filtered = preds_C[use_mask]
                        scores_filtered = scores_smooth[use_mask]  # (B_filtered, 3)
                        
                        batch_size_filtered = unlabeled_images_filtered.shape[0]
                        
                        # CRITICAL FIX: All students now output logits, convert to [0,1] for ensemble
                        # Apply sigmoid to convert logits to probabilities
                        # CRITICAL: Ensure predictions have shape (B, 1, H, W) - squeeze extra channels if needed
                        if preds_A_filtered.dim() == 4 and preds_A_filtered.shape[1] > 1:
                            preds_A_filtered = preds_A_filtered[:, 0:1, :, :]
                        elif preds_A_filtered.dim() == 3:
                            preds_A_filtered = preds_A_filtered.unsqueeze(1)
                        
                        if preds_B_filtered.dim() == 4 and preds_B_filtered.shape[1] > 1:
                            preds_B_filtered = preds_B_filtered[:, 0:1, :, :]
                        elif preds_B_filtered.dim() == 3:
                            preds_B_filtered = preds_B_filtered.unsqueeze(1)
                        
                        if preds_C_filtered.dim() == 4 and preds_C_filtered.shape[1] > 1:
                            preds_C_filtered = preds_C_filtered[:, 0:1, :, :]
                        elif preds_C_filtered.dim() == 3:
                            preds_C_filtered = preds_C_filtered.unsqueeze(1)
                        
                        preds_A_prob = torch.sigmoid(preds_A_filtered)
                        preds_B_prob = torch.sigmoid(preds_B_filtered)
                        preds_C_prob = torch.sigmoid(preds_C_filtered)
                        
                        # CRITICAL FIX (Bug 4): DO NOT sharpen before ensemble!
                        # Previous: Sharpened with T=0.2 (very aggressive) → then temperature scaled again → double sharpening
                        # This pushed predictions to 0/1, causing gradient vanishing
                        # New: Use unsharpened predictions for ensemble, temperature scaling will be applied once in KD loss
                        # The ensemble naturally smooths predictions, and temperature scaling in KD loss provides proper gradients
                        
                        # Compute weights using temperature-scaled softmax
                        # scores_filtered: (B_filtered, 3) - one score per student per sample
                        weights = F.softmax(scores_filtered / self.ensemble_temp, dim=1)  # (B_filtered, 3)
                        
                        # Reshape weights for broadcasting: (B_filtered, 3) -> (B_filtered, 3, 1, 1)
                        weights = weights.unsqueeze(-1).unsqueeze(-1)  # (B_filtered, 3, 1, 1)
                        
                        # Create weighted ensemble target (using unsharpened predictions)
                        # P_target = w_A * P_A + w_B * P_B + w_C * P_C
                        # The ensemble naturally smooths predictions, avoiding the need for pre-sharpening
                        P_target = (
                            weights[:, 0] * preds_A_prob +
                            weights[:, 1] * preds_B_prob +
                            weights[:, 2] * preds_C_prob
                        )  # (B_filtered, 1, H, W)
                        
                        # CRITICAL: Detach target to prevent gradients flowing back to students
                        P_target = P_target.detach()
                        
                        # DEBUG: Verify P_target is reasonable (D - P_target Check)
                        # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                        if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1):
                            p_target_mean = P_target.mean().item()
                            p_target_min = P_target.min().item()
                            p_target_max = P_target.max().item()
                            p_target_has_nan = torch.isnan(P_target).any().item()
                            self.safe_debug_print(f"[DEBUG] P_target stats - mean={p_target_mean:.6f}, min={p_target_min:.6f}, "
                                  f"max={p_target_max:.6f}, has_nan={p_target_has_nan}")
                            if p_target_has_nan or p_target_mean == 0.0 or (p_target_min == p_target_max):
                                self.safe_debug_print(f"  ⚠️  WARNING: P_target is suspicious! Check ensemble creation.")
                        
                        # Track quality scores for logging
                        batch_avg_quality = 0.0
                        for b in range(batch_size_filtered):
                            sample_avg = scores_filtered[b].mean().item()
                            sample_best = scores_filtered[b].max().item()
                            total_quality_scores.append(sample_avg)
                            best_quality_scores.append(sample_best)
                            batch_avg_quality += sample_avg
                        batch_avg_quality = batch_avg_quality / batch_size_filtered if batch_size_filtered > 0 else 0.0
                        
                        # --- TEACHER ENSEMBLE DISTILLATION UPDATE ---
                        # CRITICAL: Warm-up stage - skip pseudo-label learning for first N epochs
                        # This allows teacher to learn from labeled data first before learning from ensemble
                        skip_pl_learning = (self.current_epoch < self.warmup_epochs)
                        
                        if not skip_pl_learning:
                            # Teacher learns to match the weighted ensemble target
                            # CRITICAL FIX (Bug 6): Use EMA teacher for inference (stability)
                            # Regular teacher is updated via gradients, EMA teacher via EMA
                            # EMA teacher provides stable predictions for KD loss computation
                            with torch.no_grad():
                                teacher_pred_filtered_logits = self.teacher_ema(unlabeled_images_filtered)
                            
                            # CRITICAL FIX: Ensure P_target has correct shape (B, 1, H, W)
                            # Squeeze any extra channel dimensions if present
                            if P_target.dim() == 4 and P_target.shape[1] > 1:
                                # If P_target has multiple channels, take the first one
                                P_target = P_target[:, 0:1, :, :]
                            elif P_target.dim() == 3:
                                # If missing channel dimension, add it
                                P_target = P_target.unsqueeze(1)
                            
                            # CRITICAL FIX: Ensure teacher_pred has correct shape (B, 1, H, W)
                            if teacher_pred_filtered_logits.dim() == 4 and teacher_pred_filtered_logits.shape[1] > 1:
                                teacher_pred_filtered_logits = teacher_pred_filtered_logits[:, 0:1, :, :]
                            elif teacher_pred_filtered_logits.dim() == 3:
                                teacher_pred_filtered_logits = teacher_pred_filtered_logits.unsqueeze(1)
                            
                            # CRITICAL FIX (Bug 4): Apply temperature scaling ONCE (not twice)
                            # Previous: Sharpened before ensemble (T=0.2) → then temperature scaled again (T=5.0) → double sharpening
                            # This caused predictions to be pushed to 0/1, vanishing gradients, teacher never improves
                            # New: P_target is unsharpened, apply temperature scaling once here for proper KD gradients
                            
                            # Convert ensemble target to logits for temperature scaling
                            # P_target is already in [0,1] range (from ensemble of sigmoid outputs)
                            P_target_logits = torch.logit(P_target.clamp(1e-7, 1 - 1e-7))
                            
                            # Apply temperature scaling ONCE: soft_target = sigmoid(logits / T)
                            # This provides smooth gradients for KD without double sharpening
                            teacher_pred_soft = torch.sigmoid(teacher_pred_filtered_logits / self.distillation_temp)
                            P_target_soft = torch.sigmoid(P_target_logits / self.distillation_temp)
                            
                            # CRITICAL: Ensure shapes match before MSE loss
                            # Both should be (B, 1, H, W)
                            assert teacher_pred_soft.shape == P_target_soft.shape, \
                                f"Shape mismatch: teacher_pred_soft {teacher_pred_soft.shape} vs P_target_soft {P_target_soft.shape}"
                            
                            # Teacher pseudo-label loss (MSE between temperature-scaled predictions)
                            # Temperature scaling prevents gradient saturation and provides smooth gradients
                            # Scale by T^2 to compensate for temperature scaling (standard KD practice)
                            teacher_pl_loss = F.mse_loss(teacher_pred_soft, P_target_soft) * (self.distillation_temp ** 2)
                            
                            # Get current pseudo-label weight (ramps up over epochs, quality-aware)
                            current_pl_weight = self._get_teacher_pl_weight(avg_quality=batch_avg_quality)
                            
                            # CRITICAL FIX (Bug 3): Less aggressive quality-based reduction
                            # Since base weights are now much higher (1.5-2.5), we can be less aggressive
                            # This ensures KD always has significant influence even with lower quality
                            if batch_avg_quality < 0.3:
                                # Reduce weight by 30% (was 50%) if quality is low
                                # This still keeps KD weight high enough to have significant influence
                                current_pl_weight = current_pl_weight * 0.7  # Reduce weight by 30% if quality is low
                            
                            # CRITICAL FIX: If we had to force all samples (all below threshold), reduce weight further
                            # But less aggressively than before since base weights are higher
                            if force_all_samples:
                                # Reduce by 50% (was 75%) for forced samples
                                # This ensures KD still has significant influence even when forced
                                current_pl_weight = current_pl_weight * 0.5  # Reduce by 50% for forced samples
                                # Also reduce quality for weight calculation
                                batch_avg_quality = batch_avg_quality * 0.5  # Penalize quality further
                        else:
                            # Warm-up: no pseudo-label learning
                            teacher_pl_loss = torch.tensor(0.0, device=self.device)
                            current_pl_weight = 0.0
                        
                        # --- STUDENT CONSISTENCY LEARNING (from teacher) ---
                        # ADAPTIVE COMPETITIVE LEARNING (Bug 2 + Bug 5 Fix):
                        # - If teacher is STRONG (teacher_val_loss < best_student_val_loss): Competitive mode (only losers learn from teacher)
                        # - If teacher is WEAK (teacher_val_loss >= best_student_val_loss): SKIP consistency learning entirely
                        # CRITICAL FIX (Bug 5): When teacher is weak, students should NOT learn from it
                        # Learning from weak teacher makes losers worse, causing "winner stagnates, loser collapses"
                        # Students will only learn from supervised data until teacher becomes strong
                        
                        # Determine if teacher is strong based on last validation losses
                        # Handle first epoch case where validation hasn't run yet (assume competitive mode)
                        if self.last_val_losses['teacher'] == float('inf'):
                            # First epoch: assume competitive mode (teacher should be initialized from best student)
                            teacher_is_strong = True
                        else:
                            best_student_val_loss = min(
                                self.last_val_losses['student_a'],
                                self.last_val_losses['student_b'],
                                self.last_val_losses['student_c']
                            )
                            teacher_val_loss = self.last_val_losses['teacher']
                            # CRITICAL FIX (Plateau Fix): Gap-based teacher strength with margin
                            # This is the correct strategy used in UDA, FixMatch, ST++, Mean Teacher, Meta Pseudo Label
                            # Calculate gap between teacher and best student
                            gap = teacher_val_loss - best_student_val_loss
                            teacher_strength_margin = getattr(self.config, 'teacher_strength_margin', 0.01)  # Default: 0.01
                            
                            # Gap-based decision:
                            # - gap <= 0: Teacher better → full consistency learning
                            # - gap <= margin: Teacher slightly worse → allow with reduced weight (prevents deadlock)
                            # - gap > margin: Teacher much worse → skip (protects against weak teacher)
                            if gap <= 0:
                                teacher_is_strong = True
                                teacher_consistency_weight_factor = 1.0  # Full weight
                            elif gap <= teacher_strength_margin:
                                teacher_is_strong = True  # Consider strong enough to allow learning
                                teacher_consistency_weight_factor = 0.5  # Half weight (prevents collapse but allows progress)
                            else:
                                teacher_is_strong = False
                                teacher_consistency_weight_factor = 0.0  # Skip consistency learning
                        
                        # CRITICAL FIX (Bug 5): Only collect consistency learning if teacher is strong
                        # If teacher is weak, skip entirely to prevent losers from learning from weak teacher
                        if teacher_is_strong:
                            # Get teacher prediction for consistency (detached)
                            # CRITICAL FIX (Bug 6): Use EMA teacher for consistency learning (stability)
                            # EMA teacher provides stable predictions without gradient noise
                            # CRITICAL: Teacher outputs logits, students output logits
                            # Consistency loss will handle sigmoid conversion internally
                            with torch.no_grad():
                                teacher_pred_consistency_logits = self.teacher_ema(unlabeled_images_filtered)
                                # Convert to [0,1] for consistency loss (which expects probabilities)
                                teacher_pred_consistency = torch.sigmoid(teacher_pred_consistency_logits)
                            
                            # Collect predictions for consistency learning (COMPETITIVE MODE: only losers learn)
                            # CRITICAL FIX: loser_preds_by_student is already initialized above, just clear it
                            for name in ['A', 'B', 'C']:
                                loser_preds_by_student[name].clear()
                            
                            for b in range(batch_size_filtered):
                                # Get judge scores for this sample
                                sample_scores = scores_filtered[b]  # (3,) - scores for A, B, C
                                best_student_idx = sample_scores.argmax().item()
                                best_score = sample_scores[best_student_idx].item()
                                
                                teacher_pseudo_sample = teacher_pred_consistency[b:b+1].detach()
                                student_names = ['A', 'B', 'C']
                                
                                for idx, name in enumerate(student_names):
                                    student_score = sample_scores[idx].item()
                                    
                                    # COMPETITIVE MODE: Only losers learn from teacher
                                    # Only add if this student is NOT the best (is a loser)
                                    if idx != best_student_idx:
                                        # Only learn if significantly worse (prevent noise from tiny differences)
                                        if best_score - student_score > 0.01:  # Threshold to avoid noise
                                            # CRITICAL: All students output logits, convert to [0,1] for consistency loss
                                            student_pred_logits = student_preds_unlabeled[name][use_mask][b:b+1]
                                            student_pred_prob = torch.sigmoid(student_pred_logits)  # Convert logits to [0,1]
                                            loser_preds_by_student[name].append(
                                                (student_pred_prob, teacher_pseudo_sample)
                                            )
                        else:
                            # CRITICAL FIX (Bug 5): Teacher is weak - skip consistency learning entirely
                            # Clear all predictions to ensure no consistency loss is computed
                            for name in ['A', 'B', 'C']:
                                loser_preds_by_student[name].clear()
                    else:
                        # No high-quality samples in this batch, skip ensemble distillation
                        # Still track quality scores
                        for b in range(unlabeled_images.shape[0]):
                            total_quality_scores.append(scores[b].mean().item())
                            best_quality_scores.append(scores[b].max().item())
                        # CRITICAL FIX: Initialize teacher_pl_loss even when no high-quality samples
                        # This ensures teacher_pl_loss is always defined
                        if 'teacher_pl_loss' not in locals():
                            teacher_pl_loss = torch.tensor(0.0, device=self.device)
                            current_pl_weight = 0.0
                            batch_avg_quality = 0.0
                
                except StopIteration:
                    unlabeled_iter = iter(self.unlabeled_loader)
                    # No unlabeled data in this iteration, skip pseudo-label learning
                    teacher_pl_loss = torch.tensor(0.0, device=self.device)
                    current_pl_weight = 0.0
                    batch_avg_quality = 0.0
            
            # ========== TEACHER SUPERVISED LOSS (ALWAYS COMPUTED) ==========
            # CRITICAL FIX: Teacher MUST ALWAYS learn from labeled data, regardless of unlabeled data
            # This was previously inside the unlabeled data block, causing teacher to never update!
            # Teacher supervised loss (on labeled data) - CRITICAL: NO no_grad()!
            # Teacher MUST learn from labeled data via backpropagation
            # CRITICAL: Teacher outputs logits, supervised_loss now handles logits internally
            # CRITICAL: Ensure teacher is in train mode and no_grad() is NOT used here
            teacher_pred_labeled_logits = self.teacher(labeled_images)
            teacher_sup_loss = self.supervised_loss(teacher_pred_labeled_logits, labeled_masks)
            
            # CRITICAL FIX: Initialize pseudo-label loss if not already set
            # This handles cases where no unlabeled data or no high-quality samples
            if 'teacher_pl_loss' not in locals():
                teacher_pl_loss = torch.tensor(0.0, device=self.device)
                current_pl_weight = 0.0
                batch_avg_quality = 0.0
            
            # DEBUG: Log teacher losses (B - Teacher Loss Logging)
            # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
            if (batch_idx == 0 or (batch_idx % 20 == 0)) and (self.debug_mode or self.current_epoch <= 1):
                avg_quality_str = f"{batch_avg_quality:.4f}" if batch_avg_quality > 0 else "0.0000 (no unlabeled)"
                # Calculate effective contributions to show KD influence (Bug 3 fix verification)
                sup_contribution = self.teacher_sup_weight * teacher_sup_loss.item()
                pl_contribution = current_pl_weight * teacher_pl_loss.item()
                total_contribution = sup_contribution + pl_contribution
                sup_percent = (sup_contribution / total_contribution * 100) if total_contribution > 0 else 0
                pl_percent = (pl_contribution / total_contribution * 100) if total_contribution > 0 else 0
                self.safe_debug_print(f"[DEBUG] Teacher Losses - sup_loss={teacher_sup_loss.item():.6f}, "
                      f"pl_loss={teacher_pl_loss.item():.6f}, "
                      f"pl_weight={current_pl_weight:.4f}, "
                      f"avg_quality={avg_quality_str}")
                self.safe_debug_print(f"[DEBUG] Teacher Loss Contributions - Sup: {sup_percent:.1f}% ({sup_contribution:.4f}), "
                      f"KD: {pl_percent:.1f}% ({pl_contribution:.4f}) [Bug 3 Fix: KD should be 40-60%]")
                self.safe_debug_print(f"[DEBUG] Teacher Supervised Loss - loss={teacher_sup_loss.item():.6f}, "
                      f"pred_range=[{teacher_pred_labeled_logits.min().item():.3f}, {teacher_pred_labeled_logits.max().item():.3f}]")
            
            # Clear intermediate tensors to free memory
            if self.device.type == 'cuda':
                del teacher_pred_labeled_logits
                torch.cuda.empty_cache()
            
            # Store teacher loss for later update (after students update)
            # This prevents teacher from learning from immature student predictions
            # CRITICAL: Teacher ALWAYS has supervised loss, even if no pseudo-label loss
            teacher_total_loss = (
                self.teacher_sup_weight * teacher_sup_loss +
                current_pl_weight * teacher_pl_loss
            )
            
            # Store teacher update components for later (after student updates)
            # CRITICAL FIX: Always set teacher_update_pending so teacher learns from labeled data
            teacher_update_pending = {
                'loss': teacher_total_loss,
                'optimizer': self.optimizers['teacher']
            }
            
            # ========== COMPUTE CONSISTENCY LOSSES FOR STUDENTS ==========
            # This happens if there were high-quality unlabeled samples and loser students
            # loser_preds_by_student is initialized above (line 402) so it's always accessible
            if unlabeled_iter is not None and not (self.device.type == 'cpu' and self.skip_unlabeled_on_cpu):
                # Check if we processed unlabeled data and had high-quality samples
                # loser_preds_by_student should be populated if use_mask.sum() > 0 was true
                if any(len(loser_preds_by_student[name]) > 0 for name in ['A', 'B', 'C']):
                    # Compute consistency loss for each loser student
                    # Apply ramp-up: gradually increase consistency weight from 0 to max over first N epochs
                    # CRITICAL: Swin-UNet (Student B) gets longer ramp-up period
                    
                    # CRITICAL FIX: Track consistency loss activation for debugging
                    cons_activation_count = {'A': 0, 'B': 0, 'C': 0}
                    
                    # Determine if teacher is strong (for debug logging)
                    # Handle first epoch case where validation hasn't run yet (assume competitive mode)
                    if self.last_val_losses['teacher'] == float('inf'):
                        # First epoch: assume competitive mode (teacher should be initialized from best student)
                        teacher_is_strong = True
                        teacher_val_loss = float('inf')
                    else:
                        best_student_val_loss = min(
                            self.last_val_losses['student_a'],
                            self.last_val_losses['student_b'],
                            self.last_val_losses['student_c']
                        )
                        teacher_val_loss = self.last_val_losses['teacher']
                        # CRITICAL FIX (Plateau Fix): Gap-based teacher strength with margin (same logic as above)
                        gap = teacher_val_loss - best_student_val_loss
                        teacher_strength_margin = getattr(self.config, 'teacher_strength_margin', 0.01)  # Default: 0.01
                        
                        # Gap-based decision (same as above for consistency)
                        if gap <= 0:
                            teacher_is_strong = True
                            teacher_consistency_weight_factor = 1.0
                        elif gap <= teacher_strength_margin:
                            teacher_is_strong = True
                            teacher_consistency_weight_factor = 0.5
                        else:
                            teacher_is_strong = False
                            teacher_consistency_weight_factor = 0.0
                    
                    # CRITICAL FIX (Plateau Fix): Gap-based consistency weight scaling
                    # This is the correct strategy: scale weight based on teacher-student gap
                    # Prevents deadlock while protecting against weak teacher
                    for name in ['A', 'B', 'C']:
                        if loser_preds_by_student[name]:
                            # Get student-specific consistency weight (B gets longer ramp)
                            current_cons_weight = self._get_consistency_weight(student_name=name)
                            
                            # Apply gap-based weight factor (calculated above)
                            # - gap <= 0: full weight (teacher better)
                            # - gap <= margin: 50% weight (teacher slightly worse, prevents deadlock)
                            # - gap > margin: 0% weight (teacher much worse, skip)
                            current_cons_weight = current_cons_weight * teacher_consistency_weight_factor
                            
                            # Stack all predictions and pseudo-labels for this student
                            # Note: Only high-quality samples are collected (filtered above by quality_threshold)
                            preds = torch.cat([p[0] for p in loser_preds_by_student[name]], dim=0)
                            pseudo_labels = torch.cat([p[1] for p in loser_preds_by_student[name]], dim=0)
                            cons_losses_by_student[name] = self.consistency_loss(preds, pseudo_labels) * current_cons_weight
                            cons_activation_count[name] = len(loser_preds_by_student[name])
                        else:
                            # No consistency learning for this student (either no samples or teacher is too weak)
                            # This prevents collapse from bad pseudo-labels or learning from very weak teacher
                            cons_losses_by_student[name] = torch.tensor(0.0, device=self.device)
                    
                    # DEBUG: Print consistency loss activation and mode
                    # CRITICAL FIX: Only print in debug mode or first epoch to prevent memory fragmentation
                    if (self.current_epoch % 5 == 0) and (self.debug_mode or self.current_epoch <= 1):
                        total_cons_samples = sum(cons_activation_count.values())
                        teacher_status = "STRONG" if teacher_is_strong else "WEAK"
                        if total_cons_samples > 0:
                            weight_str = f"{teacher_consistency_weight_factor*100:.0f}%"
                            gap_str = f"{gap:.4f}" if teacher_val_loss != float('inf') else "N/A"
                            self.safe_debug_print(f"[DEBUG] Consistency Loss Activation (Teacher={teacher_status}, gap={gap_str}, weight={weight_str}) - A: {cons_activation_count['A']}, B: {cons_activation_count['B']}, C: {cons_activation_count['C']} samples")
                        else:
                            if not teacher_is_strong:
                                gap_str = f"{gap:.4f}" if teacher_val_loss != float('inf') else "N/A"
                                margin_str = f"{teacher_strength_margin:.3f}"
                                self.safe_debug_print(f"[DEBUG] ⚠ Consistency Loss SKIPPED - Teacher is WEAK (gap={gap_str} > margin={margin_str})")
                            else:
                                self.safe_debug_print(f"[DEBUG] ⚠ Consistency Loss NOT ACTIVATED - No samples passed quality threshold!")
                                if total_quality_scores:
                                    recent_avg = np.mean(total_quality_scores[-10:]) if len(total_quality_scores) >= 10 else np.mean(total_quality_scores)
                                    self.safe_debug_print(f"  Recent avg quality: {recent_avg:.3f}, threshold: {self.ensemble_quality_threshold:.3f}")
            
            # ========== STUDENT BACKPROPAGATION (Update students first) ==========
            # For each student, combine supervised + consistency loss, then backprop
            batch_total_loss = 0.0
            batch_sup_loss = 0.0
            batch_cons_loss = 0.0
            
            # CRITICAL: teacher_update_pending is set earlier (line 722) before student updates
            # DO NOT initialize it to None here, as that would overwrite the value!
            # teacher_update_pending is already set with teacher loss and optimizer
            
            for name, student in self.students.items():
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
                
                teacher_optimizer.step()
                
                # CRITICAL FIX (Bug 6): Update EMA teacher after gradient update
                # EMA teacher provides stable predictions for consistency learning
                self._update_teacher_ema()
                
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
        
        return avg_loss, avg_sup_loss, avg_cons_loss, avg_quality, avg_best_quality
    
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
        Get current teacher pseudo-label loss weight with quality-aware ramp-up.
        
        Strategy (Bug 3 Fix):
        - Start with moderate weight (1.5) to ensure KD has significant influence
        - Ramp up to high weight (2.5) over first N epochs
        - Quality-aware: Reduce weight only if quality is very low (prevents noise)
        - This ensures teacher learns primarily from ensemble (KD) rather than just labeled data
        - Previous weights (0.5-0.75) were too small, causing 90-95% learning from labeled data
        
        Args:
            avg_quality: Average quality score from current batch (0.0 if not available)
        
        Returns:
            Current pseudo-label loss weight
        """
        # Base ramp-up over epochs
        if self.current_epoch < self.teacher_pl_ramp_epochs:
            epoch_ramp_factor = self.current_epoch / self.teacher_pl_ramp_epochs
            base_weight = self.teacher_pl_weight + (self.teacher_pl_weight_max - self.teacher_pl_weight) * epoch_ramp_factor
        else:
            base_weight = self.teacher_pl_weight_max
        
        # Quality-aware adjustment: Only reduce PL weight if quality is very low
        # CRITICAL FIX (Bug 3): Less aggressive reduction to ensure KD always has significant influence
        # Previous: Reduced to 50% minimum, which was too aggressive
        # New: Reduce to 70% minimum, ensuring KD weight stays high even with low quality
        quality_threshold = 0.2  # Lowered threshold (was 0.3) to be less restrictive
        if avg_quality < quality_threshold and avg_quality > 0:
            # Reduce weight if quality is very low (prevent learning from noise)
            # But keep it high enough to ensure KD still has influence
            quality_factor = max(0.7, avg_quality / quality_threshold)  # Scale down to 70% minimum (was 50%)
            return base_weight * quality_factor
        else:
            # Use full weight if quality is good or unknown (default to full weight)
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
                
                # Set models to eval mode
                for student in self.students.values():
                    student.eval()
                self.teacher.eval()
                
                with torch.no_grad():
                    # CRITICAL FIX (Bug 6): Use EMA teacher for validation (stability)
                    pred_teacher_logits = self.teacher_ema(labeled_images)
                    # CRITICAL FIX: Use the SAME loss function as training (SupervisedLoss)
                    # This ensures training and validation are consistent
                    pred_a_logits = self.students['A'](labeled_images)
                    pred_b_logits = self.students['B'](labeled_images)
                    pred_c_logits = self.students['C'](labeled_images)
                    
                    # CRITICAL FIX (Bug 6): Use EMA teacher for validation (stability)
                    pred_teacher_logits = self.teacher_ema(labeled_images)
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
        
        # Initialize loss accumulators (using SupervisedLoss, not Dice)
        total_loss_teacher = 0.0
        total_loss_a = 0.0
        total_loss_b = 0.0
        total_loss_c = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for labeled_images, labeled_masks in tqdm(self.val_loader, desc="Validation"):
                labeled_images = labeled_images.to(self.device)
                labeled_masks = labeled_masks.to(self.device)
                
                # Validate each model
                # CRITICAL: Teacher outputs logits, convert to [0,1] for validation
                pred_teacher_logits = self.teacher(labeled_images)
                pred_teacher = torch.sigmoid(pred_teacher_logits)  # Convert to [0,1] for metrics
                pred_a = self.students['A'](labeled_images)
                pred_b = self.students['B'](labeled_images)
                pred_c = self.students['C'](labeled_images)
                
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
            
            # Also compute Dice scores for monitoring (but don't use for loss)
            # This helps understand model performance separately from loss
            with torch.no_grad():
                # Get one batch for Dice computation (for logging only)
                labeled_images_sample, labeled_masks_sample = next(iter(self.val_loader))
                labeled_images_sample = labeled_images_sample.to(self.device)
                labeled_masks_sample = labeled_masks_sample.to(self.device)
                
                # CRITICAL FIX (Bug 6): Use EMA teacher for validation (stability)
                pred_teacher_sample = torch.sigmoid(self.teacher_ema(labeled_images_sample))
                pred_a_sample = torch.sigmoid(self.students['A'](labeled_images_sample))
                pred_b_sample = torch.sigmoid(self.students['B'](labeled_images_sample))
                pred_c_sample = torch.sigmoid(self.students['C'](labeled_images_sample))
                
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
            'student_c': val_loss_c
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
            train_loss, train_sup_loss, train_cons_loss, avg_quality, avg_best_quality = self.train_epoch()
            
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
            self.history['val_loss'].append(val_loss)
            self.history['student_a_val_loss'].append(val_losses['student_a'])
            self.history['student_b_val_loss'].append(val_losses['student_b'])
            self.history['student_c_val_loss'].append(val_losses['student_c'])
            self.history['teacher_val_loss'].append(val_losses['teacher'])
            self.history['avg_quality_score'].append(avg_quality)
            self.history['best_quality_score'].append(avg_best_quality)
            
            # Log metrics
            if self.writer:
                self.writer.add_scalar('Loss/Train', train_loss, epoch)
                self.writer.add_scalar('Loss/Train_Sup', train_sup_loss, epoch)
                self.writer.add_scalar('Loss/Train_Cons', train_cons_loss, epoch)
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
            print(f"Train Loss: {train_loss:.4f} (Sup: {train_sup_loss:.4f}, Cons: {train_cons_loss:.4f})")
            print(f"Val Loss - Teacher: {val_losses['teacher']:.4f}, A: {val_losses['student_a']:.4f}, B: {val_losses['student_b']:.4f}, C: {val_losses['student_c']:.4f}")
            print(f"Quality Scores - Avg: {avg_quality:.4f}, Best: {avg_best_quality:.4f}")
            print(f"LR: {current_lr:.6f}, Cons Weight: {current_cons_weight:.4f}")
            
            # Update learning rate schedulers
            for scheduler in self.schedulers.values():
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
    parser.add_argument('--dice_weight', type=float, default=0.67, help='Dice loss weight (default: 0.67 for sparse masks, 2*Dice + BCE)')
    parser.add_argument('--bce_weight', type=float, default=0.33, help='BCE loss weight (default: 0.33 for sparse masks)')
    parser.add_argument('--cons_weight', type=float, default=1.0, help='Maximum consistency loss weight (ramps up from 0)')
    parser.add_argument('--cons_ramp_epochs', type=int, default=30, help='Epochs to ramp up consistency weight (default: 30, reduced to prevent collapse)')
    parser.add_argument('--cons_early_ramp_epochs', type=int, default=20, help='Early ramp period: ramp from 0.0 to 0.3 over first N epochs (default: 20)')
    parser.add_argument('--cons_weight_early_max', type=float, default=0.3, help='Maximum consistency weight in early epochs (default: 0.3)')
    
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
    parser.add_argument('--ensemble_quality_threshold', type=float, default=0.05,  # CRITICAL FIX: Lowered from 0.15 to 0.05
                       help='Quality threshold for using samples in ensemble (default: 0.05, lowered to ensure teacher always gets KD learning)')
    parser.add_argument('--teacher_pl_weight', type=float, default=1.5,  # CRITICAL FIX (Bug 3): Increased from 0.5 to 1.5
                       help='Initial teacher pseudo-label loss weight (default: 1.5, ramps up to 2.5)')
    parser.add_argument('--teacher_pl_weight_max', type=float, default=2.5,  # CRITICAL FIX (Bug 3): Increased from 0.75 to 2.5
                       help='Maximum teacher pseudo-label loss weight (default: 2.5, ensures KD has equal/greater influence than supervised)')
    parser.add_argument('--teacher_pl_ramp_epochs', type=int, default=50,
                       help='Epochs to ramp up teacher pseudo-label loss weight (default: 50)')
    parser.add_argument('--teacher_sup_weight', type=float, default=1.0,
                       help='Teacher supervised loss weight (default: 1.0)')
    parser.add_argument('--teacher_ema_decay', type=float, default=0.995,  # CRITICAL FIX (Bug 6 + Plateau Fix)
                       help='EMA decay rate for teacher (default: 0.995, increased from 0.999 for faster adaptation to break deadlock)')
    parser.add_argument('--teacher_strength_margin', type=float, default=0.01,  # CRITICAL FIX (Plateau Fix)
                       help='Margin for teacher strength criterion (default: 0.01). Teacher is considered strong if val_loss <= best_student_val_loss + margin. Prevents deadlock when teacher is close to best student.')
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