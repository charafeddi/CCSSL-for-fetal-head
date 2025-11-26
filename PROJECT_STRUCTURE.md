# CC-SSL Project Structure & Architecture Documentation

## 📁 Project Overview

**Competitive Collaborative Semi-Supervised Learning (CC-SSL)** framework for **Fetal Head Segmentation (FHS)** in Ultrasound Images.

---

## 🗂️ Directory Structure

```
CC-SSL/
├── models/              # Neural network architectures
├── data/                # Data loading and preprocessing
├── judge/               # Quality evaluation (DS-AF Judge)
├── losses/              # Loss functions
├── utils/               # Utilities (metrics, visualization)
├── dataset/             # Dataset files (images/masks)
├── config.yaml          # Configuration file
├── train_cc_ssl.py      # Main training script
├── test.py              # Testing script (with ground truth)
├── evaluate.py          # Evaluation script (single model)
├── predict_unlabeled.py # Prediction on unlabeled images
└── plot_history.py      # Learning curve plotting
```

---

## 📦 Module Breakdown

### 1. **Models Module** (`models/`)

#### 1.1 `models/unet.py` - Student A (CNN-Based)
- **Purpose**: Standard U-Net architecture for local texture and fine boundary detection
- **Key Components**:
  - `DoubleConv`: Two consecutive convolutions with BN and ReLU
  - `Down`: Downsampling block (MaxPool + DoubleConv)
  - `Up`: Upsampling block with skip connections
  - `UNet`: Main model class
- **Input**: `(B, 3, H, W)` RGB images
- **Output**: `(B, 1, H, W)` segmentation masks (sigmoid)
- **Architecture**: Encoder-decoder with skip connections

#### 1.2 `models/swin_unet.py` - Student B (Transformer-Based)
- **Purpose**: Swin Transformer encoder + CNN decoder for global context
- **Key Components**:
  - `DecoderBlock`: U-Net style decoder block
  - `SwinUNet`: Main model class
  - Uses `timm` library for Swin Transformer encoder
- **Special Features**:
  - Handles NHWC → NCHW format conversion (timm compatibility)
  - Resizes input to 224x224 for encoder, then back to original size
  - Real skip connections from encoder features
- **Input**: `(B, 3, H, W)` RGB images
- **Output**: `(B, 1, H, W)` segmentation masks (sigmoid)

#### 1.3 `models/geom_unet.py` - Student C (Geometry-Aware)
- **Purpose**: U-Net with shape attention mechanism for anatomical plausibility
- **Key Components**:
  - `DoubleConv`, `UpBlock`: Standard U-Net components
  - `GeomAwareUNet`: Main model with shape attention
- **Special Features**:
  - **Shape Attention Module**: Predicts boundary map and gates features
  - Formula: `x_enhanced = x * (1 + shape_map)`
  - Prioritizes geometric correctness
- **Input**: `(B, 3, H, W)` RGB images
- **Output**: `(B, 1, H, W)` segmentation masks (sigmoid)

#### 1.4 `models/teacher.py` - Teacher Model
- **Purpose**: EMA-based knowledge distillation with hybrid update strategy
- **Key Methods**:
  - `hard_copy_weights()`: Instant weight transfer from best student
  - `soft_average_weights()`: EMA from other students (regularization)
  - `update_ema()`: Legacy gated EMA (backward compatibility)
  - `_check_compatibility()`: Architecture compatibility check
- **Update Strategy**:
  1. **Hard Copy**: Instantly copies weights from best compatible student
  2. **Soft Average**: Applies EMA from other compatible students
- **Initialization**: Based on Student A (UNet) architecture

#### 1.5 `models/__init__.py`
- Exports: `UNet`, `SwinUNet`, `GeomAwareUNet`

---

### 2. **Data Module** (`data/`)

#### 2.1 `data/dataset.py` - Data Loading
- **Purpose**: Handles labeled and unlabeled fetal head image datasets
- **Key Classes**:
  - `FetalHeadDataset`: Main dataset class
    - Handles image/mask loading with `cv2`
    - Supports `_Annotation` suffix for masks
    - Ensures image-mask dimension matching
    - Inverts masks (white pixels = fetal head = 1)
    - Converts grayscale to RGB for albumentations
  - `get_dataloaders()`: Factory function for creating DataLoaders
- **Transforms**:
  - Uses `albumentations` for augmentation
  - `get_transforms()`: Static method for train/val transforms
  - Handles ImageNet normalization
- **Features**:
  - Automatic dimension matching
  - Mask inversion (black→white = head)
  - Support for labeled and unlabeled data

#### 2.2 `data/__init__.py`
- Exports: `FetalHeadDataset`, `get_dataloaders`

---

### 3. **Judge Module** (`judge/`)

#### 3.1 `judge/ds_af.py` - Dual-Scoring Adaptive Filtering Judge
- **Purpose**: Evaluates prediction quality based on geometric metrics
- **Key Components**:
  - `DualScoringJudge`: Main judge class
  - `compute_boundary_consistency()`: Measures alignment with image edges
    - Uses Sobel filters for edge detection
    - Compares prediction boundaries with image gradients
  - `compute_contour_regularity()`: Measures anatomical plausibility
    - Uses Laplacian of Euclidean Distance Transform (EDT)
    - Computes compactness ratio
    - Penalizes irregular shapes
  - `select_best()`: Selects best student per sample
- **Quality Score Formula**:
  ```
  Q = w_boundary * S_boundary + w_contour * S_contour
  ```
- **Input**: List of predictions `[(B,1,H,W), ...]`, images `(B,3,H,W)`
- **Output**: Quality scores `(B, num_models)`

#### 3.2 `judge/__init__.py`
- Exports: `DualScoringJudge`

---

### 4. **Losses Module** (`losses/`)

#### 4.1 `losses/combined_loss.py` - Loss Functions
- **Purpose**: Defines all loss functions for training
- **Key Classes**:
  - `DiceLoss`: Dice coefficient loss
    - Formula: `1 - (2*intersection + smooth) / (sum_pred + sum_target + smooth)`
    - Handles `(B,1,H,W)` or `(B,H,W)` inputs
  - `SupervisedLoss`: Combined Dice + BCE loss
    - `L_sup = w_dice * DiceLoss + w_bce * BCELoss`
    - Default: `dice_weight=0.7`, `bce_weight=0.3`
  - `ConsistencyLoss`: MSE between loser predictions and best pseudo-label
    - Handles multiple input formats: `(B,H,W)`, `(B,N,H,W)`, or list
    - Formula: `||P_loser - PL_best||²`
  - `CombinedLoss`: Wrapper (not actively used, kept for compatibility)

#### 4.2 `losses/__init__.py`
- Exports: `DiceLoss`, `SupervisedLoss`, `ConsistencyLoss`

---

### 5. **Utils Module** (`utils/`)

#### 5.1 `utils/metrics.py` - Evaluation Metrics
- **Purpose**: Comprehensive segmentation metrics
- **Key Functions**:
  - `compute_dice()`: Dice coefficient
  - `compute_iou()`: Intersection over Union
  - `compute_hd95()`: 95% Hausdorff Distance (boundary metric)
  - `compute_asd()`: Average Surface Distance (boundary metric)
- **Class**: `SegmentationMetrics`
  - Unified interface for all metrics
  - Handles tensor/numpy conversions
  - Uses `scipy.ndimage` for distance transforms

#### 5.2 `utils/visualization.py` - Visualization Tools
- **Purpose**: Plotting and history management
- **Key Functions**:
  - `plot_learning_curves()`: Multi-panel learning curve plots
    - Training losses (total, supervised, consistency)
    - Validation losses (all models)
    - Quality scores
  - `save_history()`: Save training history to JSON
  - `load_history()`: Load training history from JSON

#### 5.3 `utils/__init__.py`
- Exports: `SegmentationMetrics`, `plot_learning_curves`, `save_history`, `load_history`

---

## 🔄 Data Flow & Training Pipeline

### Training Flow (`train_cc_ssl.py`)

```
1. INITIALIZATION
   ├── Load config.yaml
   ├── Initialize Students (A, B, C)
   ├── Initialize Teacher (from Student A)
   ├── Initialize Judge (DS-AF)
   ├── Initialize Optimizers (Adam for each student)
   └── Initialize Loss Functions

2. FOR EACH EPOCH:
   ├── SUPERVISED BRANCH (Labeled Data)
   │   ├── Forward pass: All students → predictions
   │   ├── Compute: Supervised Loss (Dice + BCE)
   │   └── Store losses (don't backprop yet)
   │
   └── COMPETITIVE SSL BRANCH (Unlabeled Data)
       ├── Forward pass: All students → predictions
       ├── Judge evaluates: Quality scores (boundary + contour)
       ├── Select best student per sample
       ├── Teacher forward: Generate pseudo-labels
       ├── HYBRID TEACHER UPDATE:
       │   ├── Hard Copy: Copy weights from best student
       │   └── Soft Average: EMA from other compatible students
       ├── Mutual Learning: Losers learn from teacher
       │   └── Consistency Loss: ||P_loser - PL_teacher||²
       └── Backpropagation: Combined loss (supervised + consistency)

3. VALIDATION
   ├── Evaluate all models on validation set
   ├── Compute metrics (Dice, IoU, HD95, ASD)
   └── Track best models

4. CHECKPOINTING
   ├── Save model weights
   ├── Save training history
   └── Save learning curves
```

---

## 🔗 Module Relationships

### Core Dependencies Graph

```
train_cc_ssl.py (Main Orchestrator)
│
├──→ models/
│   ├──→ unet.py (Student A)
│   ├──→ swin_unet.py (Student B)
│   ├──→ geom_unet.py (Student C)
│   └──→ teacher.py (Teacher)
│
├──→ data/
│   └──→ dataset.py (FetalHeadDataset)
│
├──→ judge/
│   └──→ ds_af.py (DualScoringJudge)
│
├──→ losses/
│   └──→ combined_loss.py (SupervisedLoss, ConsistencyLoss)
│
└──→ utils/
    ├──→ metrics.py (SegmentationMetrics)
    └──→ visualization.py (plot_learning_curves)
```

### Interaction Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING LOOP                            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
        ┌───────────────────────────────────┐
        │   Labeled Images + Masks          │
        │   (FetalHeadDataset)              │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   Students (A, B, C)              │
        │   Forward Pass                    │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   SupervisedLoss                 │
        │   (Dice + BCE)                   │
        └──────────────────────────────────┘

        ┌───────────────────────────────────┐
        │   Unlabeled Images                │
        │   (FetalHeadDataset)              │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   Students (A, B, C)              │
        │   Predictions                     │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   DualScoringJudge                │
        │   (Boundary + Contour Scores)     │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   Select Best Student             │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   Teacher Update                  │
        │   (Hard Copy + Soft Average)     │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   Teacher Pseudo-Labels           │
        └───────────────┬───────────────────┘
                        │
        ┌───────────────▼───────────────────┐
        │   ConsistencyLoss                 │
        │   (Losers learn from Teacher)     │
        └──────────────────────────────────┘
```

---

## 📊 Key Components & Their Roles

### 1. **CCSSLTrainer Class** (`train_cc_ssl.py`)

**Main Responsibilities**:
- Orchestrates entire training process
- Manages model initialization
- Handles training/validation loops
- Implements hybrid teacher update strategy
- Saves checkpoints and history

**Key Methods**:
- `_init_students()`: Initialize all three students
- `_init_teacher()`: Initialize teacher from Student A
- `_init_judge()`: Initialize DS-AF judge
- `train_epoch()`: Single epoch training
- `validate()`: Validation on all models
- `train()`: Main training loop
- `save_checkpoint()`: Save models and history

**Training Features**:
- Consistency loss ramp-up (gradual increase)
- Learning rate scheduling (CosineAnnealingLR)
- Weight initialization (Kaiming/Xavier)
- Early stopping (all models must plateau)
- Gradient accumulation fix

### 2. **Hybrid Teacher Update Strategy**

**Process**:
1. **Find Best Student**: Based on quality scores per batch
2. **Hard Copy**: `teacher.hard_copy_weights(best_student, quality)`
   - Instantly copies weights if compatible
   - Requires quality > threshold (default: 0.4)
3. **Soft Average**: `teacher.soft_average_weights(other_students)`
   - Applies EMA from compatible other students
   - Provides regularization

**Benefits**:
- Teacher stays current with best student
- Regularization prevents overfitting
- Faster convergence than pure EMA

### 3. **Competition Mechanism**

**Per Sample**:
1. All students predict on unlabeled image
2. Judge computes quality scores (boundary + contour)
3. Best student selected (highest quality)
4. Teacher generates pseudo-label
5. Losers learn from teacher via consistency loss

**Per Batch**:
1. Aggregate best students across batch
2. Hard copy from overall best
3. Soft average from compatible others

---

## 🎯 Scripts & Their Purposes

### 1. `train_cc_ssl.py` - Main Training Script
- **Purpose**: Train CC-SSL framework
- **Key Features**:
  - Supports labeled + unlabeled data
  - Implements competitive SSL loop
  - Hybrid teacher updates
  - Early stopping
  - Checkpointing with history

### 2. `test.py` - Comprehensive Testing
- **Purpose**: Test all models with ground truth
- **Features**:
  - Tests Students A, B, C, and Teacher
  - Computes metrics (Dice, IoU, HD95, ASD)
  - Generates visualizations
  - Saves results summary

### 3. `evaluate.py` - Single Model Evaluation
- **Purpose**: Evaluate one specific model
- **Features**:
  - Load checkpoint
  - Evaluate on test set
  - Print metrics

### 4. `predict_unlabeled.py` - Unlabeled Prediction
- **Purpose**: Predict on unlabeled images (no ground truth)
- **Features**:
  - Finds best student from checkpoint
  - Performs hard copy to teacher
  - Predicts with all models
  - Computes quality scores
  - Generates visualizations

### 5. `plot_history.py` - Learning Curve Plotting
- **Purpose**: Plot learning curves from saved history
- **Features**:
  - Loads JSON history file
  - Generates multi-panel plots
  - Saves as PNG

---

## 🔧 Configuration

### `config.yaml`
- Training parameters (batch size, epochs, learning rate)
- Loss weights (dice, bce, consistency)
- Judge weights (boundary, contour)
- EMA parameters (alpha_reward, alpha_penalty, threshold)
- Data augmentation settings
- Image normalization (ImageNet mean/std)

### Command-Line Arguments
- All config parameters can be overridden via CLI
- `--use_all_for_training`: Use all labeled data for training
- `--swin_pretrained_path`: Path to local Swin weights
- `--resume`: Resume from checkpoint

---

## 📈 Training Features

### 1. **Consistency Loss Ramp-Up**
- Gradually increases consistency weight over initial epochs
- Prevents early collapse to trivial solutions
- Default: Ramps over first 50 epochs

### 2. **Learning Rate Scheduling**
- CosineAnnealingLR for all students
- Smooth decay over training
- Minimum LR: 1% of initial LR

### 3. **Weight Initialization**
- Kaiming/Xavier initialization
- Special output layer initialization (prevents collapse)
- Swin-UNet uses timm's initialization

### 4. **Early Stopping**
- Monitors validation loss for all models
- Stops when ALL models plateau
- Configurable patience and min_delta

### 5. **Gradient Accumulation Fix**
- Combines supervised + consistency losses before backprop
- Ensures correct gradient updates

---

## 🎨 Data Processing Pipeline

### Image Loading
1. Load grayscale image with `cv2`
2. Convert to RGB (for albumentations)
3. Apply transforms (resize, normalize)
4. Convert to tensor

### Mask Processing
1. Load grayscale mask with `cv2`
2. Ensure dimensions match image
3. Invert: Black pixels (0) → Head (1), White pixels (255) → Background (0)
4. Normalize to [0, 1]
5. Threshold to binary

### Augmentation (Training)
- Horizontal/Vertical flip
- Rotation (±10°)
- Brightness/Contrast adjustment
- Gaussian blur
- Gaussian noise

---

## 🔍 Key Design Decisions

### 1. **Three Diverse Students**
- **Rationale**: Ensures architectural diversity for competition
- **U-Net**: Local features, proven baseline
- **Swin-UNet**: Global context, transformer power
- **Geom-Aware**: Shape constraints, anatomical plausibility

### 2. **Hybrid Teacher Update**
- **Rationale**: Balance between responsiveness and stability
- **Hard Copy**: Fast adoption of breakthroughs
- **Soft Average**: Regularization from ensemble

### 3. **Dual-Scoring Judge**
- **Rationale**: Geometric quality is crucial for medical segmentation
- **Boundary Consistency**: Ensures alignment with image structure
- **Contour Regularity**: Ensures anatomical plausibility

### 4. **Consistency Loss Ramp-Up**
- **Rationale**: Prevents early collapse to trivial solutions
- Gradual introduction allows supervised loss to establish structure first

### 5. **Architecture Compatibility**
- **Rationale**: Teacher is UNet-based, can only copy from compatible students
- Only Student A is compatible (same architecture)
- Soft average also only works with Student A

---

## 🚀 Usage Examples

### Training
```bash
python train_cc_ssl.py \
    --labeled_image_dir dataset/training/labeled/images \
    --labeled_mask_dir dataset/training/labeled/masks \
    --unlabeled_image_dir dataset/training/unlabeled/images \
    --batch_size 8 \
    --num_epochs 300 \
    --use_all_for_training \
    --swin_pretrained_path ./swin_tiny_patch4_window7_224.pth
```

### Testing
```bash
python test.py \
    --checkpoint checkpoints/checkpoint_best.pth \
    --test_image_dir dataset/testing/images \
    --test_mask_dir dataset/testing/masks \
    --test_all \
    --save_dir test_results
```

### Prediction on Unlabeled
```bash
python predict_unlabeled.py \
    --checkpoint checkpoints/checkpoint_latest.pth \
    --unlabeled_image_dir dataset/training/unlabeled/images \
    --save_dir predictions_unlabeled \
    --num_samples 20
```

---

## 📝 Notes for Modification

### Adding a New Student Model
1. Create model in `models/`
2. Add to `models/__init__.py`
3. Initialize in `CCSSLTrainer._init_students()`
4. Add to training loop in `train_epoch()`
5. Update judge input (if needed)

### Modifying Teacher Update Strategy
1. Edit `models/teacher.py`
   - Modify `hard_copy_weights()` or `soft_average_weights()`
2. Update `train_cc_ssl.py`
   - Modify teacher update logic in `train_epoch()`

### Changing Loss Functions
1. Edit `losses/combined_loss.py`
2. Update loss weights in config or CLI args
3. Modify `CCSSLTrainer` initialization

### Adding New Metrics
1. Add function to `utils/metrics.py`
2. Add to `SegmentationMetrics` class
3. Update evaluation scripts

---

## 🐛 Known Issues & Solutions

### 1. **Swin-UNet Format Conversion**
- **Issue**: timm returns NHWC, PyTorch expects NCHW
- **Solution**: Automatic format detection and permutation in `swin_unet.py`

### 2. **Teacher Architecture Compatibility**
- **Issue**: Teacher can only copy from Student A (same architecture)
- **Solution**: Compatibility checks in `teacher.py`

### 3. **CPU Training Slowness**
- **Issue**: Swin-UNet very slow on CPU
- **Solution**: Progress indicators, warnings, use GPU if available

### 4. **Mask Inversion**
- **Issue**: Masks have white background, need white = head
- **Solution**: Automatic inversion in `dataset.py`

---

## 📚 Dependencies

### Core
- `torch`, `torchvision`: PyTorch framework
- `timm`: Swin Transformer models
- `albumentations`: Data augmentation
- `opencv-python`: Image processing
- `numpy`: Numerical operations

### Evaluation
- `scipy`: Distance transforms (HD95, ASD)
- `scikit-image`: Image processing utilities

### Visualization
- `matplotlib`: Plotting
- `tqdm`: Progress bars

---

## 🎓 Summary

This CC-SSL framework implements a competitive semi-supervised learning approach where:
- **Three diverse students** compete on unlabeled data
- **Dual-Scoring Judge** evaluates geometric quality
- **Hybrid Teacher** combines hard copy and soft average
- **Mutual Learning** allows losers to learn from best
- **Comprehensive Evaluation** with medical segmentation metrics

The architecture is modular, allowing easy modification and extension.

