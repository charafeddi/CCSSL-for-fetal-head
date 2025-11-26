# Competitive Collaborative Semi-Supervised Learning (CC-SSL) Framework

## Overview

This repository implements a **Competitive Collaborative Semi-Supervised Learning (CC-SSL)** framework for **Fetal Head Segmentation (FHS)** in Ultrasound Images. The framework introduces a competition mechanism among diverse student models, where the teacher's knowledge absorption is dynamically gated by geometric quality scores.

## Architecture

### Core Components

1. **Three Student Models:**
   - **Student A (U-Net)**: CNN-based model capturing local texture and fine boundaries
   - **Student B (Swin-UNet)**: Transformer-based model excelling at global context
   - **Student C (Geom-Aware U-Net)**: Geometry-aware model prioritizing anatomical shape

2. **Dual-Scoring Judge (DS-AF):**
   - **Boundary Consistency (S_boundary)**: Measures alignment with image edges
   - **Contour Regularity (S_contour)**: Measures anatomical plausibility

3. **Teacher Model:**
   - Maintains EMA of best student weights
   - Gated updates based on quality scores (fast/slow EMA)

4. **Competition Mechanism:**
   - Best student selected based on geometric quality scores
   - Teacher updated with gated EMA
   - Mutual learning for losing students

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Structure

```
dataset/
├── training/
│   ├── labeled/
│   │   ├── images/
│   │   └── masks/
│   └── unlabeled/
│       └── images/
└── testing/
    ├── images/
    └── masks/
```

## Usage

### Training

```bash
python train_cc_ssl.py \
    --labeled_image_dir dataset/training/labeled/images \
    --labeled_mask_dir dataset/training/labeled/masks \
    --unlabeled_image_dir dataset/training/unlabeled/images \
    --batch_size 8 \
    --num_epochs 100 \
    --learning_rate 0.0001 \
    --checkpoint_dir checkpoints \
    --log_dir logs
```

### Configuration

Edit `config.yaml` to customize training parameters, or use command-line arguments.

### Key Parameters

- `--alpha_reward`: Fast EMA rate (default: 0.999) when quality > threshold
- `--alpha_penalty`: Slow EMA rate (default: 0.9999) when quality <= threshold
- `--quality_threshold`: Quality threshold for gating (default: 0.7)
- `--cons_weight`: Consistency loss weight (default: 1.0)

## Training Pipeline

The training follows this pipeline:

1. **Supervised Branch**: All students trained on labeled data with Dice + BCE loss
2. **Competitive SSL Branch**: 
   - Students predict on unlabeled data
   - Judge evaluates predictions (boundary + contour scores)
   - Best student selected
   - Teacher updated with gated EMA
   - Losing students learn from best via consistency loss
3. **Final Optimization**: Combined loss (supervised + consistency)

## Model Architecture

- **U-Net**: Standard encoder-decoder with skip connections
- **Swin-UNet**: Swin Transformer encoder with U-Net decoder
- **Geom-Aware U-Net**: U-Net with additional geometric constraints

## Loss Functions

- **Supervised Loss**: `L_sup = Dice + BCE` (for labeled data)
- **Consistency Loss**: `L_cons = ||P_loser - PL_best||²` (for unlabeled data)
- **Total Loss**: `L_total = L_sup + λ * L_cons`

## Evaluation and Testing

### Validation During Training

The framework tracks validation loss for all models (students + teacher) during training. Checkpoints are saved:
- Every `save_freq` epochs
- When validation loss improves (best checkpoint)
- Training history (losses, quality scores) is saved with each checkpoint

### Testing Models

Test all models and generate visualizations:

```bash
python test.py \
    --checkpoint checkpoints/checkpoint_best.pth \
    --test_image_dir dataset/testing/images \
    --test_mask_dir dataset/testing/masks \
    --test_all \
    --num_visualizations 20 \
    --save_dir test_results
```

This will:
- Test all students (A, B, C) and teacher
- Generate prediction visualizations
- Save results summary with Dice and IoU metrics

### Learning Curves

Learning curves are automatically saved during training. To plot from saved history:

```bash
python plot_history.py \
    --history_file checkpoints/training_history.json \
    --save_path learning_curves.png
```

The learning curves show:
- Training losses (total, supervised, consistency)
- Validation losses for each model (students + teacher)
- Quality scores from the judge

## Citation

If you use this code, please cite:

```bibtex
@article{ccssl2024,
  title={Competitive Collaborative Semi-Supervised Learning for Fetal Head Segmentation},
  author={Your Name},
  year={2024}
}
```

## License

MIT License

