"""
Clean entry point for CC-SSL training. The heavy lifting now lives in
`trainer/ccssl_trainer.py`, keeping this file focused on argument parsing.
"""

import argparse
import os
from typing import Dict, Any

import yaml

from trainer import load_config_from_args, CCSSLTrainer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CC-SSL Training")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional YAML config file. CLI arguments override values from the file.")


    # Device selection
    parser.add_argument("--device", type=str, default=None,
                        choices=["cuda", "cpu", "auto"],
                        help="Device to use: cuda (force GPU), cpu (force CPU), or auto (auto-detect).")

    # Data paths
    parser.add_argument("--labeled_image_dir", type=str,
                        default="dataset/training/labeled/images",
                        help="Directory with labeled images")
    parser.add_argument("--labeled_mask_dir", type=str,
                        default="dataset/training/labeled/masks",
                        help="Directory with labeled masks")
    parser.add_argument("--unlabeled_image_dir", type=str,
                        default="dataset/training/unlabeled/images",
                        help="Directory with unlabeled images")

    # Training parameters
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--unlabeled_batch_size", type=int, default=None,
                        help="Batch size for unlabeled data (default: 2x labeled batch size)")
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--early_stopping_patience", type=int, default=20)
    parser.add_argument("--early_stopping_min_delta", type=float, default=1e-4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--img_size", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--train_split", type=float, default=0.8)
    parser.add_argument("--use_all_for_training", action="store_true")

    # Loss weights
    parser.add_argument("--dice_weight", type=float, default=0.5)
    parser.add_argument("--bce_weight", type=float, default=0.5)
    parser.add_argument("--bce_pos_weight", type=float, default=1.0,
                        help="BCE positive class weight (foreground up-weighting). For thin boundaries, use 0.5-1.0")
    # Distance-Weighted Pixel Loss (DWFP)
    parser.add_argument("--use_dwfp", action="store_true", default=False,
                        help="Enable Distance-Weighted Pixel Loss (DWFP) as primary supervised loss")
    parser.add_argument("--dwfp_alpha", type=float, default=5.0,
                        help="Distance penalty scale for DWFP (higher = stronger spatial penalty)")
    parser.add_argument("--dwfp_bce_weight", type=float, default=None,
                        help="Tiny BCE stabilizer weight when using DWFP")
    parser.add_argument("--fg_prior_weight", type=float, default=None,
                        help="Foreground prior weight when using DWFP")
    # Tversky Loss parameters
    parser.add_argument("--tversky_alpha", type=float, default=0.6,
                        help="Tversky alpha (FN penalty - missing FG). Lower = less penalty for missing foreground")
    parser.add_argument("--tversky_beta", type=float, default=0.4,
                        help="Tversky beta (FP penalty - extra FG). Higher = more penalty for false positives")
    parser.add_argument("--tversky_gamma", type=float, default=1.0,
                        help="Tversky gamma (focal effect). 1.0 = standard Tversky, <1.0 = focal")
    parser.add_argument("--bce_stabilization_weight", type=float, default=0.05,
                        help="BCE stabilization weight (small anchor to prevent collapse)")
    parser.add_argument("--bce_stabilization_ramp_epochs", type=int, default=20,
                        help="Epochs to ramp down BCE stabilization weight")
    parser.add_argument("--boundary_weight", type=float, default=0.2,
                        help="Boundary alignment loss weight (aligned with judge's boundary consistency)")
    parser.add_argument("--tv_weight", type=float, default=0.1,
                        help="Total variation loss weight (prevents over-smoothing)")
    parser.add_argument("--shape_weight", type=float, default=0.1,
                        help="Shape/compactness loss weight (aligned with judge's compactness)")
    parser.add_argument("--cons_weight", type=float, default=1.0)
    parser.add_argument("--cons_weight_start", type=float, default=0.5)
    parser.add_argument("--cons_weight_end", type=float, default=1.5)
    parser.add_argument("--cons_weight_ramp_epochs", type=int, default=50)
    parser.add_argument("--cons_early_cap", type=float, default=None,
                        help="Early consistency cap (applied for first cons_cap_epochs)")
    parser.add_argument("--cons_cap_epochs", type=int, default=0,
                        help="Number of epochs to apply early consistency cap")
    parser.add_argument("--use_soft_confidence", action="store_true", default=True,
                        help="Use soft confidence weighting instead of hard gating")
    parser.add_argument("--confidence_sigmoid_alpha", type=float, default=10.0)
    parser.add_argument("--consistency_alpha", type=float, default=3.0)
    parser.add_argument("--consistency_ramp_epochs", type=int, default=10)
    parser.add_argument("--consistency_min_factor", type=float, default=0.4)
    parser.add_argument("--consistency_quality_min", type=float, default=0.05)
    parser.add_argument("--consistency_fg_scale_power", type=float, default=0.5)
    parser.add_argument("--consistency_fg_scale_max", type=float, default=10.0)
    parser.add_argument("--consistency_gap_margin", type=float, default=0.05)
    parser.add_argument("--consistency_winner_factor", type=float, default=0.7)
    parser.add_argument("--use_swa", action="store_true", default=False)
    parser.add_argument("--swa_start_epoch", type=int, default=30)
    parser.add_argument("--swa_lr", type=float, default=None)

    # Judge parameters (DS-AF Judge scoring weights)
    parser.add_argument("--judge_boundary_weight", type=float, default=0.5,
                        help="Judge boundary consistency weight (for quality scoring, not loss)")
    parser.add_argument("--judge_contour_weight", type=float, default=0.5,
                        help="Judge contour regularity weight (for quality scoring, not loss)")
    parser.add_argument("--judge_use_contour", action="store_true", default=True)

    # Teacher parameters
    parser.add_argument("--alpha_reward", type=float, default=0.999)
    parser.add_argument("--alpha_penalty", type=float, default=0.9999)
    parser.add_argument("--quality_threshold", type=float, default=0.7)

    # Swin-UNet options
    parser.add_argument("--swin_pretrained", action="store_true")
    parser.add_argument("--swin_pretrained_path", type=str, default=None)
    parser.add_argument("--swin_learning_rate", type=float, default=None)
    parser.add_argument("--swin_weight_decay", type=float, default=None)
    parser.add_argument("--swin_cons_ramp_epochs", type=int, default=50)
    parser.add_argument("--swin_cons_early_ramp_epochs", type=int, default=30)
    parser.add_argument("--skip_unlabeled_on_cpu", action="store_true", default=False)

    # Ensemble distillation
    parser.add_argument("--ensemble_temp", type=float, default=0.5)
    parser.add_argument("--sharpen_temp", type=float, default=0.2)
    parser.add_argument("--ensemble_quality_threshold", type=float, default=0.10)
    parser.add_argument("--teacher_pl_weight", type=float, default=0.3)
    parser.add_argument("--teacher_pl_weight_max", type=float, default=1.0)
    parser.add_argument("--teacher_pl_ramp_epochs", type=int, default=15)
    parser.add_argument("--teacher_sup_weight", type=float, default=1.0)
    parser.add_argument("--teacher_base_channels", type=int, default=64)
    parser.add_argument("--teacher_proj_channels", type=int, default=64)
    parser.add_argument("--teacher_student_channels", type=int, default=64)
    parser.add_argument("--teacher_cross_heads", type=int, default=4)
    parser.add_argument("--teacher_num_fusion_blocks", type=int, default=2)
    parser.add_argument("--teacher_aug_ramp_epochs", type=int, default=20)
    parser.add_argument("--teacher_kd_gate_sharpness", type=float, default=8.0)
    parser.add_argument("--teacher_kd_gate_bias", type=float, default=0.0)
    parser.add_argument("--teacher_kd_gate_min", type=float, default=0.7)
    parser.add_argument("--teacher_kd_force_epochs", type=int, default=40)
    parser.add_argument("--teacher_pretrain_only", action="store_true")
    parser.add_argument("--freeze_students_during_warmup", action="store_true", default=False)
    parser.add_argument("--teacher_warmup_lr", type=float, default=None)
    parser.add_argument("--teacher_ema_decay_warm", type=float, default=0.92)
    parser.add_argument("--teacher_ema_decay_switch_epoch", type=int, default=80)
    parser.add_argument("--quality_force_epochs", type=int, default=30)
    parser.add_argument("--quality_weight_floor", type=float, default=0.7)
    parser.add_argument("--logit_clamp_value", type=float, default=15.0)
    parser.add_argument("--logit_reg_weight", type=float, default=1e-4,
                        help="Logit regularization weight to prevent extreme logits and overconfidence")
    parser.add_argument("--teacher_fusion_ramp_epochs", type=int, default=25)
    parser.add_argument("--teacher_fusion_scale_min", type=float, default=0.2)
    parser.add_argument("--teacher_fusion_scale_max", type=float, default=1.0)
    parser.add_argument("--teacher_fusion_activation_threshold", type=float, default=0.1)
    parser.add_argument("--teacher_fusion_activation_epoch", type=int, default=10)
    parser.add_argument("--teacher_fusion_activation_scale", type=float, default=0.5)
    parser.add_argument("--teacher_fusion_gate_floor", type=float, default=0.0)
    parser.add_argument("--teacher_fusion_residual_target", type=float, default=0.4)
    parser.add_argument("--teacher_student_skip_scale", type=float, default=0.3)
    parser.add_argument("--teacher_block2_residual_multiplier", type=float, default=1.3,
                        help="Multiplier for Block 2 residual scale to prevent gradient starvation (1.3-1.5 recommended)")
    parser.add_argument("--teacher_block2_logit_temp", type=float, default=0.5,
                        help="Block 2 attention logit temperature (< 1.0 amplifies scores to wake up dead attention)")
    parser.add_argument("--confidence_quality_weight", type=float, default=0.1,
                        help="Penalty weight for high confidence when quality is low (prevents overconfidence collapse)")
    parser.add_argument("--teacher_distillation_temp", type=float, default=2.0,
                        help="Base temperature for teacher distillation (early training)")
    parser.add_argument("--teacher_distillation_temp_epoch_40", type=float, default=6.0,
                        help="Temperature after epoch 40 (prevents saturation)")
    parser.add_argument("--teacher_distillation_temp_epoch_80", type=float, default=12.0,
                        help="Temperature after epoch 80 (forces softer distributions)")
    parser.add_argument("--teacher_student_skip_ramp_epochs", type=int, default=40)
    parser.add_argument("--unlabeled_grad_scale_start", type=float, default=1.0)
    parser.add_argument("--unlabeled_grad_scale_end", type=float, default=1.0)
    parser.add_argument("--unlabeled_grad_scale_hold_epochs", type=int, default=0)
    parser.add_argument("--unlabeled_grad_scale_ramp_epochs", type=int, default=30)
    parser.add_argument("--feature_distil_weight_start", type=float, default=0.0)
    parser.add_argument("--feature_distil_weight_end", type=float, default=0.0)
    parser.add_argument("--feature_distil_ramp_epochs", type=int, default=30)
    parser.add_argument("--kd_weight_floor", type=float, default=0.0)
    parser.add_argument("--kd_weight_floor_epochs", type=int, default=0)
    parser.add_argument("--teacher_ema_reset_delta", type=float, default=0.0)
    parser.add_argument("--teacher_ema_reset_patience", type=int, default=0)
    parser.add_argument("--teacher_ema_decay", type=float, default=None,
                        help="Teacher EMA decay override")
    parser.add_argument("--teacher_extra_steps", type=int, default=1)
    parser.add_argument("--teacher_extra_steps_epochs", type=int, default=0)
    parser.add_argument("--freeze_students", type=str, default="")
    parser.add_argument("--teacher_strength_margin", type=float, default=0.015)
    parser.add_argument("--teacher_learning_rate", type=float, default=None)
    parser.add_argument("--clamp_logits", type=float, default=None,
                        help="Clamp logits to [-clamp_logits, +clamp_logits] for teacher/EMA/logits")
    parser.add_argument("--teacher_max_grad_norm", type=float, default=1.0)
    parser.add_argument("--distillation_temp", type=float, default=5.0)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--pl_confidence_start", type=float, default=0.4)
    parser.add_argument("--pl_confidence_end", type=float, default=0.8)
    parser.add_argument("--pl_confidence_ramp_epochs", type=int, default=50)
    parser.add_argument("--judge_smoothing_momentum", type=float, default=0.9)
    parser.add_argument("--quality_smoothing_momentum", type=float, default=0.8)
    parser.add_argument("--pl_freeze_scale", type=float, default=0.3)
    parser.add_argument("--curriculum_keep_ratio_start", type=float, default=0.8)
    parser.add_argument("--curriculum_keep_ratio_end", type=float, default=1.0)
    parser.add_argument("--curriculum_keep_ratio_ramp_epochs", type=int, default=40)
    parser.add_argument("--loss_confidence_momentum", type=float, default=0.9)
    parser.add_argument("--loss_confidence_scale", type=float, default=5.0)
    parser.add_argument("--loss_confidence_default", type=float, default=0.5)
    parser.add_argument("--pl_quality_floor_start", type=float, default=0.45)
    parser.add_argument("--pl_quality_floor_end", type=float, default=0.6)
    parser.add_argument("--pl_quality_floor_ramp_epochs", type=int, default=40)
    parser.add_argument("--pl_quality_margin", type=float, default=0.05)
    parser.add_argument("--pl_confidence_min", type=float, default=0.2)
    parser.add_argument("--pl_confidence_max", type=float, default=1.0)
    parser.add_argument("--kd_quality_low_start", type=float, default=0.45)
    parser.add_argument("--kd_quality_low_end", type=float, default=0.6)
    parser.add_argument("--kd_quality_low_ramp_epochs", type=int, default=40)
    parser.add_argument("--kd_quality_margin", type=float, default=0.05)
    parser.add_argument("--kd_quality_high", type=float, default=0.60)
    parser.add_argument("--kd_confidence_min", type=float, default=0.2)
    parser.add_argument("--kd_confidence_max", type=float, default=1.0)
    parser.add_argument("--kd_weight_floor_quality_start", type=float, default=0.45)
    parser.add_argument("--kd_weight_floor_quality_end", type=float, default=0.6)
    parser.add_argument("--kd_weight_floor_quality_ramp_epochs", type=int, default=40)
    parser.add_argument("--kd_weight_floor_quality_margin", type=float, default=0.05)
    parser.add_argument("--kd_weight_floor_value", type=float, default=0.1)
    parser.add_argument("--teacher_kd_low_quality_scale", type=float, default=0.5)
    parser.add_argument("--teacher_kd_gate_quality_floor", type=float, default=0.5)
    parser.add_argument("--consistency_quality_floor_start", type=float, default=0.30)
    parser.add_argument("--consistency_quality_floor_end", type=float, default=0.60)
    parser.add_argument("--consistency_quality_floor_ramp_epochs", type=int, default=40)
    parser.add_argument("--consistency_quality_margin", type=float, default=0.05)
    parser.add_argument("--consistency_quality_ceiling", type=float, default=0.65)
    parser.add_argument("--consistency_min_weight_start", type=float, default=0.2)
    parser.add_argument("--consistency_min_weight_end", type=float, default=0.1)
    parser.add_argument("--consistency_min_weight_ramp_epochs", type=int, default=70)
    parser.add_argument("--consistency_confidence_min", type=float, default=0.1)
    parser.add_argument("--consistency_confidence_max", type=float, default=1.0)
    parser.add_argument("--consistency_weight_floor", type=float, default=0.1)
    parser.add_argument("--fusion_quality_low_start", type=float, default=0.40)
    parser.add_argument("--fusion_quality_low_end", type=float, default=0.55)
    parser.add_argument("--fusion_quality_low_ramp_epochs", type=int, default=40)
    parser.add_argument("--fusion_quality_margin", type=float, default=0.05)
    parser.add_argument("--fusion_quality_high", type=float, default=0.62)
    parser.add_argument("--fusion_low_quality_decay", type=float, default=0.03)
    parser.add_argument("--fusion_quality_bonus", type=float, default=0.2)
    parser.add_argument("--teacher_projector_clip_value", type=float, default=5.0)

    # Debug / logging
    parser.add_argument("--debug_mode", action="store_true", default=False)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--save_freq", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--recovery_mode", action="store_true", default=False,
                        help="Enable recovery mode: supervised-only training with stronger BCE anchor")
    parser.add_argument("--recovery_epochs", type=int, default=8,
                        help="Number of epochs for supervised-only recovery (default: 8)")
    parser.add_argument("--recovery_bce_weight", type=float, default=0.15,
                        help="BCE stabilization weight during recovery (default: 0.15, stronger anchor)")
    parser.add_argument("--recovery_teacher_lr", type=float, default=1e-4,
                        help="Teacher learning rate during recovery (default: 1e-4, increased for recovery)")

    return parser


def _load_config_defaults(parser: argparse.ArgumentParser, cfg_path: str) -> Dict[str, Any]:
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    valid_dests = {action.dest for action in parser._actions}

    section_prefix = {
        "data": "",
        "data_params": "",
        "training": "",
        "loss": "",
        "judge": "judge_",  # Prefix judge params to avoid conflict with loss params
        "teacher": "teacher_",
        "swin": "swin_",
        "quality": "",
        "logging": "",
        "overrides": ""
    }

    defaults: Dict[str, Any] = {}

    for section, prefix in section_prefix.items():
        section_data = raw.get(section)
        if not isinstance(section_data, dict):
            continue
        for key, value in section_data.items():
            dest_name = key if prefix == "" else f"{prefix}{key}"
            if dest_name in valid_dests:
                defaults[dest_name] = value

    # Allow top-level keys matching CLI arg names
    for key, value in raw.items():
        if isinstance(value, dict):
            continue
        if key in valid_dests:
            defaults[key] = value

    return defaults


def parse_args():
    parser = _build_parser()
    prelim_args, _ = parser.parse_known_args()
    if prelim_args.config:
        defaults = _load_config_defaults(parser, prelim_args.config)
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
    
    cfg = load_config_from_args(args)
    trainer = CCSSLTrainer(cfg)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train()


if __name__ == "__main__":
    main()

