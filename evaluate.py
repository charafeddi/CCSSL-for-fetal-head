"""
Evaluation script for the refactored CC-SSL trainer.
"""

import argparse
import os
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import UNet, SwinUNet
from models.teacher import CrossAttentionTeacher
from data import FetalHeadDataset
from utils.metrics import SegmentationMetrics, compute_dice, compute_iou


def build_students(device: torch.device, checkpoint: Dict) -> Dict[str, torch.nn.Module]:
    students = {
        "A": UNet(n_channels=3, n_classes=1).to(device),
        "B": SwinUNet(
            in_channels=3,
            num_classes=1,
            pretrained=False,
            pretrained_path=None
        ).to(device),
    }
    state_dict = checkpoint["students"]
    students["A"].load_state_dict(state_dict["A"])
    students["B"].load_state_dict(state_dict["B"])
    for student in students.values():
        student.eval()
    return students


def build_teacher(args, device: torch.device, checkpoint: Dict) -> torch.nn.Module:
    teacher = CrossAttentionTeacher(
        in_channels=3,
        num_classes=1,
        base_channels=args.teacher_base_channels,
        num_students=2,
        student_channels=args.teacher_student_channels,
        proj_channels=args.teacher_proj_channels,
        num_heads=args.teacher_cross_heads,
        num_fusion_blocks=args.teacher_num_fusion_blocks,
        bilinear=False
    ).to(device)
    key = "teacher" if args.teacher_variant == "live" else "teacher_ema"
    if key not in checkpoint:
        raise ValueError(f"Checkpoint does not contain weights for '{key}'.")
    teacher.load_state_dict(checkpoint[key])
    teacher.eval()
    return teacher


def evaluate_students(model, test_loader, device, use_comprehensive_metrics=True):
    model.eval()
    if use_comprehensive_metrics:
        metrics_calc = SegmentationMetrics(voxel_spacing=None)
        all_metrics = {"dice": [], "iou": [], "hd95": [], "asd": []}
    else:
        total_dice = 0.0
        total_iou = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            preds = torch.sigmoid(logits)

            if use_comprehensive_metrics:
                batch_metrics = metrics_calc.compute_all_metrics(preds, masks)
                all_metrics["dice"].append(batch_metrics["dice"])
                all_metrics["iou"].append(batch_metrics["iou"])
                if not np.isnan(batch_metrics["hd95"]):
                    all_metrics["hd95"].append(batch_metrics["hd95"])
                if not np.isnan(batch_metrics["asd"]):
                    all_metrics["asd"].append(batch_metrics["asd"])
            else:
                dice = compute_dice(preds, masks)
                iou = compute_iou(preds, masks)
                total_dice += dice
                total_iou += iou
            num_batches += 1

    if use_comprehensive_metrics:
        return {
            "dice": float(np.mean(all_metrics["dice"])) if all_metrics["dice"] else float("nan"),
            "iou": float(np.mean(all_metrics["iou"])) if all_metrics["iou"] else float("nan"),
            "hd95": float(np.mean(all_metrics["hd95"])) if all_metrics["hd95"] else float("nan"),
            "asd": float(np.mean(all_metrics["asd"])) if all_metrics["asd"] else float("nan")
        }
    else:
        return {
            "dice": total_dice / max(1, num_batches),
            "iou": total_iou / max(1, num_batches)
        }


def evaluate_teacher(teacher, students, test_loader, device, use_comprehensive_metrics=True):
    teacher.eval()
    if use_comprehensive_metrics:
        metrics_calc = SegmentationMetrics(voxel_spacing=None)
        all_metrics = {"dice": [], "iou": [], "hd95": [], "asd": []}
    else:
        total_dice = 0.0
        total_iou = 0.0
    num_batches = 0

    def build_feature_list(feats):
        return [feats[name] for name in feats]

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating teacher"):
            images = images.to(device)
            masks = masks.to(device)

            student_feats = {}
            for name, student in students.items():
                _ = student(images)
                feat = getattr(student, "last_decoder_features", None)
                if feat is None:
                    raise RuntimeError(f"Student {name} does not expose decoder features required for teacher inference.")
                student_feats[name] = feat

            teacher_feats = build_feature_list(student_feats)
            logits = teacher(images, teacher_feats)
            preds = torch.sigmoid(logits)

            if use_comprehensive_metrics:
                batch_metrics = metrics_calc.compute_all_metrics(preds, masks)
                all_metrics["dice"].append(batch_metrics["dice"])
                all_metrics["iou"].append(batch_metrics["iou"])
                if not np.isnan(batch_metrics["hd95"]):
                    all_metrics["hd95"].append(batch_metrics["hd95"])
                if not np.isnan(batch_metrics["asd"]):
                    all_metrics["asd"].append(batch_metrics["asd"])
            else:
                dice = compute_dice(preds, masks)
                iou = compute_iou(preds, masks)
                total_dice += dice
                total_iou += iou
            num_batches += 1

    if use_comprehensive_metrics:
        return {
            "dice": float(np.mean(all_metrics["dice"])) if all_metrics["dice"] else float("nan"),
            "iou": float(np.mean(all_metrics["iou"])) if all_metrics["iou"] else float("nan"),
            "hd95": float(np.mean(all_metrics["hd95"])) if all_metrics["hd95"] else float("nan"),
            "asd": float(np.mean(all_metrics["asd"])) if all_metrics["asd"] else float("nan")
        }
    else:
        return {
            "dice": total_dice / max(1, num_batches),
            "iou": total_iou / max(1, num_batches)
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CC-SSL models")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--test_image_dir", type=str, required=True, help="Test images directory")
    parser.add_argument("--test_mask_dir", type=str, required=True, help="Test masks directory")
    parser.add_argument("--model_type", choices=["teacher", "student_a", "student_b"], default="teacher")
    parser.add_argument("--teacher_variant", choices=["live", "ema"], default="live",
                        help="Which teacher weights to use when model_type=teacher")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--basic_metrics_only", action="store_true",
                        help="Skip HD95/ASD for faster evaluation")

    # Teacher architecture overrides (must match training config if not default)
    parser.add_argument("--teacher_base_channels", type=int, default=64)
    parser.add_argument("--teacher_proj_channels", type=int, default=64)
    parser.add_argument("--teacher_student_channels", type=int, default=64)
    parser.add_argument("--teacher_cross_heads", type=int, default=4)
    parser.add_argument("--teacher_num_fusion_blocks", type=int, default=2)
    return parser.parse_args()


def resolve_device(pref: str) -> torch.device:
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    if isinstance(args.img_size, list):
        if len(args.img_size) == 1:
            args.img_size = (args.img_size[0], args.img_size[0])
        else:
            args.img_size = tuple(args.img_size)
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    dataset = FetalHeadDataset(
        image_dir=args.test_image_dir,
        mask_dir=args.test_mask_dir,
        transform=FetalHeadDataset.get_transforms(is_training=False, img_size=args.img_size),
        is_labeled=True
    )
    test_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )
    use_comprehensive = not args.basic_metrics_only

    if args.model_type == "student_a":
        model = UNet(n_channels=3, n_classes=1).to(device)
        model.load_state_dict(checkpoint["students"]["A"])
        metrics = evaluate_students(model, test_loader, device, use_comprehensive)
    elif args.model_type == "student_b":
        model = SwinUNet(in_channels=3, num_classes=1, pretrained=False, pretrained_path=None).to(device)
        model.load_state_dict(checkpoint["students"]["B"])
        metrics = evaluate_students(model, test_loader, device, use_comprehensive)
    else:
        teacher = build_teacher(args, device, checkpoint)
        students = build_students(device, checkpoint)
        metrics = evaluate_teacher(teacher, students, test_loader, device, use_comprehensive)

    print("\nEvaluation Results:")
    print(f"Dice: {metrics['dice']:.4f}")
    print(f"IoU: {metrics['iou']:.4f}")
    if not args.basic_metrics_only:
        print(f"HD95: {metrics['hd95']:.4f}" if not np.isnan(metrics['hd95']) else "HD95: NaN")
        print(f"ASD: {metrics['asd']:.4f}" if not np.isnan(metrics['asd']) else "ASD: NaN")


if __name__ == "__main__":
    main()


