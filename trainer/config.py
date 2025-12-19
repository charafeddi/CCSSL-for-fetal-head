from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Tuple
import argparse
import os
import torch


def _ensure_tuple(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return (value[0], value[0])
        return tuple(value)
    return value


@dataclass
class TrainerConfig:
    """
    Normalized/validated view over argparse args.
    Ensures common pitfalls (bad paths, warmup > num_epochs, etc.) are caught early.
    """

    args: argparse.Namespace
    img_size: Tuple[int, int] = field(init=False)
    device: str | None = field(init=False)

    def __post_init__(self):
        self.img_size = _ensure_tuple(getattr(self.args, "img_size", (256, 256)))
        self.device = self._normalize_device(getattr(self.args, "device", "auto"))
        self._validate_paths()
        self._validate_hyperparams()

    def _normalize_device(self, device_value: str | None) -> str | None:
        if device_value in (None, "auto"):
            return None
        if device_value == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device but torch.cuda.is_not_available().")
        return device_value

    def _validate_paths(self):
        required_dirs = {
            "labeled_image_dir": "labeled images",
            "labeled_mask_dir": "labeled masks"
        }
        for attr, description in required_dirs.items():
            value = getattr(self.args, attr, None)
            if not value or not os.path.isdir(value):
                raise FileNotFoundError(f"{description.capitalize()} directory not found: {value}")
        unlabeled_dir = getattr(self.args, "unlabeled_image_dir", None)
        if unlabeled_dir and not os.path.isdir(unlabeled_dir):
            print(f"⚠️  Warning: unlabeled_image_dir '{unlabeled_dir}' does not exist. Continuing without unlabeled data.")
            self.args.unlabeled_image_dir = None

    def _validate_hyperparams(self):
        if getattr(self.args, "num_epochs", 0) <= 0:
            raise ValueError("--num_epochs must be > 0.")
        if getattr(self.args, "batch_size", 0) <= 0:
            raise ValueError("--batch_size must be > 0.")
        warmup = max(0, getattr(self.args, "warmup_epochs", 0))
        if warmup >= self.args.num_epochs:
            adjusted = max(0, self.args.num_epochs - 1)
            print(f"⚠️  warmup_epochs ({warmup}) >= num_epochs ({self.args.num_epochs}). Clamping to {adjusted}.")
            self.args.warmup_epochs = adjusted

    def __getattr__(self, item: str) -> Any:
        if hasattr(self.args, item):
            return getattr(self.args, item)
        raise AttributeError(item)


def load_config_from_args(args: argparse.Namespace) -> TrainerConfig:
    return TrainerConfig(args=args)

