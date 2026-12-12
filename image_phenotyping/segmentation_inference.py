#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Load a trained ADEPT segmentation model and predict pearl-layer ROI masks."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
from PIL import Image

try:
    import torch
except Exception as exc:  # pragma: no cover - depends on runtime environment
    raise ImportError("Image segmentation inference requires PyTorch. Install requirements-segmentation.txt") from exc

from .revision_segmentation_runner_seed42_allmodels import build_model, postprocess_np


IMAGE_SIZE_DEFAULT = (512, 688)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_checkpoint_state(checkpoint_path: Path, device: torch.device) -> dict:
    """Load final_model.pth or a training-resume checkpoint."""
    try:
        obj = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before weights_only was introduced
        obj = torch.load(str(checkpoint_path), map_location=device)
    except Exception:
        # Resume checkpoints can contain optimizer/scaler objects; only load a
        # checkpoint explicitly selected by the caller, never an auto-discovered file.
        obj = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        state = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        state = obj["state_dict"]
    elif isinstance(obj, dict):
        state = obj
    else:
        raise TypeError(f"Unsupported checkpoint object: {type(obj).__name__}")

    # Accept DataParallel checkpoints while keeping strict key/shape validation.
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


def load_model(
    checkpoint_path: Path,
    model_name: str = "full",
    base_width: int = 64,
    device_name: str = "auto",
) -> tuple[torch.nn.Module, torch.device]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if model_name in {"full", "unet_ffe_mamba", "unet_mamba", "unet_acpm_mamba"} and device.type == "cpu":
        warnings.warn(
            "Mamba-based segmentation inference on CPU may be unsupported or very slow; "
            "the trained environment/CUDA build is recommended.", RuntimeWarning,
        )

    model = build_model(model_name, base=base_width)
    state = load_checkpoint_state(checkpoint_path, device)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, device


def prepare_image(image_path: Path, image_size: tuple[int, int] = IMAGE_SIZE_DEFAULT):
    """Match ShellROIDataset preprocessing exactly: RGB, bilinear resize, [-1, 1]."""
    h, w = image_size
    with Image.open(image_path) as im:
        rgb_image = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_image, dtype=np.uint8)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0)
    return rgb, tensor


def predict_mask(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    image_size: tuple[int, int] = IMAGE_SIZE_DEFAULT,
    probability_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return resized RGB image, cleaned binary ROI mask, and probability map."""
    if not 0.0 < probability_threshold < 1.0:
        raise ValueError("probability_threshold must be between 0 and 1")
    rgb, image_tensor = prepare_image(image_path, image_size=image_size)
    image_tensor = image_tensor.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor)
        if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 1:
            raise RuntimeError(f"Expected logits [1,1,H,W], received {tuple(logits.shape)}")
        if logits.shape[-2:] != image_size:
            raise RuntimeError(
                f"Model output shape {tuple(logits.shape[-2:])} differs from expected {image_size}"
            )
        probabilities = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    raw_mask = probabilities >= probability_threshold
    # Keep inference post-processing identical to the training/evaluation script:
    # 5x5 binary closing followed by retaining the largest connected component.
    cleaned_mask = postprocess_np(raw_mask)
    return rgb, cleaned_mask.astype(bool), probabilities.astype(np.float32)


def iter_image_paths(image_dir: Path, recursive: bool = True) -> list[Path]:
    iterator = image_dir.rglob("*") if recursive else image_dir.iterdir()
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
