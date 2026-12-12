#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Purple-pixel percentage (%PP) calculation for inner-shell images.

The RGB limits follow the project's documented SOP:
    R: 60-160, G: 30-70, B: 60-130 (inclusive).

%PP = purple pixels within the predicted pearl-layer ROI / all pixels in
      that ROI * 100.

This module does not perform segmentation. Supply the model-predicted ROI mask
or a validated existing mask. It never searches for or reads study data unless
explicit file paths are explicitly passed to its CLI.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

RGB_LOW = np.array([60, 30, 60], dtype=np.uint8)
RGB_HIGH = np.array([160, 70, 130], dtype=np.uint8)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_EXTENSIONS = {".png", ".tif", ".tiff", ".bmp"}


def calculate_pp(rgb_image: np.ndarray, roi_mask: np.ndarray) -> dict:
    """Calculate %PP for an RGB image and a binary ROI mask.

    Args:
        rgb_image: uint8-like array with shape (H, W, 3), in RGB channel order.
        roi_mask: array with shape (H, W); non-zero pixels belong to the ROI.

    Returns:
        Dictionary with ROI/purple pixel counts and PP_percent. PP_percent is
        NaN if the ROI is empty.
    """
    rgb = np.asarray(rgb_image)
    mask = np.asarray(roi_mask)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb_image must have shape (H, W, 3), got {rgb.shape}")
    if mask.ndim != 2:
        raise ValueError(f"roi_mask must have shape (H, W), got {mask.shape}")
    if rgb.shape[:2] != mask.shape:
        raise ValueError(
            f"Image and mask dimensions differ: {rgb.shape[:2]} vs {mask.shape}"
        )

    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8, copy=False)
    roi = mask > 0
    roi_pixels = int(np.count_nonzero(roi))
    if roi_pixels == 0:
        return {
            "roi_pixels": 0,
            "purple_pixels": 0,
            "PP_percent": float("nan"),
            "status": "EMPTY_ROI",
        }

    purple = (
        (rgb_u8[..., 0] >= RGB_LOW[0])
        & (rgb_u8[..., 0] <= RGB_HIGH[0])
        & (rgb_u8[..., 1] >= RGB_LOW[1])
        & (rgb_u8[..., 1] <= RGB_HIGH[1])
        & (rgb_u8[..., 2] >= RGB_LOW[2])
        & (rgb_u8[..., 2] <= RGB_HIGH[2])
    )
    purple_pixels = int(np.count_nonzero(purple & roi))
    pp = 100.0 * purple_pixels / roi_pixels
    return {
        "roi_pixels": roi_pixels,
        "purple_pixels": purple_pixels,
        "PP_percent": float(pp),
        "status": "OK",
    }


def load_rgb(path: Path, image_size: tuple[int, int] | None = (512, 688)) -> np.ndarray:
    """Load image as RGB and optionally resize to (height, width)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if image_size is not None:
            h, w = image_size
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_roi_mask(path: Path, image_size: tuple[int, int] | None = (512, 688)) -> np.ndarray:
    """Load binary mask; for RGBA masks use alpha as the ROI channel."""
    with Image.open(path) as raw:
        if raw.mode == "RGBA":
            mask = raw.getchannel("A")
        else:
            mask = raw.convert("L")
        if image_size is not None:
            h, w = image_size
            mask = mask.resize((w, h), Image.Resampling.NEAREST)
        arr = np.asarray(mask, dtype=np.uint8)
    return arr >= 128


def iter_images(image_dir: Path, recursive: bool = True) -> list[Path]:
    iterator: Iterable[Path] = image_dir.rglob("*") if recursive else image_dir.iterdir()
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def calculate_folder(
    image_dir: Path,
    mask_dir: Path,
    output_csv: Path,
    image_size: tuple[int, int] = (512, 688),
    recursive: bool = True,
) -> list[dict]:
    """Calculate %PP from matched image/mask filenames (matching stems)."""
    image_dir = image_dir.expanduser().resolve()
    mask_dir = mask_dir.expanduser().resolve()
    output_csv = output_csv.expanduser().resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

    mask_paths = list(mask_dir.rglob("*") if recursive else mask_dir.iterdir())
    mask_map: dict[str, Path] = {}
    for p in sorted(mask_paths):
        if p.is_file() and p.suffix.lower() in MASK_EXTENSIONS:
            # Relative path stem avoids collisions between nested folders.
            mask_map[p.relative_to(mask_dir).with_suffix("").as_posix()] = p

    rows: list[dict] = []
    for image_path in iter_images(image_dir, recursive=recursive):
        rel_key = image_path.relative_to(image_dir).with_suffix("").as_posix()
        mask_path = mask_map.get(rel_key)
        if mask_path is None:
            # A unique-stem fallback supports workflows where masks are flat.
            candidates = [p for key, p in mask_map.items() if Path(key).name == image_path.stem]
            if len(candidates) == 1:
                mask_path = candidates[0]
        if mask_path is None:
            rows.append({
                "sample": image_path.stem,
                "image": str(image_path.relative_to(image_dir)),
                "mask": "",
                "roi_pixels": 0,
                "purple_pixels": 0,
                "PP_percent": float("nan"),
                "status": "MASK_NOT_FOUND",
            })
            continue

        rgb = load_rgb(image_path, image_size=image_size)
        roi = load_roi_mask(mask_path, image_size=image_size)
        result = calculate_pp(rgb, roi)
        rows.append({
            "sample": image_path.stem,
            "image": str(image_path.relative_to(image_dir)),
            "mask": str(mask_path.relative_to(mask_dir)),
            **result,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample", "image", "mask", "roi_pixels", "purple_pixels", "PP_percent", "status"]
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calculate inner-shell purple pixel percentage (%PP).")
    p.add_argument("--image-dir", required=True, help="Directory containing RGB shell images")
    p.add_argument("--mask-dir", required=True, help="Directory containing predicted/validated ROI masks")
    p.add_argument("--output-csv", required=True, help="Output CSV path")
    p.add_argument("--image-size", nargs=2, type=int, default=(512, 688), metavar=("H", "W"))
    p.add_argument("--flat", action="store_true", help="Do not search subdirectories recursively")
    return p


def main() -> int:
    args = build_parser().parse_args()
    rows = calculate_folder(
        Path(args.image_dir), Path(args.mask_dir), Path(args.output_csv),
        image_size=tuple(args.image_size), recursive=not args.flat,
    )
    ok = sum(r["status"] == "OK" for r in rows)
    print(f"%PP calculation complete: {ok}/{len(rows)} samples with valid ROI")
    print(f"Output: {Path(args.output_csv).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
