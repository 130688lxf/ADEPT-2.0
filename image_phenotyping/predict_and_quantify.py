#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end shell-image inference: ROI segmentation followed by %PP."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .pp_quantification import calculate_pp
from .segmentation_inference import (
    IMAGE_SIZE_DEFAULT, iter_image_paths, load_model, predict_mask,
)


def make_overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    base = rgb.astype(np.float32)
    tint = np.zeros_like(base)
    tint[..., 1] = 255.0
    out = base.copy()
    out[mask] = 0.55 * base[mask] + 0.45 * tint[mask]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def run_pipeline(
    image_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    model_name: str = "full",
    base_width: int = 64,
    device_name: str = "auto",
    image_size: tuple[int, int] = IMAGE_SIZE_DEFAULT,
    probability_threshold: float = 0.5,
    save_overlays: bool = False,
    recursive: bool = True,
) -> list[dict]:
    image_dir = image_dir.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if output_dir == image_dir or image_dir in output_dir.parents:
        raise ValueError("Output directory must not be inside the input image directory.")

    image_paths = iter_image_paths(image_dir, recursive=recursive)
    if not image_paths:
        raise RuntimeError(f"No supported images found in {image_dir}")

    model, device = load_model(checkpoint, model_name, base_width, device_name)
    masks_dir = output_dir / "predicted_masks"
    overlays_dir = output_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    if save_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for index, image_path in enumerate(image_paths, start=1):
        relative = image_path.relative_to(image_dir)
        rgb, mask, probabilities = predict_mask(
            model, image_path, device, image_size, probability_threshold
        )
        pp_result = calculate_pp(rgb, mask)

        mask_path = (masks_dir / relative).with_suffix(".png")
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(mask_path)

        if save_overlays:
            overlay_path = (overlays_dir / relative).with_suffix(".png")
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            make_overlay(rgb, mask).save(overlay_path)

        try:
            with Image.open(image_path) as original:
                original_width, original_height = original.size
        except Exception:
            original_width = original_height = None

        rows.append({
            "sample": image_path.stem,
            "image": relative.as_posix(),
            "original_width": original_width,
            "original_height": original_height,
            "processed_width": int(image_size[1]),
            "processed_height": int(image_size[0]),
            "model": model_name,
            "checkpoint": str(checkpoint),
            "probability_threshold": float(probability_threshold),
            "roi_pixels": pp_result["roi_pixels"],
            "purple_pixels": pp_result["purple_pixels"],
            "PP_percent": pp_result["PP_percent"],
            "status": pp_result["status"],
            "predicted_mask": mask_path.relative_to(output_dir).as_posix(),
        })
        print(
            f"[{index}/{len(image_paths)}] {relative.as_posix()} | "
            f"ROI={pp_result['roi_pixels']} | purple={pp_result['purple_pixels']} | "
            f"%PP={pp_result['PP_percent']:.4f}" if pp_result["status"] == "OK"
            else f"[{index}/{len(image_paths)}] {relative.as_posix()} | EMPTY ROI"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "phenotype_results.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "system": "ADEPT image phenotyping",
        "model": model_name,
        "checkpoint": str(checkpoint),
        "device": str(device),
        "image_size_height_width": list(image_size),
        "probability_threshold": float(probability_threshold),
        "mask_postprocessing": "5x5 binary closing + largest connected component",
        "purple_rgb_inclusive": {"R": [60, 160], "G": [30, 70], "B": [60, 130]},
        "PP_definition": "100 * purple pixels inside predicted pearl-layer ROI / predicted pearl-layer ROI pixels",
        "n_images": len(rows),
        "n_valid_roi": sum(r["status"] == "OK" for r in rows),
        "results_csv": csv_path.name,
    }
    (output_dir / "phenotype_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nCompleted: {len(rows)} images")
    print(f"Results: {csv_path}")
    print(f"Masks: {masks_dir}")
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ADEPT end-to-end image phenotyping: segmentation inference + %PP calculation"
    )
    p.add_argument("--image-dir", required=True)
    p.add_argument("--checkpoint", required=True, help="Trained final_model.pth checkpoint")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default="full", help="Architecture key; default: full (U-Net + ACPM + FFE + Mamba)")
    p.add_argument("--base-width", type=int, default=64)
    p.add_argument("--device", default="auto", help="auto, cuda, cpu, or an explicit torch device")
    p.add_argument("--image-size", nargs=2, type=int, default=(512, 688), metavar=("H", "W"))
    p.add_argument("--probability-threshold", type=float, default=0.5)
    p.add_argument("--save-overlays", action="store_true")
    p.add_argument("--flat", action="store_true", help="Do not search input subdirectories")
    return p


def main() -> int:
    args = build_parser().parse_args()
    run_pipeline(
        image_dir=Path(args.image_dir),
        checkpoint=Path(args.checkpoint),
        output_dir=Path(args.output_dir),
        model_name=args.model,
        base_width=args.base_width,
        device_name=args.device,
        image_size=tuple(args.image_size),
        probability_threshold=args.probability_threshold,
        save_overlays=args.save_overlays,
        recursive=not args.flat,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
