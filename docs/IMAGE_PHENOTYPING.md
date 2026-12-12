# ADEPT image-based phenotyping

## Scope

The image-phenotyping component contains:

1. the original segmentation training/evaluation runner (seed 42 and seed 123 variants);
2. checkpoint-based segmentation inference for new images;
3. ROI-mask post-processing consistent with the segmentation evaluation code;
4. purple-pixel percentage (%PP) quantification;
5. a combined command that produces predicted ROI masks and a phenotype CSV.

No image, annotation mask, checkpoint, model weight, phenotype table, or other study data is distributed with this source package.

## Segmentation model and input preprocessing

The selected full architecture is keyed as `full` in the training runner and corresponds to U-Net + ACPM + FFE + Mamba. Its default base width is 64. The model input is converted to RGB, resized to 512 x 688 using bilinear interpolation, converted to float32 in [0, 1], then normalized to [-1, 1] using `(x - 0.5) / 0.5`.

The inference module uses the same `build_model()` implementation as the training runner. It expects the final development-fit checkpoint produced as `final_model.pth` (a model state dictionary), or a compatible training checkpoint containing a `model` state dictionary. The model architecture, base width, and checkpoint must match.

After sigmoid, the default probability threshold is 0.5. The binary ROI mask is post-processed using the same function used by the training/evaluation runner: 5 x 5 binary closing followed by retention of the largest connected component.

The segmentation target is the pearl-layer-bearing inner-shell ROI; the nacre-free shell-growth region is excluded, consistent with the training dataset class docstring and run configuration.

## %PP definition

The documented SOP RGB bounds are inclusive:

- R: 60-160
- G: 30-70
- B: 60-130

Within the predicted ROI mask:

`%PP = 100 * (number of pixels satisfying all three RGB bounds) / (number of ROI pixels)`

The denominator is the number of pixels in the predicted pearl-layer ROI, not the entire rectangular image. An empty ROI is reported as `EMPTY_ROI` and %PP is NaN; the system does not silently report zero.

The RGB calculation is performed on the same 512 x 688 resized RGB image supplied to the segmentation model, so the image and predicted mask have identical dimensions. The RGB bounds are fixed in `pp_quantification.py` to preserve the documented phenotype definition.

## End-to-end inference and %PP

From the ADEPT project root:

```bash
python run_adept.py phenotype \
  --image-dir /PATH/TO/NEW_SHELL_IMAGES \
  --checkpoint /PATH/TO/final_model.pth \
  --output-dir /PATH/TO/ADEPT_PHENOTYPE_OUTPUT \
  --model full \
  --base-width 64 \
  --device cuda
```

Outputs:

- `predicted_masks/`: binary ROI masks (0 or 255);
- `phenotype_results.csv`: one row per image, with the sample stem in the first column and `%PP` in `PP_percent`;
- `phenotype_run_metadata.json`: model, checkpoint, dimensions, threshold, RGB limits and run metadata;
- `overlays/`: optional QC overlays when `--save-overlays` is supplied.

The first column `sample` is the image filename stem. It must match the genotype individual ID before the generated CSV is used as a phenotype input to the genomic module. Check for unique sample IDs and matching IDs; the pipeline does not infer or rewrite IDs.

## Separate %PP calculation from existing masks

If ROI masks have already been generated and checked:

```bash
python run_adept.py calculate-pp \
  --image-dir /PATH/TO/NEW_SHELL_IMAGES \
  --mask-dir /PATH/TO/ROI_MASKS \
  --output-csv /PATH/TO/pp_results.csv
```

The standalone module `image_phenotyping.calculate_pp` matches images and masks by relative path stem (with a unique-stem fallback).

## Segmentation training/revision experiments

The full original training/evaluation source is retained in:

- `image_phenotyping/revision_segmentation_runner_seed42_allmodels.py`
- `image_phenotyping/revision_segmentation_runner_seed123_allmodels.py`

Examples:

```bash
python image_phenotyping/revision_segmentation_runner_seed42_allmodels.py --list-models
python image_phenotyping/revision_segmentation_runner_seed42_allmodels.py \
  --image-dir /PATH/TO/IMAGES --mask-dir /PATH/TO/MASKS \
  --output-dir /PATH/TO/SEGMENTATION_RUN --models full --seeds 42
```

The training runner's default image/mask paths have been changed to generic relative placeholders (`./data/images` and `./data/masks`). No dataset directory is included in this repository. The seed 42 and seed 123 files differ only in their documented/default training seed and output directory defaults; the explicit `--seeds` argument remains available.

## Dependencies and model environment

Install base dependencies from `requirements.txt`, then image dependencies:

```bash
pip install -r requirements-segmentation.txt
```

The selected Mamba model requires `mamba-ssm` built for the installed PyTorch/CUDA environment. The comparison baselines additionally require `requirements-segmentation-baselines.txt`; nnU-Net v2 is an optional external baseline and is not required for inference using the selected `full` model.

## Verification boundary

The source package includes data-free unit tests for the RGB bounds, ROI denominator and empty-mask handling. Python syntax checks are also run. End-to-end prediction using the user's trained checkpoint is not claimed as verified here because no study checkpoint or image data is included or accessed during packaging. Before operational use, run inference in the user's established compatible CUDA/Mamba environment and visually review a small set of predicted masks.
