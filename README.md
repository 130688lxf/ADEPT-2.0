# ADEPT 2.0

**An Intelligent Genomic Breeding Decision-Support Agent**  
Version: `2.0.0-preview.3`  
Interface and documentation language: English

ADEPT connects image-derived phenotype extraction, genotype capability checks, trait-wise genomic evaluation, SNP-pair result review, and constrained single-trait mating workflows through a local web interface and reusable command-line modules.

> **Research-software scope**  
> ADEPT 2.0 is an initial integrated research-software release. It carries forward existing study code and adds a unified workspace, frozen max-T result review, five-fold SNP-pair post-processing, and English project reports. It is not a validated commercial platform or a universally validated species-independent product. Read `docs/IMPLEMENTATION_STATUS.md` before interpreting outputs.

## 1. Interface design and image assets

The interface uses a pearl-violet, deep-indigo, and cool-blue visual system. The Overview and relevant workflow pages use the two original mussel photographs supplied by the project user. Both image files are bundled at their original pixel dimensions and displayed with their intrinsic aspect ratios; they are not stretched or cropped. Additional species and workflow visuals are original vector illustrations (rice, pig, cattle, DNA, upload, and reporting) created specifically for interface decoration. The cattle illustration does not indicate a cattle-specific analysis workflow. See `assets/IMAGE_CREDITS.md` for provenance and scientific-use boundaries.

The Data Intake page is organised into four guided tabs (Phenotype, Genotype, Breeding inputs, and Validate data). Image Phenotyping has separate Upload & configure and Results & merge tabs. Buttons, file-upload areas, cards, status panels, and workflow cues use consistent styling and restrained motion effects. All interface text remains in English.

## 1. Start the web interface

Python 3.10 or later is recommended.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ui.txt
streamlit run app.py
```

Or double-click `run_adept_ui.bat` after installing the dependencies.

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ui.txt
streamlit run app.py
```

The browser opens the local ADEPT workspace. Uploaded study files are saved under `workspace/` and are excluded from Git.

## 2. Quick checks and command-line tools

```bash
python run_adept.py doctor
python run_adept.py quickcheck
python run_adept.py phenotype --help
python run_adept.py calculate-pp --help
python run_adept.py pair-summary --help
python run_adept.py report --help
python run_adept.py run --config config_templates/hcu_vcf.template.json --manifest-only
```

The final command is a template example only. Replace all placeholder paths and trait names before use.

## 3. Main components

| Component | Location | Purpose |
|---|---|---|
| Web workspace | `app.py` | Project setup, file intake, workflows, advanced results and report generation |
| Genomic engine | `mating_engine/` | Existing genotype processing, kernels, screening, calibration and allocation routines |
| SNP-pair post-processing | `mating_engine/pair_results.py` | Five-of-five summary of completed per-pair/per-fold evaluations; no model fitting |
| Image phenotyping | `image_phenotyping/` | Segmentation inference, ROI masks and %PP calculation |
| Training runners | `image_phenotyping/training_runners/` | Final seed-specific training/evaluation launchers |
| Joint max-T reference | `research_reproducibility/genetic/` | Frozen 33-contrast results and standalone reproducibility source |
| Reporting | `reporting/` | English Markdown and HTML reports from existing workspace outputs |
| Tests | `tests/` | Lightweight synthetic and integration checks |
| Documentation | `docs/` | Architecture, inputs, statistical protocol and implementation limits |

## 4. Image phenotyping

The final image-training runners for seeds 42 and 123 are from the 2026-12-12 handoff archive. The seed-1024 runner and its model-specific launch scripts are retained under `image_phenotyping/training_runners/seed1024/`.

Inference loads a user-supplied compatible checkpoint and predicts the inner-shell ROI. %PP uses inclusive RGB limits R 60–160, G 30–70 and B 60–130:

`%PP = 100 × purple pixels inside the predicted ROI / all pixels inside the predicted ROI`.

An empty ROI is flagged as `EMPTY_ROI`; it is not converted to a biological zero. Image filename stems are used as sample IDs. Exact ID matching is checked before merging %PP into the phenotype table. Partial merges require explicit confirmation, and the original phenotype file is not overwritten.

Install the optional image stack when needed:

```bash
pip install -r requirements-segmentation.txt
```

The Full architecture requires a PyTorch/CUDA-compatible `mamba-ssm` installation. The package does not include study images, masks, or trained model weights.

## 5. Joint max-T results

The Advanced Results page displays the frozen manuscript 33-contrast max-T result table and its metadata. The 20,000-replicate bootstrap is not rerun when the page opens. These results belong to the original study populations and must not be transferred to a new dataset. The max-T table is not the complete admission rule; the positive mean increment and 16/20 development-partition criterion are also required.

The standalone source is retained at `research_reproducibility/genetic/adept_13_joint_maxT.py`. Individual-level prediction archives are intentionally not redistributed. See `research_reproducibility/genetic/source_archives/README.md` before running it.

## 6. SNP-pair results

The Advanced Results page accepts an existing per-pair/per-fold CSV and applies the five-of-five positive predictive-increment rule. It does not rerun SNP nomination, REML, cross-validation, or bootstrap. Formal interchromosomal MULT routing requires an explicit trans-chromosomal indicator and is still conditional on trait-level aggregate epistasis admission.

```bash
python run_adept.py pair-summary --input path/to/per_pair_per_fold.csv --out path/to/pair_summary
```

Five-of-five retention is predictive prioritisation, not pair-level significance or FDR-controlled discovery.

## 7. Genomic analysis and biological safeguards

The interface generates an explicit JSON configuration and can create an input/capability preflight manifest before a full run. Important protocol settings include 80% development / 20% held-out test, 20 repeated development partitions, a 16/20 positive-partition criterion, and `MULT_t` as the primary epistatic kernel. Calibration remains opt-in for a new dataset; negative screens without a matching calibration are labelled `UNCALIBRATED`.

Biological mating requires both a separate breeding-candidate genotype panel and an explicit sex-assignment file. ADEPT does not fabricate sire/dam labels or divide an unsexed population. The current integrated path exposes exploratory single-trait allocation only. Multi-trait selection-index allocation is not implemented and is refused rather than approximated.

## 8. English project reports

Run Center can generate Markdown and HTML reports from the files already present in a project workspace. This reporting step does not rerun analysis.

```bash
python run_adept.py report --project-root workspace/My_Breeding_Project
```

## 9. Data privacy and repository hygiene

- No study genotype, phenotype, shell image, annotation mask, model checkpoint, or private analysis output is bundled.
- Runtime uploads and results are stored under `workspace/`.
- `.gitignore` excludes workspace data, checkpoints, caches, logs, and common large data formats while explicitly including the frozen aggregate max-T reference outputs.
- Do not commit identifiable or unpublished study data to a public GitHub repository.
- A software license has not yet been selected. Public repository visibility does not automatically grant reuse rights; choose a license only after confirming code ownership and third-party obligations.

## 10. Versioning

The original v1.1.0 archive should be retained separately. ADEPT 2.0 is an independent successor package assembled from the preview integration, final image-segmentation handoff sources, and frozen aggregate genetic results. See `CHANGELOG.md`, `docs/IMPLEMENTATION_STATUS.md`, and `docs/BUILD_VERIFICATION.md`.
