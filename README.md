# ADEPT 2.0

**An Intelligent Genomic Breeding Decision-Support Agent**  
Version: `2.0.0-preview.1`  
Release type: initial integrated prototype  
Interface and documentation language: English

ADEPT connects image-derived phenotype extraction, genotype capability checks, trait-wise genomic evaluation, candidate SNP-pair prioritisation, and constrained mating workflows through a local web interface and reusable command-line modules.

> **Important release boundary**  
> This is an initial integration prototype assembled from the existing ADEPT research code and the latest available image-segmentation handoff sources. It is intended for code handoff, interface review, and continued development. It is not yet a fully validated, production-ready, species-independent breeding platform. Read `docs/IMPLEMENTATION_STATUS.md` before interpreting outputs.

## 1. Start the web interface

Python 3.10 or later is recommended.

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ui.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ui.txt
streamlit run app.py
```

The browser opens the local ADEPT workspace. Study files uploaded through the interface are saved under `workspace/` and are excluded from Git by `.gitignore`.

## 2. Command-line interface

```bash
python run_adept.py doctor
python run_adept.py quickcheck
python run_adept.py phenotype --help
python run_adept.py calculate-pp --help
python run_adept.py run --config config_templates/hcu_vcf.template.json --manifest-only
```

The final command is a template example only. Replace all placeholder paths and trait names before use.

## 3. Main components

| Component | Location | Purpose |
|---|---|---|
| Web workspace | `app.py` | Project setup, file intake, workflow guidance, execution and output review |
| Genomic engine | `mating_engine/` | Existing genotype processing, kernel, screening, calibration and allocation routines |
| Image phenotyping | `image_phenotyping/` | Segmentation inference, ROI masks and %PP calculation |
| Training runners | `image_phenotyping/training_runners/` | Final handoff runners and seed-specific launch scripts |
| Research reproducibility | `research_reproducibility/` | Standalone analysis source retained for reference; not auto-run by the UI |
| Configuration templates | `config_templates/` | Explicit, editable input and protocol settings |
| Tests | `tests/` | Lightweight synthetic and import checks |
| Documentation | `docs/` | Architecture, inputs, statistical protocol and implementation limits |

## 4. Image phenotyping

The final image-training runners for seeds 42 and 123 are taken from the 2026-12-12 handoff archive. The seed-1024 runner and its model-specific launch scripts are retained in `image_phenotyping/training_runners/seed1024/`.

The inference path loads a user-supplied compatible checkpoint and predicts the inner-shell ROI. %PP is calculated using the documented inclusive RGB limits:

- R: 60–160
- G: 30–70
- B: 60–130

`%PP = 100 × purple pixels inside the predicted ROI / all pixels inside the predicted ROI`.

An empty ROI is flagged as `EMPTY_ROI`; it is not converted to a biological zero. Image filename stems are used as sample IDs. Users must verify exact correspondence with genotype IDs before merging the derived phenotype.

Install the optional image stack when needed:

```bash
pip install -r requirements-segmentation.txt
```

The `full` architecture requires a PyTorch/CUDA-compatible `mamba-ssm` installation. The package does not include study images, masks, or trained model weights.

## 5. Genomic analysis

The interface builds an explicit JSON configuration and can generate an input/capability preflight manifest before a full run. The current orchestration driver is retained from the existing ADEPT source package, with conservative default settings aligned to the final study protocol where supported.

Important settings in the current templates include:

- 80% development / 20% held-out test split;
- 20 repeated development partitions;
- 80% positive-partition threshold;
- 10,000 bootstrap replicates for the existing marginal-bootstrap interface;
- 100 conditional calibration replicates per target–scenario cell when calibration is explicitly enabled;
- `MULT_t` as the primary epistatic kernel;
- single-trait analysis and no multi-trait allocation.

The standalone 33-contrast joint max-T reproducibility source is retained in `research_reproducibility/genetic/`. The current web interface does not silently launch the 20,000-replicate joint max-T analysis. The separate source must be run with its required study inputs and environment when that analysis is needed.

## 6. Biological mating safeguards

The integrated mating path requires both:

1. a separate breeding-candidate genotype panel; and
2. an explicit sex-assignment file.

ADEPT will not fabricate sire/dam labels or arbitrarily divide an unsexed population. The current integrated path exposes exploratory single-trait allocation only. Multi-trait selection-index allocation is not implemented and is refused rather than approximated.

## 7. Data privacy and repository hygiene

- No study genotype, phenotype, shell image, annotation mask, model checkpoint, or private analysis output is bundled.
- Runtime uploads and results are stored under `workspace/`.
- `.gitignore` excludes workspace data, checkpoints, caches, logs, and common large data formats.
- Do not commit identifiable or unpublished study data to a public GitHub repository.

## 8. Versioning

This preview is an independent successor package assembled from the previous source-only release and later final handoff files. The original v1.1.0 archive should be retained separately. Do not overwrite the previous GitHub repository until this preview has been reviewed.

See:

- `docs/IMPLEMENTATION_STATUS.md`
- `docs/STATISTICAL_PROTOCOL.md`
- `docs/INPUT_CONTRACT.md`
- `docs/IMAGE_PHENOTYPING.md`
- `docs/SYSTEM_ARCHITECTURE.md`
- `docs/AGENT_WORKFLOW.md`
- `docs/GITHUB_UPLOAD.md`
