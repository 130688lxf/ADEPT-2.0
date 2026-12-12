# Implementation and Verification Status

## Release identity

- Version: `2.0.0-preview.1`
- Type: initial integrated prototype
- User interface: English
- Primary goal: carry forward existing research code and expose the main workflows through one local web workspace.

## Included

- Existing single-trait genomic orchestration driver and capability/provenance manifest.
- Existing genotype processing, additive/dominance/epistatic kernel, screening, calibration, and allocation helpers.
- Conservative default configuration values aligned to the final manuscript where the existing driver exposes matching parameters.
- A Streamlit workspace for project setup, uploads, input checks, preflight manifest generation, explicit analysis launch, and output review.
- Final seed-42 and seed-123 image segmentation runners from the 2026-12-12 handoff archive.
- Seed-1024 runner and model-specific shell launchers from the handoff archive.
- Checkpoint-based inference and %PP calculation.
- Standalone joint max-T reproducibility source retained separately from the interactive driver.
- English documentation, configuration templates, launch scripts, and synthetic tests.
- Biological mating safeguards: a separate breeding panel and explicit sex assignments are required; the engine does not fabricate parental sex groups.

## Not claimed as complete

- The web interface is an orchestration layer around existing research scripts; it does not reimplement every manuscript analysis in a single unified engine.
- The 33-contrast joint max-T analysis is retained as a standalone reproducibility script and is not automatically executed by the web interface.
- The complete SNP-pair discovery and five-fold validation pipeline is not yet fully orchestrated from the web interface.
- Multi-trait selection-index allocation is not implemented and is not approximated.
- Prospective F1 validation requires the appropriate independent family data and a separately validated workflow.
- End-to-end inference using the user's trained Full checkpoint has not been run in this packaging environment.
- The complete 1,033-image dataset, all reference masks, and all final model checkpoints were not available in the handoff package; the software therefore does not bundle them.
- The Full Mamba2 model requires a compatible PyTorch/CUDA/Mamba installation and a matching checkpoint.
- No universal species validation is claimed. Input-format compatibility alone does not establish biological validity for a new species or population.

## Lightweight packaging checks

The package is prepared for static syntax compilation and source inventory checks only. No large-scale calibration, bootstrap, max-T, genotype, image-training, or inference computation is launched during packaging. Previously completed research runs are not repeated.

## Recommended next development steps

1. Review the UI and file contracts with the project team.
2. Confirm the exact final genetic engine files to be promoted from the research working directories.
3. Wire the standalone SNP-pair and joint max-T workflows into a task manager without changing their statistical definitions.
4. Add persistent run records and resumable execution.
5. Validate the Full checkpoint inference on a small, user-selected image subset in the target CUDA environment.
6. Add integration and regression tests against archived expected outputs before declaring a stable public release.
