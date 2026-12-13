# Implementation and Verification Status

## Release identity

- Version: `2.0.0-preview.2`
- Type: initial integrated research-software release
- Interface and documentation: English
- Visual design: pearl-white / deep-teal / nacre-violet theme with local mussel and pearl imagery
- Execution model: local Streamlit workspace plus command-line tools

## Integrated in this preview

- Existing ADEPT trait-wise genomic orchestration, capability checks, provenance manifest, kernel and allocation helpers.
- English Streamlit workspace for project creation, data intake, image phenotyping, genomic preflight/run, advanced results, output review, and project reporting.
- Refreshed interface with a pearl-themed hero banner, local shell / pearl imagery, clearer page headers, upload cards, metric cards, and responsive styling. Decorative AI-generated imagery is explicitly documented as non-scientific.
- Final image-segmentation runners from the 2026-12-12 handoff: seed 42, seed 123, and seed 1024. The seed-specific runner files were copied from the final handoff package, not from earlier draft runners.
- Checkpoint-based inference and the documented %PP calculation using inclusive RGB bounds R 60–160, G 30–70, B 60–130.
- Exact sample-ID merge checks for image-derived %PP. Partial merges require explicit user confirmation; the original phenotype table is never overwritten.
- Frozen manuscript 33-contrast joint max-T result table and metadata, displayed read-only. The 20,000-replicate bootstrap is not rerun during installation, testing, or UI display.
- Standalone max-T reproducibility source. Individual-level input archives are not redistributed; users must supply authorised copies to run the script.
- SNP-pair per-fold result post-processor implementing the fixed five-of-five positive predictive-increment rule. It does not refit models or rerun candidate nomination.
- English Markdown/HTML project report generation from existing workspace outputs.
- Biological mating safeguards: a separate breeding-candidate panel and explicit sex assignments are required. Multi-trait allocation is refused rather than approximated.

## Explicit limitations

- The current interface is an orchestration and review layer around existing research modules; it is not a fully validated commercial platform or a universally validated species-independent system.
- The archived max-T table applies only to the original manuscript populations. It must not be used as an inferential result for a new population. For a new dataset, new fitted prediction archives and the corresponding analysis are required.
- The final component-admission rule requires the combination of positive mean predictive increment, at least 16/20 positive development partitions, and a positive simultaneous max-T lower confidence bound. The max-T table displayed in the interface is only one part of this rule.
- SNP-pair processing in the interface summarises an existing per-pair/per-fold CSV. Full candidate discovery and model fitting remain a separate, explicitly initiated research workflow; they are not launched by default.
- Five-of-five pair retention is predictive prioritisation, not pair-level statistical significance or FDR control. Formal routing additionally depends on trait-level aggregate epistasis admission.
- The Full Mamba2 model requires a compatible PyTorch/CUDA/Mamba environment and a matching user-supplied checkpoint. Model weights and study images are not bundled.
- The complete 1,033-image study dataset, masks, and all trained checkpoints are not included.
- The manuscript Arabidopsis FRI × FLC locus-specific interaction analysis is not exposed as a generic trait-wise workflow in this release.
- Prospective F1 validation requires the independent family records and remains a separate workflow.
- Multi-trait selection-index allocation is not implemented.
- A software license has not been selected in this package. Public repository visibility does not by itself grant reuse rights; the authors should select a license after confirming code ownership and third-party obligations.

## Lightweight verification performed for this package

- Python source compilation.
- Unit tests for the five-fold SNP-pair post-processor.
- Integrity checks for the frozen 33-contrast max-T table and metadata.
- Unit test for Markdown/HTML project report generation.
- Existing synthetic smoke tests for genomic module imports, NOIA coding, haplotype conversion, and %PP calculation.
- Static review of app navigation and CLI parser.

No large-scale calibration, 20,000-replicate bootstrap, genomic model fitting, SNP discovery, image training, or full-checkpoint inference was run during this integration pass.
