# Changelog

## 2.0.0 — Initial integrated release

- Added an English Streamlit workspace for project setup, data intake, image phenotyping, genomic workflows, advanced results, output review, and report generation.
- Carried forward existing genomic research modules without repeating large calibration, bootstrap, max-T, or training runs.
- Retained the final seed-42, seed-123, and seed-1024 image-segmentation runners from the 2026-12-12 handoff package.
- Added the frozen 33-contrast joint max-T aggregate result table and metadata as a read-only reference; the 20,000-replicate analysis is not rerun by the interface.
- Added a five-fold SNP-pair result post-processor for completed per-pair/per-fold CSV files.
- Added English Markdown and HTML project report generation from existing workspace outputs.
- Strengthened %PP sample-ID matching: partial merges require explicit confirmation and the original phenotype file remains unchanged.
- Added CLI commands for pair-result post-processing and report generation.
- Added lightweight tests for pair retention, frozen max-T integrity, and report generation.
- No large-scale calibration, bootstrap, max-T, model fitting, SNP discovery, image training, or full-checkpoint inference was run during this integration pass.
