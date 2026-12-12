# Changelog

## 2.0.0-preview.1

- Added an English Streamlit workspace for project setup, data intake, image phenotyping, genomic workflow configuration, preflight checks, and output review.
- Carried forward the existing ADEPT genomic research modules without repeating large calibration, bootstrap, max-T, or training runs.
- Replaced the packaged seed-42 and seed-123 segmentation training runners with the versions recorded in the 2026-12-12 final handoff manifest.
- Added the seed-1024 runner and seed-specific training launchers from the final handoff archive.
- Retained the standalone 33-contrast joint max-T reproducibility source separately from the web workflow.
- Updated exposed orchestration defaults to the final study settings where supported by the existing driver.
- Disabled allocation by default and added safeguards requiring a separate breeding panel and explicit, complete sex assignments.
- Added English documentation, protocol references, input templates, and GitHub publishing instructions.
- Performed lightweight static syntax and configuration checks only; no large-scale scientific computation was repeated.
