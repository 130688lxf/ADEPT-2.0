# Changelog

## 2.0.0-preview.3 — Guided scientific workspace and vector illustration refresh

- Removed the previous assistant-generated photographic/banner assets; only the two original user-provided mussel photographs remain in the photo asset directory.
- Preserved the two user photographs at their original pixel dimensions and displayed them with intrinsic aspect ratio and `object-fit: contain` to prevent stretching or cropping.
- Added original vector illustrations for rice, Duroc pig, cattle, DNA, data upload, and reporting. The cattle illustration is explicitly decorative and does not imply a supported cattle analysis workflow.
- Reworked the Overview into branded hero, quick actions, readiness metrics, five module cards, species/research-context illustrations, and a six-step workflow strip.
- Reorganised Data Intake into four guided tabs: Phenotype, Genotype, Breeding inputs, and Validate data. Added CSV template downloads, accepted-format guidance, status feedback, and ID-matching summaries.
- Reorganised Image Phenotyping into Upload & configure and Results & merge tabs, with explicit checkpoint and image-archive guidance.
- Refined the sidebar, tabs, upload dropzones, buttons, cards, hover states, and restrained motion effects. Added reduced-motion support.
- Updated UI asset tests, provenance notes, theme configuration, and documentation.
- No scientific analysis, model training, calibration, bootstrap, max-T, SNP discovery, or mating optimisation was rerun for this interface-only update.

## 2.0.0-preview.2 — Pearl / biotech interface refresh

- Redesigned the Streamlit workspace with a pearl-white, deep-teal, and nacre-violet visual system.
- Added a cinematic mussel-and-pearl hero banner, based on the user's shell reference image and generated as an illustrative interface asset.
- Integrated user-provided purple-nacre shell and pearl-insertion reference images into the sidebar, overview, data-intake, and image-phenotyping pages.
- Reorganized phenotype, genotype, breeding-candidate, and image/checkpoint upload areas into clearer visual cards.
- Added consistent page headers, section labels, metric cards, file-uploader styling, and responsive layout adjustments.
- Updated Streamlit image sizing calls to the current `width="stretch"` API.
- No genomic analysis, calibration, bootstrap, max-T, SNP discovery, or image-model training was rerun for this visual refresh.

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
