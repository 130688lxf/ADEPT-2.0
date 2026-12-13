# ADEPT 2.0 Preview.3 — UI Refresh Notes

## Visual direction

- Deep-indigo and pearl-violet identity with cool-blue and restrained teal accents.
- User-provided shell photography is preserved at original pixel dimensions and displayed without geometric distortion or cropping.
- No assistant-generated photographic/banner assets are bundled.
- Original vector illustrations provide consistent crop/livestock/genomics visual cues without implying additional analysis capabilities.
- Buttons, tabs, upload zones, status cards, and workflow steps share a consistent visual language with restrained hover/fade motion and reduced-motion support.

## Image inventory

### User-provided photographs
- `assets/images/user_purple_nacre_shell.png` — original 795 × 571 px user image.
- `assets/images/user_mussel_pearl_composite.png` — original 432 × 384 px user image.

### Original vector illustrations
- `assets/illustrations/rice.svg`
- `assets/illustrations/pig.svg`
- `assets/illustrations/cattle.svg`
- `assets/illustrations/dna.svg`
- `assets/illustrations/upload.svg`
- `assets/illustrations/report.svg`

All are interface-only. They are not model inputs, training data, validation data, or biological evidence. The cattle illustration is decorative only.

## Interface changes

- Overview: hero, quick navigation actions, readiness metrics, five module cards, species/research-context gallery, and six-step workflow.
- Data Intake: four tabs for phenotype, genotype, breeding inputs, and validation; CSV templates and input guidance included.
- Image Phenotyping: separate upload/configuration and results/merge tabs; checkpoint and archive requirements made explicit.
- Global styling: refreshed sidebar, buttons, tabs, upload zones, cards, metrics, and status states.

## Scientific scope

This is a presentation-layer update. Existing scientific methods, parameter defaults, model architectures, and decision rules were not changed. No large calibration, bootstrap, max-T, SNP discovery, image training, or mating analysis was run.
