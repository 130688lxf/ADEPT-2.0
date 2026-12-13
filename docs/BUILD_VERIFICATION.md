# ADEPT 2.0.0 Preview.2 Build Verification

## Checks performed

- Python source compilation: passed.
- UI asset bundle: four local WebP assets present; image provenance and decorative-only scope documented.
- Streamlit styling uses the current `width="stretch"` image sizing API.
- Unit tests: 20 passed, including interface asset and provenance checks.
- Core dependency doctor: NumPy, pandas, SciPy, scikit-learn, and Matplotlib detected.
- Frozen max-T reference integrity: 33 contrasts, 20,000 bootstrap replicates in metadata, archived critical value verified.
- SNP-pair post-processing: synthetic tests cover five-of-five retention, negative increments, incomplete folds, duplicate folds, chromosome-label normalisation, missing trans evidence, and MULT-only formal routing.
- Report generation: Markdown and HTML outputs generated from a temporary synthetic project.
- CLI help checks: `doctor`, `pair-summary`, `report`, and the standalone max-T source `--help` succeeded.

## Checks deliberately not performed

- No conditional calibration simulations.
- No 10,000- or 20,000-replicate bootstrap or max-T rerun.
- No genotype-level model fitting or SNP candidate discovery.
- No image training or full-checkpoint inference.
- No biological mating run.

The Streamlit package is listed in `requirements-ui.txt`. The build environment used for this visual-refresh packaging pass did not have Streamlit installed, so the app source was syntax-compiled and its UI assets were checked, but the browser interface was not launched interactively here. The user has already confirmed that Streamlit starts locally; after replacing the project files, restart the app to inspect the refreshed layout.


## Preview.3 interface refresh verification

- Python syntax compilation: passed.
- Lightweight test suite: 20 passed.
- User-provided photograph dimensions: verified as 795 × 571 px and 432 × 384 px; files retained without resampling.
- Legacy generated photographic assets: removed from `assets/images/`.
- Original vector illustration assets: six SVG files present and XML-parseable.
- Full browser rendering was not exercised in the build container because Streamlit is not installed in that environment; the package declares the Streamlit UI dependency and should be visually confirmed on the user's local installation.
- No large-scale scientific analysis, calibration, bootstrap, max-T, SNP discovery, model training, or mating optimisation was run.
