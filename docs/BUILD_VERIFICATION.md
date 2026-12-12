# ADEPT 2.0.0 Build Verification

## Checks performed

- Python source compilation: passed.
- Unit tests: 17 passed.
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

The Streamlit package is listed in `requirements-ui.txt`; the build environment used for this packaging pass did not have Streamlit installed, so the app source was syntax-compiled but the browser interface was not launched interactively here. Install the documented UI dependencies before starting the application.
