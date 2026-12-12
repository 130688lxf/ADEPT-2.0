# ADEPT Workflow Assistant

The initial ADEPT assistant is a lightweight, rule-based guide embedded in the Streamlit interface. It uses the current project state and documented module boundaries to recommend the next workflow step.

It can guide users through:

1. Required phenotype and genotype inputs.
2. Sample-ID and trait-column checks.
3. Image checkpoint requirements and %PP extraction.
4. Preflight manifest generation.
5. Calibration settings and the meaning of `UNCALIBRATED` results.
6. Biological mating prerequisites.
7. Result and log inspection.

The assistant does not create statistical values, infer missing genotypes, fabricate parental sex, select an unimplemented multi-trait method, or silently modify model decisions. It does not require an external language-model API key.
