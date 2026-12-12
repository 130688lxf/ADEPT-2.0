# Advanced Results: Joint max-T and SNP-Pair Processing

## 1. Joint max-T reference results

The Advanced Results page loads the frozen 33-contrast joint max-T result table generated for the ADEPT manuscript study populations. It does not rerun the bootstrap. The displayed metadata records 20,000 replicates, random seed 20261206, and the 95% max-T critical value.

These archived results are population-specific. They are not a reusable threshold, calibration curve, or inferential result for a new user dataset. The max-T table alone is not the complete component-admission decision: the final manuscript rule also requires a positive mean predictive increment and at least 16 of 20 positive development partitions.

The original individual-level prediction archives are not distributed in this public software package. The standalone source is retained under `research_reproducibility/genetic/code/`; authorised archives must be placed in `research_reproducibility/genetic/source_archives/` before a user explicitly reruns the reproducibility script.

## 2. SNP-pair result post-processing

The Advanced Results page accepts an existing per-pair/per-fold CSV and applies the five-of-five predictive retention rule. No SNP nomination, REML fit, cross-validation, or bootstrap is run by this post-processing step.

Required fields (case-insensitive aliases are accepted): `trait`, `snp_i`, `snp_j`, `seed` or `fold`, and `d_vs_AGG` or `delta_pcc`. The increment column must represent the paired predictive-correlation difference between the pair-augmented model and the intended aggregate baseline (`A + D + MULT_t` for the manuscript's primary pair workflow); do not import a CSV that uses a different baseline and label it as the manuscript result.

Optional fields: `type` (formal routing is restricted to `MULT` / `MULT_T`), `is_trans`, or `chr_i` and `chr_j` (formal interchromosomal routing requires explicit evidence).

A pair is marked `five_of_five_retained` only when exactly five distinct evaluation folds are present, all increments are finite, and all five increments are positive. The separate `formal_routing_eligible_pending_trait_gate` flag additionally requires a MULT-type pair and confirmed interchromosomal status.

This flag is still conditional on the trait-level aggregate epistatic component passing the separate ADEPT admission rule. Five-of-five retention is a predictive prioritisation criterion; it is not a SNP-level significance test and does not provide pair-level FDR control.

### Command line

```bash
python run_adept.py pair-summary --input path/to/per_pair_per_fold.csv --out path/to/pair_summary
```

## 3. English project report

The Run Center can generate Markdown and HTML reports from files already present in the current project workspace. The report inventories inputs and outputs and previews existing CSV/JSON files. It does not rerun analyses.

```bash
python run_adept.py report --project-root workspace/My_Breeding_Project
```
