# Input archive location for max-T reproducibility

The standalone source script expects three frozen prediction archives:

- `13_fixed_ci_duroc.zip`
- `13_fixed_ci_hcu.zip`
- `13_fixed_ci_rice.zip`

These archives contain individual-level prediction and phenotype records and are intentionally not redistributed in this public software package. Place the authorised archives in this directory before explicitly running the 20,000-replicate script. The already-computed aggregate results are supplied in `../results/` and can be reviewed in the ADEPT interface without rerunning the bootstrap.

The script does not refit genomic models. It resamples the frozen prediction records according to the documented method. Running it is optional and may require substantial memory and CPU time.
