# Input Contract

## Phenotype table

- CSV format.
- First column: individual ID.
- Remaining columns: numeric phenotype traits.
- Every requested trait must exactly match a column header.
- IDs must match genotype sample IDs; ADEPT reports overlap but does not invent or rewrite IDs.

## Reference genotype input

### VCF / VCF.GZ

- VCF sample IDs must match the phenotype IDs.
- Phase separators are inspected. Phase-dependent gamete calculations require phased calls.
- If a separate breeding panel is supplied, marker identities and order must match the reference panel as required by the selected workflow.

### PLINK prefix

- Supply the prefix without `.bed`, `.bim`, or `.fam`.
- All three PLINK files must be present.
- The current PLINK loader also requires a GCTA-format phenotype file and the trait used to drive genotype-row filtering.

## Breeding-candidate panel and sex assignments

Biological mating allocation requires both a separate breeding-candidate genotype panel and an explicit sex-assignment CSV. The candidate IDs must match the breeding-panel VCF sample IDs. Recognised sex values include `M`/`F`, `male`/`female`, and `sire`/`dam`.

The current release refuses biological mating allocation when either input is missing. It does not divide an unsexed population into arbitrary parental groups.

## Genetic map and F1 records

These inputs affect what can be concluded about gamete simulation and prospective validation. Their absence is not silently repaired; the manifest states the resulting limitation and provenance.

## Image-based phenotype input and %PP

The image-phenotyping workflow accepts shell images and a selected trained segmentation checkpoint. It outputs a binary predicted inner-shell ROI mask and `phenotype_results.csv`.

- The `sample` field is derived from the image filename stem.
- The calculated phenotype column is `PP_percent`.
- `sample` must be checked against genotype individual IDs before the table is merged into genomic data.
- Images are converted to RGB and resized to 512 × 688 by default.
- Purple RGB bounds are inclusive: R 60–160, G 30–70, B 60–130.
- An empty ROI is flagged as `EMPTY_ROI` and has a missing %PP value, not zero.

## Existing SNP-pair per-fold results

The Advanced Results page accepts an existing per-pair/per-fold CSV for lightweight post-processing. Required fields are `trait`, `snp_i`, `snp_j`, `seed` or `fold`, and `d_vs_AGG` or `delta_pcc`. The five-of-five rule requires exactly five distinct evaluation folds with finite positive increments in all five. The increment must compare the pair-augmented model with the intended aggregate baseline (`A + D + MULT_t` for the manuscript's primary pair workflow). For formal interchromosomal MULT routing, the input must also include `type` and either `is_trans` or both chromosome columns. The importer does not discover pairs or fit models.
