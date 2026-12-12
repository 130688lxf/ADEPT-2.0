# ADEPT 2.0 System Architecture

## Integrated workflow

```text
Project workspace
      |
      +--> Phenotype CSV / VCF or PLINK / optional breeding panel and sex file
      |          |
      |          v
      |     Input inspection and sample-ID checks
      |
      +--> Shell image ZIP + trained checkpoint
                 |
                 v
          Segmentation inference
                 |
                 v
          Binary inner-shell ROI mask
                 |
                 v
          %PP quantification
                 |
                 v
          phenotype_results.csv
                 |
                 +---- user confirms exact sample-ID correspondence
                               |
                               v
                      Genomic workflow configuration
                               |
                               v
                      Existing trait-wise engine
                               |
                 +-------------+--------------+
                 |             |              |
             Capability     Calibration     Screening
              checks        (opt-in)        and decisions
                 |             |              |
                 +-------------+--------------+
                               |
                               v
                     Optional single-trait allocation
                               |
                               v
                     Results, logs, CSV and reports
```

## Main modules

| Module | Responsibility |
|---|---|
| `app.py` | Local Streamlit interface and workflow orchestration |
| `run_adept.py` | Command-line entry point |
| `image_phenotyping/` | Segmentation inference, ROI processing and %PP calculation |
| `image_phenotyping/revision_segmentation_runner_seed42_allmodels.py` | Final seed-42 training/evaluation runner from the latest handoff |
| `image_phenotyping/revision_segmentation_runner_seed123_allmodels.py` | Final seed-123 training/evaluation runner from the latest handoff |
| `image_phenotyping/training_runners/seed1024/` | Seed-1024 training runner and model launch scripts |
| `mating_engine/mateagent.py` | Existing single-trait analysis and decision orchestration |
| `mating_engine/mateagent_manifest.py` | Input inventory, capability checks and provenance rules |
| `mating_engine/mussel_pipeline.py` | Mussel genotype/haplotype and allocation helper workflow |
| `mating_engine/pig_epik_pipeline_v6.py` | Pig genotype coding, relationship and epistatic feature workflow |
| `mating_engine/focal_pair_*.py` | Candidate-pair validation helpers |
| `research_reproducibility/genetic/` | Standalone joint max-T reproducibility source |

## Data and identity boundaries

- Image sample IDs are derived from image filename stems.
- Genotype sample IDs are read from VCF headers or PLINK FAM files.
- Phenotype IDs are read from the first phenotype-table column.
- The interface reports exact ID overlap; it does not silently rewrite identifiers.
- Biological mating requires a separate breeding-candidate genotype panel and an explicit sex-assignment table.

## Execution boundary

The UI is a local orchestration layer. It invokes the existing Python modules using explicit paths and JSON configuration. The standalone max-T and detailed SNP-pair workflows are not automatically launched by the UI in this preview release.
