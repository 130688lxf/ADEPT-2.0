# Joint max-T reference analysis

This folder contains the standalone reproducibility source and the frozen aggregate output from the ADEPT manuscript's 33-contrast joint, two-sided studentized max-T bootstrap.

## Frozen results

`results/joint_maxT_33_contrasts.csv` is the result table displayed in the ADEPT web interface. Its metadata records 20,000 bootstrap replicates, random seed 20261206, a 33-contrast family, and a 95% max-T critical value of approximately 3.201834.

**These are archived results from the manuscript study populations. They are not recalculated for a new user dataset and must not be transferred to another population.** They are also not, by themselves, the final component-admission decision: the manuscript's decision rule additionally requires the positive mean predictive increment and the 16/20 development-partition stability criterion.

## Reproducibility source

`code/adept_13_joint_maxT.py` is retained for users who have authorised copies of the frozen input archives. The archives are not included because they contain individual-level study records. See `source_archives/README.md`.

No max-T bootstrap was rerun during this software integration.
