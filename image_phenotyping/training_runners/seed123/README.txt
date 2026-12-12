Seed 123: activate the same Python environment used for seed 42.
Extract all files together, cd into the extracted directory, then run one command at a time.
Original seed-42 shell files were not supplied; these wrappers use the Python runner defaults (image /data/lxf/old, mask /data/lxf/new). Match any non-default options used previously. Extra CLI arguments can be passed after the shell filename.
Training seed 123; test and fold split seeds 42. Output: revision_seed123_results next to scripts.

bash run_01_deeplabv3_seed123.sh
bash run_02_unet_seed123.sh
bash run_03_unet_ffe_seed123.sh
bash run_04_unet_mamba_seed123.sh
bash run_05_unet_acpm_seed123.sh
bash run_06_unet_acpm_ffe_seed123.sh
bash run_07_unet_acpm_mamba_seed123.sh
bash run_08_unet_ffe_mamba_seed123.sh
bash run_09_full_seed123.sh
bash run_10_attention_seed123.sh
bash run_11_smp_unet_resnet34_seed123.sh
bash run_12_smp_deeplabv3plus_resnet50_seed123.sh
bash run_13_segformer_b4_seed123.sh
