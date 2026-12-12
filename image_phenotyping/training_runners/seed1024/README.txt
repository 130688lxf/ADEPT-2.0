ADEPT seed 1024: 13 PyTorch model configurations

This runner was derived from the seed-123 training source while preserving the network, loss, training, evaluation, and metric logic.

- Training seed: 1024.
- Frozen test and five-fold split seeds: 42.
- Dataset expectation: 1,033 paired images and masks.
- Input size: 512 x 688.
- Batch size: 2.
- Maximum epochs: 150.
- Learning rate and weight decay: 1e-4.
- No model weights or training data are included.

Use the same Python/PyTorch environment as the seed-42/seed-123 runs. The SegFormer runner may reuse a local model snapshot if configured through `SEGFORMER_MODEL_DIR`.

Run one model at a time on a shared GPU. Example:

```bash
bash run_09_full_seed1024.sh --smoke-test
bash run_09_full_seed1024.sh
```

To run all 13 configurations sequentially, use `bash run_all_seed1024.sh`. Match any non-default training arguments used in earlier runs. Check available disk space before training because checkpoints and logs can be large.

This runner is provided for research reproduction and development. It was not executed on the target GPU during this package assembly.
