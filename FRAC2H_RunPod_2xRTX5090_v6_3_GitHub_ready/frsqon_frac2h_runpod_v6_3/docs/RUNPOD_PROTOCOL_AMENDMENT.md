# RunPod protocol amendment: FRAC-2H v6.3

## Purpose

This amendment moves the v6.2 Kaggle/P100 experiment to a RunPod pod containing
two RTX 5090 GPUs. It changes execution infrastructure and fixes the amount of
optimization work. It does not change the model family, dataset, screening
seeds, confirmatory seeds, hypotheses or statistical decision rules.

## Locked changes

1. Dynamic `bounded_steps(...)` selection is removed.
2. Work budgets are fixed before any training:
   - teacher: 3000 optimizer steps;
   - confirmatory: 2400 optimizer steps;
   - screening: 450 optimizer steps;
   - confirmatory prefit: 300 steps;
   - screening prefit: 120 steps.
3. Batch size is fixed at 32 and gradient accumulation at 2.
4. Two GPUs execute two independent runs concurrently.
5. No DDP is used. Every run is a single-GPU process with one visible CUDA
   device, preserving its RNG, batch and optimizer semantics.
6. PyTorch is pinned to 2.12.1 with the official CUDA 13.0 wheel and `sm_120`
   support is verified before data preparation.
7. `FORCE_RETRAIN`, `SAVE_RESUME_CHECKPOINTS` and
   `ARCHIVE_RESUME_CHECKPOINTS` remain false.

## Consequence for interpretation

The fixed-budget RunPod results form one internally consistent confirmatory
experiment. They should not be pooled with runs using dynamic step counts,
different batch sizes or BF16 unless that combination is explicitly modelled
as a separate protocol amendment.
