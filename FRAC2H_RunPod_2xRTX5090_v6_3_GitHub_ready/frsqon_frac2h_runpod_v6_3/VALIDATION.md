# FRAC-2H v6.3 RunPod validation record

## Target configuration

- one RunPod pod;
- two visible NVIDIA RTX 5090 GPUs (`sm_120`), normally about 32 GiB each;
- 234 GB host RAM and 30 vCPU in the supplied pod configuration;
- `/workspace` as the default persistent work path;
- two concurrent independent single-GPU workers.

The orchestrator intentionally uses job-level parallelism instead of DDP. Each
scientific model/seed run remains on one GPU and keeps the same optimizer path,
batch size, accumulation count, step count and seed.

## Locked work budget

| Stage | Optimizer steps | Prefit steps | Batch | Accumulation |
|---|---:|---:|---:|---:|
| Teacher | 3000 | 0 | 32 | 2 |
| Validation screen | 450 | 120 | 32 | 2 |
| Confirmation | 2400 | 300 for teacher-factorized students; 0 where inapplicable | 32 | 2 |

The requested flags are false by default:

```text
FORCE_RETRAIN
SAVE_RESUME_CHECKPOINTS
ARCHIVE_RESUME_CHECKPOINTS
```

## Validation completed in the build environment

- all Python modules compiled successfully;
- every shell script passed `bash -n`;
- source test suite: **16 passed**;
- model-family forward/backward smoke tests passed;
- prior FP16 geometric-gradient and adaptive-tier dtype regressions remain covered;
- RunPod settings and fixed budgets are unit-tested;
- TrainConfig JSON round-trip is unit-tested;
- scheduler fail-fast behavior is unit-tested;
- dataset-manifest rerun idempotency is unit-tested;
- the complete final run plan was generated statically: **77 unique runs = 11 models x 7 confirmatory seeds**;
- every generated final configuration validated with `max_steps=2400`, `batch_size=32`, accumulation `2`, and resume checkpoints disabled;
- a wheel was built successfully and its core modules were imported from an isolated target directory.

## RunPod checks performed automatically before training

The installer and `--dry-run` preflight verify:

- CUDA availability;
- two visible GPUs;
- CUDA runtime build at least 12.8;
- compiled `sm_120` support;
- at least 24 GiB memory per configured GPU;
- finite FP16 matrix multiplication on both GPUs;
- the full CPU test suite.

Before the 77-run confirmatory matrix, the pipeline also performs an actual
mixed-precision forward/backward and cold/warm exact-logit cache check for all
11 final model families on the pod GPUs.

## Validation boundary

The full WikiText-103 experiment was not executed in the build environment,
because it does not expose the target two-GPU RunPod hardware. The repository
therefore does not claim completed scientific results. Hardware-dependent
validation is intentionally fail-closed and executes on the target pod before
any confirmatory training.
