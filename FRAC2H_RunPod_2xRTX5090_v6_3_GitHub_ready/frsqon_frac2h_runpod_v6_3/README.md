# FRAC-2H v6.3 for RunPod: 2x RTX 5090

This repository runs the full FRAC-2H WikiText-103 confirmatory experiment on a
single RunPod pod with two RTX 5090 GPUs. It is a classical neural-network
vocabulary representation/compression experiment inspired by the FR-SQON
research program.

## Why the two GPUs run independent jobs

The protocol contains 9 teacher runs, 10 validation-screen runs, and 77
confirmatory model/seed runs. These jobs are independent. The scheduler assigns
one complete run to GPU 0 and another complete run to GPU 1.

This is intentionally **not DDP**. DDP would change the effective global batch or
require splitting the locked batch between devices. Job-level parallelism keeps
all scientific quantities inside every run unchanged:

- batch size: `32`;
- gradient accumulation: `2`;
- teacher optimizer steps: `3000`;
- screen optimizer steps: `450`;
- final optimizer steps: `2400`;
- screen prefit steps: `120`;
- final prefit steps: `300`.

The second GPU therefore reduces total matrix wall time without changing a
model's optimizer trajectory or token budget.

## Two-command launch

After pushing this repository to GitHub, replace `OWNER/REPOSITORY` below.

### 1. Clone and install

```bash
git clone https://github.com/OWNER/REPOSITORY.git /workspace/frsqon-frac2h && cd /workspace/frsqon-frac2h && bash scripts/install_runpod.sh
```

The installer creates an isolated environment at
`/workspace/venvs/frsqon-frac2h`, installs the official PyTorch 2.12.1 CUDA 13.0
wheel, verifies both GPUs and `sm_120`, installs this project, and runs the test
suite.

### 2. Run the complete experiment

```bash
cd /workspace/frsqon-frac2h && bash scripts/run_all.sh
```

The command stays attached to the terminal and streams prefixed output from both
GPUs. Use SSH for a long-running foreground session. A detached alternative is:

```bash
cd /workspace/frsqon-frac2h && bash scripts/run_detached.sh
```

## Monitoring

From another terminal:

```bash
cd /workspace/frsqon-frac2h && bash scripts/status.sh
```

For a live GPU view:

```bash
watch -n 2 nvidia-smi
```

For a continuously refreshed status screen:

```bash
cd /workspace/frsqon-frac2h && bash scripts/watch_status.sh
```

To follow the most recent master log:

```bash
cd /workspace/frsqon-frac2h && bash scripts/tail_logs.sh
```

Worker logs are stored by stage under:

```text
/workspace/frsqon_runs/frsqon_frac2h_wikitext103_runpod_v6_3/orchestrator_logs/
```

## Persistent paths

```text
/workspace/frsqon_data/       downloaded and encoded WikiText-103
/workspace/frsqon_runs/       teachers, screen, confirmatory runs, logs, reports
/workspace/frsqon_artifacts/  final ZIP, SHA-256 sidecar and archive metadata
```

Set `FRSQON_WORKSPACE` when the RunPod volume is mounted elsewhere. A Russian quick-start is available in [`RUNPOD_QUICKSTART_RU.md`](RUNPOD_QUICKSTART_RU.md).

## Fixed requested flags

The defaults are locked to:

```text
FRSQON_FORCE_RETRAIN=false
FRSQON_SAVE_RESUME_CHECKPOINTS=false
FRSQON_ARCHIVE_RESUME_CHECKPOINTS=false
```

A valid completed run is verified and skipped on rerun. A partial or
configuration-mismatched run is moved to `quarantine` and restarted. Since
resume optimizer checkpoints are disabled, interruption during one model loses
only that model's current run; completed runs are retained.

## Optional environment settings

Edit `configs/runpod_2x_rtx5090.env` or export variables before launch.

```bash
export FRSQON_WORKSPACE=/workspace
export FRSQON_GPU_IDS=0,1
export FRSQON_MAX_PARALLEL_RUNS=2
export FRSQON_DTYPE=float16
export FRSQON_DATA_SOURCE=/workspace/datasets/wikitext-103-raw-v1.zip  # optional
```

`float16` is the default for direct continuity with v6.2. Using `bfloat16` is
supported, but it is a protocol amendment and should not be mixed with FP16
runs in the same confirmatory comparison.

## Dry run

This verifies PyTorch, both GPUs, Blackwell architecture support, settings and
the test suite without downloading WikiText or starting training:

```bash
bash scripts/run_all.sh --dry-run
```

## Outputs

After successful completion:

```text
/workspace/frsqon_runs/frsqon_frac2h_wikitext103_runpod_v6_3/analysis/FINAL_REPORT.md
/workspace/frsqon_artifacts/frsqon_frac2h_wikitext103_runpod_v6_3_complete_artifact.zip
/workspace/frsqon_artifacts/frsqon_frac2h_wikitext103_runpod_v6_3_complete_artifact.zip.sha256
```

Build-time validation details are recorded in [`VALIDATION.md`](VALIDATION.md), and infrastructure changes are listed in [`RELEASE_NOTES.md`](RELEASE_NOTES.md).

The archive contains source snapshots, protocol locks, model weights, exact
validation/test block losses, run logs, cold/warm inference measurements,
statistical outputs, figures and a per-file SHA-256 manifest. Raw WikiText and
large encoded `.bin` files are not duplicated in the archive; verified
manifests, tokenizer, frequency array and relation candidates are included.

## Scientific safeguards

- architecture selection uses only train/validation and two screening seeds;
- seven disjoint confirmatory seeds are untouched until the final lock;
- all final models use the same fixed step, batch and token budgets;
- test metrics are unavailable to screening;
- negative relation edges exclude observed positive-NPMI pairs;
- observer comparisons use multiplicity-adjusted seed-level inference;
- final analysis is blocked unless all 77 runs pass the integrity audit;
- the primary result is a neutral Boolean `primary_pareto_success`, not a
  predeclared discovery claim.
