# GitHub and RunPod checklist

## Publish the repository

From the unpacked project directory:

```bash
git init
git add .
git commit -m "FRAC-2H v6.3 RunPod 2x RTX 5090 pipeline"
git branch -M main
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

The repository intentionally excludes datasets, virtual environments, logs,
checkpoints and generated artifacts.

## Deploy the pod

1. Deploy one RunPod pod with 2x RTX 5090 and at least 80 GB storage.
2. Confirm that `/workspace` is the persistent mount, or edit
   `configs/runpod_2x_rtx5090.env`.
3. Connect through SSH for a foreground long-running session, or use
   `scripts/run_detached.sh`.
4. Clone/install with the first command in `README.md`.
5. Run `bash scripts/run_all.sh --dry-run` once if you want a hardware-only
   validation before downloading WikiText-103.
6. Start the full experiment with `bash scripts/run_all.sh`.
7. Monitor with `bash scripts/watch_status.sh` in a second SSH terminal.
8. Do not terminate the pod until the final artifact has been copied from
   `/workspace/frsqon_artifacts` or synchronized to persistent storage.

Re-running `scripts/run_all.sh` is safe: valid runs are skipped after config,
hash, metric and exact step-count checks. Invalid or partial directories are
moved to `quarantine` before that run is restarted.
