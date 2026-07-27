# FRAC-2H v6.3 RunPod release notes

This release converts the v6.2 Kaggle notebook into a GitHub-ready Python
repository and a resumable RunPod pipeline for a pod with two RTX 5090 GPUs.

## Infrastructure changes

- removed Kaggle path assumptions;
- persistent data, runs and artifacts live below `/workspace` by default;
- fixed all teacher, screening, final and prefit step counts;
- removed hardware-dependent `bounded_steps(...)` behavior;
- added two-GPU independent-job scheduling with fail-fast stage handling;
- added prefixed live console output, per-task logs, status JSON and monitoring scripts;
- added a one-command installer and a one-command full launch;
- pinned the GPU framework installer to the official PyTorch 2.12.1 CUDA 13.0 wheel;
- added Blackwell `sm_120`, VRAM and FP16 hardware checks;
- added a mixed-precision preflight for all 11 final model families;
- preserved the requested no-force-retrain and no-resume-checkpoint defaults.

## Reliability changes

- valid completed runs are verified and skipped;
- partial or mismatched runs are quarantined instead of overwritten;
- a failed stage stops submitting new expensive jobs;
- audit failures produce an inspectable table instead of masking the original problem with a secondary missing-column exception;
- WikiText source provenance is preserved across reruns, keeping protocol hashes stable;
- all output paths, source hashes, Git metadata, fixed budgets and exact hardware are recorded in protocol locks and the final artifact.
