# OmniEVIE & ViT Torch SDPA Optimization — Benchmark Scripts & Raw Logs

Supporting reproducers and raw outputs for vLLM PR #77429 (`perf/omnievie-vision-encoder`:
base `main` commit `f093833fa6`, Commit 1 `7531cd3172`, Commit 2 `860c1b214f`, and intermediate
pre-validation commit `ca7cc21924` used for standalone end-to-end runs).

> Note: Local home directory paths (`/home/<user>`) in raw log outputs have been sanitized to `/workspace`.

## Environment
- **GPU**: NVIDIA GeForce RTX 5070 Ti (16 GiB)
- **CUDA / PyTorch**: PyTorch `2.14.0+cu132`, Triton `3.8.0`
- **Python (all tests & benchmarks)**: `Python 3.14.4` (`.venv`)
- **Model**: `tencent/OmniEVIE-4B` (`bfloat16`)

## Directory Layout
- `scripts/`
  - `bench_clean_branch_compare.py` — Standalone (zero monkey-patch) `LLM.encode` benchmark & embedding parity checker run separately on `main` (`f093833fa6`) and the PR branch (`ca7cc21924`) with default `torch.compile` and piecewise CUDA graphs enabled (`15` uncached iterations after `4` warmup iterations).
  - `bench_omnievie.py` — Reproducible 3-way interleaved microbenchmark (`21` iterations, `6` warmup) on `860c1b214f` comparing `main` (`f093833fa6`), `Commit 1` (`7531cd3172` metadata only), and `Full PR` (`860c1b214f` metadata + batched SDPA), plus peak interpolation and full-forward memory in `MiB`.
  - `bench_video_sdpa.py` — Reproducible 2-way interleaved microbenchmark (`15` iterations, `4` warmup) on `860c1b214f` comparing `main`'s per-segment SDPA loop against the committed `vit_torch_sdpa_wrapper` across `bfloat16` and `float32`.
  - `bench_e2e_omnievie.py` — Exploratory in-process 3-way interleaved `LLM.encode` benchmark (eager mode).
  - `profile_video.py` — `torch.profiler` CUDA kernel breakdown for `[16, 24, 24]` video vision forward.
- `logs/`
  - `py314_e2e_main_f093833fa6.log` — Raw Python 3.14.4 output of `bench_clean_branch_compare.py` on `main` (`f093833fa6`), including `MaxDiff = 0.00e+00` verification.
  - `py314_e2e_branch_ca7cc21924.log` — Raw Python 3.14.4 output of `bench_clean_branch_compare.py` on `perf/omnievie-vision-encoder` (`ca7cc21924`).
  - `py314_microbenchmarks.log` — Raw Python 3.14.4 output of `bench_omnievie.py` and `bench_video_sdpa.py` (`bfloat16` and `float32`) run on `860c1b214f`.
  - `pytest_vit_attn_wrappers.log` — Raw Python 3.14.4 pytest output on `860c1b214f` (`22 passed`).
  - `pytest_omnievie.log` — Raw Python 3.14.4 pytest output (`7 passed`, unit + E2E).
  - `pre_commit_commit2.log` — Raw `pre-commit` verification log.
