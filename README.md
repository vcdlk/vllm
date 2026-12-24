# OmniEVIE & ViT Torch SDPA Optimization — Benchmark Scripts & Raw Logs

Supporting reproducers and raw outputs for vLLM branch `perf/omnievie-vision-encoder`
(base `main` commit `f093833fa6`, branch commits `7531cd3172` and `ca7cc21924`).

> Note: Local home directory paths (`/home/<user>`) in raw log outputs have been sanitized to `/workspace`.

## Environment
- **GPU**: NVIDIA GeForce RTX 5070 Ti (16 GB)
- **CUDA / PyTorch**: PyTorch `2.14.0+cu132`, Triton `3.8.0`
- **Python (all tests & benchmarks)**: `Python 3.14.4` (`.venv`)
- **Model**: `tencent/OmniEVIE-4B` (`bfloat16`)

## Directory Layout
- `PR_DESCRIPTION.md` — Ready-to-use vLLM PR description following `.github/PULL_REQUEST_TEMPLATE.md`.
- `scripts/`
  - `bench_clean_branch_compare.py` — Standalone (zero monkey-patch) `LLM.encode` benchmark & embedding parity checker run separately on `main` (`f093833fa6`) and the PR branch (`ca7cc21924`) with default `torch.compile` and piecewise CUDA graphs enabled.
  - `bench_omnievie.py` — Interleaved A/B microbenchmark for `OmniEVIEVisionEncoder` (interpolation latency, forward latency, and peak memory).
  - `bench_video_sdpa.py` — Interleaved A/B benchmark comparing per-segment SDPA loop vs. equal-length batched SDPA across video & mixed grids (`bfloat16` and `float32`).
  - `bench_e2e_omnievie.py` — Exploratory in-process 3-way interleaved `LLM.encode` benchmark (`main` vs. Commit 1 only vs. Commit 1 + Commit 2, eager mode).
  - `profile_video.py` — `torch.profiler` CUDA kernel breakdown for `[16, 24, 24]` video vision forward.
- `logs/`
  - `py314_e2e_main_f093833fa6.log` — Raw Python 3.14.4 output of `bench_clean_branch_compare.py` on `main` (`f093833fa6`), including `MaxDiff = 0.00e+00` verification against `ca7cc21924`.
  - `py314_e2e_branch_ca7cc21924.log` — Raw Python 3.14.4 output of `bench_clean_branch_compare.py` on `perf/omnievie-vision-encoder` (`ca7cc21924`).
  - `py314_microbenchmarks.log` — Raw Python 3.14.4 output of `bench_omnievie.py` and `bench_video_sdpa.py`.
  - `pytest_vit_attn_wrappers.log` — Raw Python 3.14.4 pytest output for `tests/v1/attention/test_vit_attn_wrappers.py`.
  - `pytest_omnievie.log` — Raw Python 3.14.4 pytest output for `tests/models/multimodal/pooling/test_omnievie.py` (all 7 unit + E2E tests).
  - `pre_commit_commit2.log` — Raw `pre-commit` verification log.
