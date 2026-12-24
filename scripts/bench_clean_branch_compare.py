"""Clean single-commit E2E benchmark for tencent/OmniEVIE-4B (zero monkey-patching).

Runs default production configuration (torch.compile + piecewise CUDA graphs enabled)
with mm_processor_cache_gb=0 and distinct pre-allocated inputs per iteration so every
iteration executes the full uncached vision encoder + language model + pooler path
without mid-measurement GC spikes.

Usage:
  git checkout f093833fa6
  HF_HUB_OFFLINE=1 .venv/bin/python bench_clean_branch_compare.py --save /tmp/main_out.pt

  git checkout perf/omnievie-vision-encoder
  HF_HUB_OFFLINE=1 .venv/bin/python bench_clean_branch_compare.py --compare /tmp/main_out.pt
"""

import argparse
import gc
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from vllm import LLM, PoolingParams


def make_image_prompt(size: int, seed: int):
    rng = np.random.default_rng(seed)
    img = Image.fromarray(
        rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8), mode="RGB"
    )
    return {
        "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
        "multi_modal_data": {"image": img},
    }


def make_video_prompt(num_frames: int, size: int, seed: int):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, size=(num_frames, size, size, 3), dtype=np.uint8)
    meta = {
        "fps": 2.0,
        "duration": float(num_frames) / 2.0,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    return {
        "prompt": "<|video_pad|>",
        "multi_modal_data": {"video": (frames, meta)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--compare", type=str, default=None)
    args = parser.parse_args()

    commit = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
        .decode()
        .strip()
    )
    gpu_name = torch.cuda.get_device_name(0)

    llm = LLM(
        model="tencent/OmniEVIE-4B",
        runner="pooling",
        max_model_len=8192,
        max_num_seqs=8,
        enforce_eager=args.eager,
        gpu_memory_utilization=0.9,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    params = PoolingParams()

    specs = [
        ("1_img_256x256", lambda s: [make_image_prompt(256, s)]),
        ("1_img_512x512", lambda s: [make_image_prompt(512, s)]),
        ("1_img_1024x1024", lambda s: [make_image_prompt(1024, s)]),
        ("4_imgs_256x256", lambda s: [make_image_prompt(256, s * 10 + j) for j in range(4)]),
        ("vid_8f_384x384", lambda s: [make_video_prompt(8, 384, s)]),
        ("vid_16f_384x384", lambda s: [make_video_prompt(16, 384, s)]),
        ("vid_32f_384x384", lambda s: [make_video_prompt(32, 384, s)]),
        ("vid_64f_384x384", lambda s: [make_video_prompt(64, 384, s)]),
    ]

    ref_outputs = torch.load(args.compare) if args.compare else None
    saved_outputs = {}

    print("\n" + "=" * 98)
    print(
        f"Commit: {commit} | Python: {sys.version.split()[0]} | "
        f"Torch: {torch.__version__} | GPU: {gpu_name} | Eager: {args.eager}"
    )
    print("-" * 98)
    print(
        f"{'Workload':<18} | {'Tokens':>6} | {'Median (ms)':>11} | "
        f"{'Mean ± Std (ms)':>17} | {'Min / Max (ms)':>17} | {'MaxDiff':>9}"
    )
    print("-" * 98)

    for idx, (name, builder) in enumerate(specs):
        base_seed = (idx + 1) * 1000
        parity_prompts = builder(base_seed)
        iter_batches = [builder(base_seed + 1 + i) for i in range(args.iters)]

        # Warmup (includes torch.compile / piecewise cudagraph warmup for shape)
        for w in range(args.warmup):
            res = llm.encode(
                parity_prompts,
                pooling_params=params,
                pooling_task="token_embed",
                use_tqdm=False,
            )

        emb = torch.cat([r.outputs.data.float().cpu() for r in res], dim=0)
        tokens = sum(len(r.prompt_token_ids) for r in res)
        saved_outputs[name] = emb

        max_diff_str = "baseline"
        if ref_outputs is not None:
            diff = (emb - ref_outputs[name]).abs().max().item()
            max_diff_str = f"{diff:.2e}"

        times = []
        for batch in iter_batches:
            gc.collect()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.encode(
                batch,
                pooling_params=params,
                pooling_task="token_embed",
                use_tqdm=False,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

        med = statistics.median(times)
        mean = statistics.mean(times)
        std = statistics.stdev(times) if len(times) > 1 else 0.0
        print(
            f"{name:<18} | {tokens:6d} | {med:11.2f} | "
            f"{mean:7.2f} ± {std:6.2f} | {min(times):7.2f} / {max(times):7.2f} | "
            f"{max_diff_str:>9}"
        )
        del iter_batches
        gc.collect()

    print("=" * 98)
    if args.save:
        torch.save(saved_outputs, args.save)


if __name__ == "__main__":
    main()
