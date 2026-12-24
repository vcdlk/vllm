"""End-to-end LLM.encode benchmark on real tencent/OmniEVIE-4B (Python 3.14).

Compares 3 modes on the exact same loaded model (interleaved A/B/C):
  1. main_baseline : pre-49a48b4a8d encoder + per-segment loop SDPA
  2. branch_only   : 49a48b4a8d encoder + per-segment loop SDPA
  3. branch+batched: 49a48b4a8d encoder + equal-length batched SDPA
"""

import gc
from itertools import accumulate
import os
import time
import types

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
from PIL import Image
import torch

from vllm import LLM, PoolingParams
import vllm.model_executor.layers.attention.mm_encoder_attention as mea
from vllm.v1.attention.ops.vit_attn_wrappers import (
    apply_sdpa,
    vit_torch_sdpa_wrapper as batched_sdpa_wrapper,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.platforms import current_platform


def loop_sdpa_wrapper(q, k, v, scale=None, cu_seqlens=None, enable_gqa=False):
    """Original pre-change vit_torch_sdpa_wrapper."""
    if current_platform.is_rocm():
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if cu_seqlens is None:
        return apply_sdpa(q, k, v, scale=scale, enable_gqa=enable_gqa).contiguous()
    with gpu_sync_allowed():
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    outputs = [
        apply_sdpa(q_i, k_i, v_i, scale=scale, enable_gqa=enable_gqa)
        for q_i, k_i, v_i in zip(
            torch.split(q, lens, dim=1),
            torch.split(k, lens, dim=1),
            torch.split(v, lens, dim=1),
        )
    ]
    return torch.cat(outputs, dim=1)


def make_pre_branch_methods(visual):
    """Return pre-49a48b4a8d bound methods for OmniEVIEVisionEncoder."""

    def _pos_ids_old(self, t: int, h: int, w: int) -> torch.Tensor:
        merge = self.spatial_merge_size
        rows, cols = torch.meshgrid(
            torch.arange(h, device=self.device),
            torch.arange(w, device=self.device),
            indexing="ij",
        )
        positions = torch.stack([rows, cols], dim=-1)
        return (
            positions.reshape(h // merge, merge, w // merge, merge, 2)
            .transpose(1, 2)
            .reshape(-1, 2)
            .repeat(t, 1)
        )

    def _interp_old(self, t: int, h: int, w: int) -> torch.Tensor:
        positions = _pos_ids_old(self, t, h, w)
        coordinates = positions.float() * (self.num_grid_per_side - 1)
        divisors = positions.new_empty(2)
        divisors[0].fill_(max(h - 1, 1))
        divisors[1].fill_(max(w - 1, 1))
        coordinates = coordinates / divisors
        floor = coordinates.floor()
        offsets = torch.arange(2, device=self.device)
        taps = (floor.long()[..., None] + offsets).clamp(0, self.num_grid_per_side - 1)
        distance = (coordinates[..., None] - floor[..., None] - offsets).abs()
        weights = (1 - distance).clamp(min=0)
        indices = (
            taps[:, 0, :, None] * self.num_grid_per_side + taps[:, 1, None, :]
        ).flatten(1)
        weights = (weights[:, 0, :, None] * weights[:, 1, None, :]).flatten(1)
        pos_embeds = (self.pos_embed(indices) * weights[..., None]).sum(1)
        return pos_embeds.to(self.dtype)

    def prepare_old(
        self,
        grid_thw_list,
        *,
        max_batch_size=None,
        max_frames_per_batch=None,
        max_seqlen_override=None,
        device=None,
    ):
        lengths = [h * w for t, h, w in grid_thw_list for _ in range(t)]
        positions = torch.cat([_pos_ids_old(self, t, h, w) for t, h, w in grid_thw_list])
        frequencies = (positions.float()[..., None] * self.inv_freq).flatten(1)
        cos, sin = frequencies.cos(), frequencies.sin()
        pos_embeds = torch.cat([_interp_old(self, t, h, w) for t, h, w in grid_thw_list])
        return {
            "pos_embeds": pos_embeds,
            "rotary_pos_emb_cos": cos,
            "rotary_pos_emb_sin": sin,
            "cu_seqlens": torch.tensor(
                [0, *accumulate(lengths)], dtype=torch.int32, device="cpu"
            ),
            "max_seqlen": None,
            "sequence_lengths": None,
        }

    return types.MethodType(prepare_old, visual)


def make_video_prompt(num_frames: int, size: int, seed: int = 0):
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


def make_image_prompt(size: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    return {
        "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
        "multi_modal_data": {"image": img},
    }


def main():
    llm = LLM(
        model="tencent/OmniEVIE-4B",
        runner="pooling",
        max_model_len=8192,
        max_num_seqs=8,
        enforce_eager=True,
        gpu_memory_utilization=0.9,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )

    # Locate in-process vision encoder
    ec = llm.llm_engine.engine_core.engine_core
    visual = ec.model_executor.driver_worker.worker.model_runner.model.visual
    prepare_new = visual.prepare_encoder_metadata
    prepare_old = make_pre_branch_methods(visual)

    # Count visual.forward calls to prove vision encoder is not skipped by cache
    orig_visual_fwd = visual.forward
    fwd_counter = {"count": 0}

    def counted_fwd(*args, **kwargs):
        fwd_counter["count"] += 1
        return orig_visual_fwd(*args, **kwargs)

    visual.forward = counted_fwd

    def set_mode(mode: str):
        if mode == "main":
            visual.prepare_encoder_metadata = prepare_old
            mea.vit_torch_sdpa_wrapper = loop_sdpa_wrapper
        elif mode == "branch":
            visual.prepare_encoder_metadata = prepare_new
            mea.vit_torch_sdpa_wrapper = loop_sdpa_wrapper
        elif mode == "batched":
            visual.prepare_encoder_metadata = prepare_new
            mea.vit_torch_sdpa_wrapper = batched_sdpa_wrapper
        else:
            raise ValueError(mode)

    workloads = [
        ("1 img 256x256", [make_image_prompt(256, 1)]),
        ("1 img 512x512", [make_image_prompt(512, 2)]),
        ("1 img 1024x1024", [make_image_prompt(1024, 3)]),
        ("4 imgs 256x256 (batch=4)", [make_image_prompt(256, 10 + i) for i in range(4)]),
        ("vid 8 frames 384x384", [make_video_prompt(8, 384, 20)]),
        ("vid 16 frames 384x384", [make_video_prompt(16, 384, 21)]),
        ("vid 32 frames 384x384", [make_video_prompt(32, 384, 22)]),
        ("vid 64 frames 384x384", [make_video_prompt(64, 384, 23)]),
    ]

    modes = ["main", "branch", "batched"]
    params = PoolingParams()

    print("\n" + "=" * 112)
    print(
        f"{'E2E LLM.encode Workload':<26} | {'Tokens':>6} | {'main (ms)':>9} | "
        f"{'branch (ms)':>11} | {'+batched (ms)':>13} | {'branch vs main':>14} | "
        f"{'total vs main':>14} | {'MaxDiff':>8}"
    )
    print("-" * 112)

    for name, prompts in workloads:
        # Warmup & check accuracy + verify visual.forward runs every time
        outs = {}
        c_before = fwd_counter["count"]
        for m in modes:
            set_mode(m)
            res = llm.encode(prompts, pooling_params=params, pooling_task="token_embed", use_tqdm=False)
            outs[m] = torch.cat([r.outputs.data.float() for r in res], dim=0)
            num_tokens = sum(len(r.prompt_token_ids) for r in res)
        c_after = fwd_counter["count"]
        assert c_after - c_before >= len(modes), (
            f"Expected visual.forward to run per mode, got {c_after - c_before}"
        )

        max_diff = max(
            (outs["branch"] - outs["main"]).abs().max().item(),
            (outs["batched"] - outs["main"]).abs().max().item(),
        )

        # Additional warmup
        for m in modes:
            set_mode(m)
            llm.encode(prompts, pooling_params=params, pooling_task="token_embed", use_tqdm=False)

        iters = 11
        timings = {m: [] for m in modes}
        gc.disable()
        try:
            for i in range(iters):
                order = modes[i % 3 :] + modes[: i % 3]
                for m in order:
                    set_mode(m)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    llm.encode(
                        prompts,
                        pooling_params=params,
                        pooling_task="token_embed",
                        use_tqdm=False,
                    )
                    torch.cuda.synchronize()
                    timings[m].append((time.perf_counter() - t0) * 1000.0)
        finally:
            gc.enable()

        med = {m: sorted(timings[m])[iters // 2] for m in modes}
        d_branch = (med["main"] - med["branch"]) / med["main"] * 100.0
        d_total = (med["main"] - med["batched"]) / med["main"] * 100.0
        print(
            f"{name:<26} | {num_tokens:6d} | {med['main']:9.2f} | "
            f"{med['branch']:11.2f} | {med['batched']:13.2f} | "
            f"{d_branch:+13.2f}% | {d_total:+13.2f}% | {max_diff:8.2e}"
        )
    print("=" * 112)


if __name__ == "__main__":
    main()
