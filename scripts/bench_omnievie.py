"""Reproducible A/B microbenchmark for Commit 1 (OmniEVIEVisionEncoder metadata)
and Full PR (Commit 1 + Commit 2 batched SDPA) vs main (f093833fa6).

Explicitly pins main's per-segment SDPA loop for baseline/Commit-1 measurements
so running this script on the PR branch (860c1b214f) reproduces all comparisons.
"""

import gc
from itertools import accumulate
import os
import subprocess
import sys
import tempfile
import time

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
import vllm.model_executor.layers.attention.mm_encoder_attention as mea
from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.ops.vit_attn_wrappers import (
    apply_sdpa,
    vit_torch_sdpa_wrapper as pr_sdpa_wrapper,
)


def main_loop_sdpa_wrapper(q, k, v, scale=None, cu_seqlens=None, enable_gqa=False):
    """Exact main (f093833fa6) vit_torch_sdpa_wrapper implementation."""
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


class OmniEVIEVisionEncoderMain(OmniEVIEVisionEncoder):
    """Exact main (f093833fa6) OmniEVIEVisionEncoder metadata methods."""

    def _position_ids(self, t: int, h: int, w: int) -> torch.Tensor:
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

    def _interpolate(self, t: int, h: int, w: int) -> torch.Tensor:
        positions = self._position_ids(t, h, w)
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

    def fast_pos_embed_interpolate(self, grid_thw):
        return torch.cat([self._interpolate(t, h, w) for t, h, w in grid_thw])

    def rot_pos_emb(self, grid_thw):
        positions = torch.cat([self._position_ids(t, h, w) for t, h, w in grid_thw])
        frequencies = (positions.float()[..., None] * self.inv_freq).flatten(1)
        return frequencies.cos(), frequencies.sin()

    def prepare_encoder_metadata(
        self,
        grid_thw_list,
        *,
        max_batch_size=None,
        max_frames_per_batch=None,
        max_seqlen_override=None,
        device=None,
    ):
        lengths = [h * w for t, h, w in grid_thw_list for _ in range(t)]
        cos, sin = self.rot_pos_emb(grid_thw_list)
        return {
            "pos_embeds": self.fast_pos_embed_interpolate(grid_thw_list),
            "rotary_pos_emb_cos": cos,
            "rotary_pos_emb_sin": sin,
            "cu_seqlens": torch.tensor(
                [0, *accumulate(lengths)], dtype=torch.int32, device="cpu"
            ),
            "max_seqlen": None,
            "sequence_lengths": None,
        }


def bench_three(fn_main, fn_c1, fn_pr, warmup=6, iters=21):
    """Interleaved 3-way timing returning median wall-clock ms for each."""
    fns = [fn_main, fn_c1, fn_pr]
    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    times = [[], [], []]
    gc.disable()
    try:
        for i in range(iters):
            for k in range(3):
                idx = (i + k) % 3
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fns[idx]()
                torch.cuda.synchronize()
                times[idx].append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.enable()
    return [sorted(t)[iters // 2] for t in times]


def peak_mem_mib(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)


@torch.inference_mode()
def main():
    commit = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
        .decode()
        .strip()
    )
    dtype = torch.bfloat16
    device = "cuda"
    config = Qwen3_5VisionConfig(
        depth=24,
        hidden_size=1024,
        intermediate_size=4096,
        num_heads=16,
        out_hidden_size=2560,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=2304,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[],
    )
    model_config = ModelConfig(
        model="tencent/OmniEVIE-4B", runner="pooling", dtype=dtype, max_model_len=4096
    )

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    with (
        set_current_vllm_config(VllmConfig(model_config=model_config)),
        set_default_torch_dtype(dtype),
    ):
        init_distributed_environment(1, 0, f"file://{temp_file}", 0)
        initialize_model_parallel(1)
        enc_pr = OmniEVIEVisionEncoder(config).eval().to(device)
        enc_main = OmniEVIEVisionEncoderMain(config).eval().to(device)
    torch.manual_seed(0)
    for p in enc_pr.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.02)
    enc_main.load_state_dict(enc_pr.state_dict())

    dummy = torch.randn(4096, 4096, device=device, dtype=dtype)
    for _ in range(30):
        dummy = dummy @ dummy.T
    del dummy
    torch.cuda.synchronize()

    cases = [
        ("1 img 256x256 [1,16,16]", [[1, 16, 16]]),
        ("1 img 512x512 [1,32,32]", [[1, 32, 32]]),
        ("1 img 1024x1024 [1,64,64]", [[1, 64, 64]]),
        ("4 imgs 512x512 4x[1,32,32]", [[1, 32, 32]] * 4),
        ("vid T=4  (8f)  [4,24,24]", [[4, 24, 24]]),
        ("vid T=16 (32f) [16,24,24]", [[16, 24, 24]]),
        ("vid T=32 (64f) [32,24,24]", [[32, 24, 24]]),
        ("vid T=16 (32f) [16,32,32]", [[16, 32, 32]]),
    ]

    print(
        f"Commit: {commit} | Python: {sys.version.split()[0]} | "
        f"Torch: {torch.__version__} | GPU: {torch.cuda.get_device_name(0)} | "
        f"iters=21 (warmup=6)"
    )
    print(
        f"{'Case':<27} | {'main (ms)':>9} | {'Commit1 (ms)':>12} | {'Full PR (ms)':>12} | "
        f"{'Full vs main':>12} | {'Interp MiB B/A':>14} | {'FwdPeak MiB B/A':>15} | {'MaxDiff':>8}"
    )
    print("-" * 130)

    patch_dim = 3 * 2 * 16 * 16
    for name, grid in cases:
        total_tokens = sum(t * h * w for t, h, w in grid)
        x = torch.randn(total_tokens, patch_dim, device=device, dtype=dtype)
        grid_t = torch.tensor(grid, dtype=torch.int64, device="cpu")

        def run_main():
            mea.vit_torch_sdpa_wrapper = main_loop_sdpa_wrapper
            return enc_main(x, grid_t)

        def run_c1():
            mea.vit_torch_sdpa_wrapper = main_loop_sdpa_wrapper
            return enc_pr(x, grid_t)

        def run_pr():
            mea.vit_torch_sdpa_wrapper = pr_sdpa_wrapper
            return enc_pr(x, grid_t)

        out_m, out_c1, out_pr = run_main(), run_c1(), run_pr()
        max_diff = max(
            (out_c1.float() - out_m.float()).abs().max().item(),
            (out_pr.float() - out_m.float()).abs().max().item(),
        )

        t_main, t_c1, t_pr = bench_three(run_main, run_c1, run_pr, warmup=6, iters=21)
        imem_b = peak_mem_mib(lambda: enc_main.fast_pos_embed_interpolate(grid))
        imem_a = peak_mem_mib(lambda: enc_pr.fast_pos_embed_interpolate(grid))
        fmem_b = peak_mem_mib(run_main)
        fmem_a = peak_mem_mib(run_pr)

        pct = (t_main - t_pr) / t_main * 100.0
        print(
            f"{name:<27} | {t_main:9.2f} | {t_c1:12.2f} | {t_pr:12.2f} | "
            f"{pct:+11.2f}% | {imem_b:6.1f} / {imem_a:5.1f} | "
            f"{fmem_b:6.1f} / {fmem_a:6.1f} | {max_diff:8.2e}"
        )


if __name__ == "__main__":
    main()
