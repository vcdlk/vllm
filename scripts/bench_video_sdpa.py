"""Reproducible benchmark isolating Commit 2 (`vit_torch_sdpa_wrapper` in 860c1b214f)
against main's (`f093833fa6`) per-segment SDPA loop across bfloat16 and float32.
"""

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
    vit_torch_sdpa_wrapper as pr_batched_wrapper,
)


def main_loop_wrapper(q, k, v, scale=None, cu_seqlens=None, enable_gqa=False):
    """Exact main (f093833fa6) per-segment loop implementation."""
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


def wall_ab(run, warmup=4, iters=15):
    """Interleaved timing of loop (False) vs PR batched wrapper (True)."""
    ts = {False: [], True: []}
    for i in range(iters + warmup):
        for mode in (False, True) if i % 2 else (True, False):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(mode)
            torch.cuda.synchronize()
            if i >= warmup:
                ts[mode].append((time.perf_counter() - t0) * 1000.0)
    return [sorted(ts[m])[iters // 2] for m in (False, True)]


@torch.inference_mode()
def run_dtype(dtype: torch.dtype, initialized: bool) -> None:
    commit = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
        .decode()
        .strip()
    )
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
    fd, tmp = tempfile.mkstemp()
    os.close(fd)
    with (
        set_current_vllm_config(VllmConfig(model_config=model_config)),
        set_default_torch_dtype(dtype),
    ):
        if not initialized:
            init_distributed_environment(1, 0, f"file://{tmp}", 0)
            initialize_model_parallel(1)
        enc = OmniEVIEVisionEncoder(config).eval().cuda()
    torch.manual_seed(0)
    for p in enc.parameters():
        torch.nn.init.normal_(p, std=0.02)

    cases = [
        [[4, 24, 24]],
        [[16, 24, 24]],
        [[32, 24, 24]],
        [[16, 32, 32]],
        [[8, 16, 16]],
        [[32, 16, 16]],
        [[1, 32, 32]],
    ]
    mixed = [[1, 16, 16], [1, 16, 16], [4, 24, 24], [1, 32, 32]]

    print(
        f"Commit: {commit} | Python: {sys.version.split()[0]} | "
        f"dtype={dtype} | iters=15 (warmup=4)"
    )
    print(f"{'grid':<14} | {'loop ms':>8} | {'batched ms':>10} | {'speedup':>7} | exact")
    base_forward = super(OmniEVIEVisionEncoder, enc).forward
    for g in cases + [mixed]:
        fwd = base_forward if g is mixed else enc
        x = torch.randn(
            sum(t * h * w for t, h, w in g), 3 * 2 * 16 * 16, device="cuda", dtype=dtype
        )

        def run(batched: bool):
            mea.vit_torch_sdpa_wrapper = (
                pr_batched_wrapper if batched else main_loop_wrapper
            )
            return fwd(x, g)

        ref, out = run(False), run(True)
        loop_ms, bat_ms = wall_ab(run)
        exact = torch.equal(out, ref)
        maxdiff = (out.float() - ref.float()).abs().max().item()
        name = "mixed" if g is mixed else str(g[0])
        print(
            f"{name:<14} | {loop_ms:8.2f} | {bat_ms:10.2f} | "
            f"{loop_ms / bat_ms:6.2f}x | {exact} (max {maxdiff:.2e})"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_dtype(getattr(torch, sys.argv[1]), initialized=False)
    else:
        run_dtype(torch.bfloat16, initialized=False)
        print()
        run_dtype(torch.float32, initialized=True)
