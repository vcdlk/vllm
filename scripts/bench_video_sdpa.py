"""Video multi-frame: per-frame SDPA loop vs batched equal-length SDPA."""

import os
import sys
import tempfile
import time
from itertools import groupby

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

import vllm.model_executor.layers.attention.mm_encoder_attention as mea
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.ops.vit_attn_wrappers import apply_sdpa, vit_torch_sdpa_wrapper

STATS = {"calls": 0}


def batched_wrapper(q, k, v, scale=None, cu_seqlens=None, enable_gqa=False):
    """Run each run of equal-length segments as one batched SDPA call."""
    if cu_seqlens is None:
        return vit_torch_sdpa_wrapper(q, k, v, scale, None, enable_gqa)
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    outputs, start = [], 0
    for length, run in groupby(lens):
        end = start + length * len(list(run))
        q_i, k_i, v_i = (x[0, start:end].unflatten(0, (-1, length)) for x in (q, k, v))
        outputs.append(apply_sdpa(q_i, k_i, v_i, scale=scale, enable_gqa=enable_gqa).flatten(0, 1))
        start = end
    return torch.cat(outputs)[None] if len(outputs) > 1 else outputs[0][None]


def wall_ab(run, iters=15):
    """Interleaved timing of loop (False) vs batched (True)."""
    ts = {False: [], True: []}
    for i in range(iters + 3):
        for mode in (False, True) if i % 2 else (True, False):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(mode)
            torch.cuda.synchronize()
            if i >= 3:
                ts[mode].append((time.perf_counter() - t0) * 1000)
    return [sorted(ts[m])[iters // 2] for m in (False, True)]


@torch.inference_mode()
def main(dtype):
    config = Qwen3_5VisionConfig(
        depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16,
        out_hidden_size=2560, patch_size=16, temporal_patch_size=2,
        spatial_merge_size=2, num_position_embeddings=2304,
        hidden_act="gelu_pytorch_tanh", deepstack_visual_indexes=[],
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
        init_distributed_environment(1, 0, f"file://{tmp}", 0)
        initialize_model_parallel(1)
        enc = OmniEVIEVisionEncoder(config).eval().cuda()
    torch.manual_seed(0)
    for p in enc.parameters():
        torch.nn.init.normal_(p, std=0.02)

    cases = [[[4, 24, 24]], [[16, 24, 24]], [[32, 24, 24]], [[16, 32, 32]],
             [[8, 16, 16]], [[32, 16, 16]], [[1, 32, 32]]]
    # Mixed packed batch exercised directly through the base Qwen3 forward.
    mixed = [[1, 16, 16], [1, 16, 16], [4, 24, 24], [1, 32, 32]]
    print(f"dtype={dtype}")
    print(f"{'grid':<14} | {'loop ms':>8} | {'batched ms':>10} | {'speedup':>7} | exact")
    base_forward = super(OmniEVIEVisionEncoder, enc).forward
    for g in cases + [mixed]:
        fwd = base_forward if g is mixed else enc
        x = torch.randn(sum(t * h * w for t, h, w in g), 3 * 2 * 16 * 16,
                        device="cuda", dtype=dtype)

        def run(batched):
            mea.vit_torch_sdpa_wrapper = (
                batched_wrapper if batched else vit_torch_sdpa_wrapper
            )
            return fwd(x, g)

        ref, out = run(False), run(True)
        loop, bat = wall_ab(run)
        exact = torch.equal(out, ref)
        maxdiff = (out.float() - ref.float()).abs().max().item()
        name = "mixed" if g is mixed else str(g[0])
        print(f"{name:<14} | {loop:8.2f} | {bat:10.2f} | {loop / bat:6.2f}x | "
              f"{exact} (max {maxdiff:.2e})")


if __name__ == "__main__":
    main(getattr(torch, sys.argv[1] if len(sys.argv) > 1 else "bfloat16"))
