"""Clean interleaved A/B benchmark of OmniEVIEVisionEncoder commit 49a48b4a8d."""

import gc
import os
import tempfile
import time
from itertools import accumulate

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder
from vllm.utils.torch_utils import set_default_torch_dtype


class OmniEVIEVisionEncoderBefore(OmniEVIEVisionEncoder):
    """Exact pre-49a48b4a8d implementation."""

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


def bench_ab(fn_b, fn_a, warmup=10, iters=30):
    """Interleaved A/B timing (wall clock with cuda sync) to cancel drift."""
    for _ in range(warmup):
        fn_b()
        fn_a()
    torch.cuda.synchronize()
    times_b, times_a = [], []
    gc.disable()
    try:
        for i in range(iters):
            if i % 2 == 0:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn_b()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times_b.append((t1 - t0) * 1000)

                t0 = time.perf_counter()
                fn_a()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times_a.append((t1 - t0) * 1000)
            else:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn_a()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times_a.append((t1 - t0) * 1000)

                t0 = time.perf_counter()
                fn_b()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times_b.append((t1 - t0) * 1000)
    finally:
        gc.enable()
    times_b.sort()
    times_a.sort()
    return times_b[len(times_b) // 2], times_a[len(times_a) // 2]


def peak_mem_mb(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)


@torch.inference_mode()
def main():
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
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{temp_file}",
            local_rank=0,
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        enc_after = OmniEVIEVisionEncoder(config).eval().to(device)
        enc_before = OmniEVIEVisionEncoderBefore(config).eval().to(device)
    torch.manual_seed(0)
    for p in enc_after.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.02)
    enc_before.load_state_dict(enc_after.state_dict())

    # Global GPU clock warmup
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
        ("vid 8f [4,24,24]", [[4, 24, 24]]),
        ("vid 32f [16,24,24]", [[16, 24, 24]]),
        ("vid 64f [32,24,24]", [[32, 24, 24]]),
        ("vid 32f [16,32,32]", [[16, 32, 32]]),
    ]

    print(
        f"{'Case':<26} | {'Interp B/A (ms)':<16} | {'Fwd B/A (ms)':<17} | "
        f"{'Fwd Δ':>15} | {'InterpMem B/A':<14} | {'FwdPeakMem B/A':<14}"
    )
    print("-" * 120)

    patch_dim = 3 * 2 * 16 * 16
    for name, grid in cases:
        total_tokens = sum(t * h * w for t, h, w in grid)
        x = torch.randn(total_tokens, patch_dim, device=device, dtype=dtype)
        grid_t = torch.tensor(grid, dtype=torch.int64, device="cpu")

        interp_b, interp_a = bench_ab(
            lambda: enc_before.fast_pos_embed_interpolate(grid),
            lambda: enc_after.fast_pos_embed_interpolate(grid),
            warmup=8,
            iters=30,
        )
        fwd_b, fwd_a = bench_ab(
            lambda: enc_before(x, grid_t),
            lambda: enc_after(x, grid_t),
            warmup=6,
            iters=20,
        )

        imem_b = peak_mem_mb(lambda: enc_before.fast_pos_embed_interpolate(grid))
        imem_a = peak_mem_mb(lambda: enc_after.fast_pos_embed_interpolate(grid))
        fmem_b = peak_mem_mb(lambda: enc_before(x, grid_t))
        fmem_a = peak_mem_mb(lambda: enc_after(x, grid_t))

        diff_ms = fwd_b - fwd_a
        pct = diff_ms / fwd_b * 100.0
        print(
            f"{name:<26} | {interp_b:6.3f} / {interp_a:6.3f}  | "
            f"{fwd_b:6.2f} / {fwd_a:6.2f}   | "
            f"{diff_ms:+6.2f}ms ({pct:+5.2f}%) | "
            f"{imem_b:5.1f} / {imem_a:5.1f}  | "
            f"{fmem_b:5.1f} / {fmem_a:5.1f}"
        )


if __name__ == "__main__":
    main()
