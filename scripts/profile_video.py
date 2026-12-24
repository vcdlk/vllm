"""Profile OmniEVIE vision forward for a 32-frame video."""

import os
import tempfile

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder
from vllm.utils.torch_utils import set_default_torch_dtype


@torch.inference_mode()
def main():
    dtype = torch.bfloat16
    config = Qwen3_5VisionConfig(
        depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16,
        out_hidden_size=2560, patch_size=16, temporal_patch_size=2,
        spatial_merge_size=2, num_position_embeddings=2304,
        hidden_act="gelu_pytorch_tanh", deepstack_visual_indexes=[],
    )
    mc = ModelConfig(model="tencent/OmniEVIE-4B", runner="pooling", dtype=dtype,
                     max_model_len=4096)
    fd, tmp = tempfile.mkstemp()
    os.close(fd)
    with set_current_vllm_config(VllmConfig(model_config=mc)), \
            set_default_torch_dtype(dtype):
        init_distributed_environment(1, 0, f"file://{tmp}", 0)
        initialize_model_parallel(1)
        enc = OmniEVIEVisionEncoder(config).eval().cuda()
    for p in enc.parameters():
        torch.nn.init.normal_(p, std=0.02)
    t, h, w = 16, 24, 24
    x = torch.randn(t * h * w, 1536, device="cuda", dtype=dtype)
    for _ in range(3):
        enc(x, [[t, h, w]])
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        enc(x, [[t, h, w]])
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))


main()
