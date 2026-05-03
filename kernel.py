"""
The file the agent modifies.

Current kernel: Flash Attention (block-wise online softmax)
Target metric: throughput_tflops (higher is better)
Secondary: correctness must ALWAYS pass

The agent can change anything in this file. It CANNOT change bench.py
or reference.py.
"""

KERNEL_TYPE = "flash_attention"

import torch
import torch.nn.functional as F


def kernel_fn(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)
