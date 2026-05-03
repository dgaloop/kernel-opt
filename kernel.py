"""
The file the agent modifies.

Current kernel: Flash Attention (block-wise online softmax)
Target metric: throughput_tflops (higher is better)
Secondary: correctness must ALWAYS pass

The agent can change anything in this file. It CANNOT change bench.py
or reference.py.
"""

KERNEL_TYPE = "flash_attention"

import math

import torch
import triton
import triton.language as tl


def kernel_fn(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    sm_scale = Q.shape[-1] ** -0.5
    attn = torch.matmul(Q, K.transpose(-2, -1)) * sm_scale
    seq_q, seq_k = Q.shape[-2], K.shape[-2]
    mask = torch.triu(
        torch.ones(seq_q, seq_k, device=Q.device, dtype=torch.bool),
        diagonal=1,
    )
    attn = attn.masked_fill(mask, float("-inf"))
    attn = torch.softmax(attn, dim=-1)
    return torch.matmul(attn, V)
