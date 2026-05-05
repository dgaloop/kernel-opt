"""Probe what's available and which backend SDPA picks."""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.backends.cuda import sdp_kernel
import time

print("torch version:", torch.__version__)
print("cuda version:", torch.version.cuda)
print("cudnn version:", torch.backends.cudnn.version())
try:
    import flash_attn
    print("flash_attn:", flash_attn.__version__)
except ImportError:
    print("flash_attn: NOT INSTALLED")

try:
    import triton
    print("triton:", triton.__version__)
except ImportError:
    print("triton: NOT INSTALLED")

# Test inputs - large config
B, H, S, D = 2, 32, 1024, 64
Q = torch.randn(B, H, S, D, device='cuda', dtype=torch.float16)
K = torch.randn(B, H, S, D, device='cuda', dtype=torch.float16)
V = torch.randn(B, H, S, D, device='cuda', dtype=torch.float16)


def bench(fn, name, warmup=10, rep=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.cuda.synchronize()
    t = (time.perf_counter() - t0) * 1e6 / rep
    print(f"{name:30s}: {t:.2f} us")
    return t


bench(lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True), "default sdpa")

for backend in [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]:
    try:
        with sdpa_kernel([backend]):
            bench(lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True), f"sdpa {backend.name}")
    except Exception as e:
        print(f"sdpa {backend.name}: FAIL {e}")

# Try torch.compile
sdpa_compiled = torch.compile(F.scaled_dot_product_attention, mode='max-autotune')
try:
    bench(lambda: sdpa_compiled(Q, K, V, is_causal=True), "compiled sdpa")
except Exception as e:
    print(f"compiled sdpa: FAIL {e}")
