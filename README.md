# CSE 587 Assignment 3 — Systems

This assignment is about implementing systems level optimizations for Transformer language models, building on an optimized Transformer implementation done in CSE 587 prior assignments. This assignment focuses on efficient attention mechanisms, GPU kernel development, and performance benchmarking. This assignment was done as part of CSE 587 course under Dr Rui Zhang.

## Implemented Features

### Flash Attention — PyTorch
A pure-PyTorch implementation of FlashAttention2 as a custom torch.autograd.Function.

- **Tiled forward pass** using the online softmax trick with configurable block sizes (16×16)
- **Numerically stable** log-sum-exp tracking for the backward pass
- **@torch.compile-optimized backward** computing analytical gradients for Q, K, V

### Flash Attention — Triton
A GPU-native FlashAttention2 forward kernel written in Triton.

- **Block-pointer based kernel** (`flash_fwd_kernel`) with fused softmax and output accumulation
- **Causal masking support** via compile-time `iscausal` flag
- **Hybrid autograd**: Triton kernel for the forward pass, `@torch.compile`-optimized PyTorch for backward

### Benchmarking Suite
A comprehensive set of scripts for profiling Transformer performance across multiple dimensions:

| Script | Purpose |
|---|---|
| `benchmark.py` | Baseline forward/backward timing |
| `benchmark_nvtx.py` | NVTX-annotated profiling for Nsight Systems |
| `benchmark_mempro.py` | CUDA memory snapshot analysis |
| `benchmark_modecomp.py` | `torch.compile` vs. eager mode comparison |
| `benchmark_mp.py` | Mixed precision (BF16) vs. full precision (FP32) |
| `benchmark_compileattn.py` | Compiled vs. uncompiled attention scaling |
| `benchmark_pyattn.py` | Vanilla attention scaling across model/sequence dimensions |
| `benchmark_tritmod.py` | Triton flash attention vs. PyTorch attention head-to-head |

### Mixed Precision Exploration
Demonstration of floating-point precision behavior across FP32, FP16, and mixed accumulation strategies.

