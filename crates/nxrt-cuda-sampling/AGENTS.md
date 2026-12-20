# nxrt-cuda-sampling

Follow the repository [RULES.md](../../RULES.md).

## Owns
- CUDA reduction and sampling of contiguous device logits, compilation and scratch lifetimes.
- CPU oracles and CUDA parity tests for these kernels.

## Does not own
- Session execution, graph recognition, sampling policy or token history.
- Tensor owners. Callers keep buffers live until the synchronous operation returns.

Use the IR sampling contract. Keep Engine and ONNX Runtime out of dependencies.
