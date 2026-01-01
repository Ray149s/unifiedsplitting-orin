# UnifiedSplitting Orin (ResNet18/50) Rules

## Non-negotiables
- FP32 only. Disable autocast. No fp16/int8.
- PyTorch eager only (no torch.compile, no TorchScript, no TensorRT).
- NVTX only behind ENABLE_NVTX flag and OFF for final benchmarks.
- Every perf claim must be backed by results CSV output.
- Avoid CUDA sync in hot path (no tensor.item(), no printing GPU tensors, no implicit host reads).

## Workflow
- Implement baseline first (full GPU), then split (GPU backbone + CPU FC), then optimize.
- After any change: run correctness checks, then benchmark.
