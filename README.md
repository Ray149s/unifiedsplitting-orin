# UnifiedSplitting Orin

GPU backbone + CPU FC pipeline for ResNet-18/ResNet-50 on Jetson AGX Orin.

## Project Structure

```
src/
  models/      - Model wrappers (ResNet18, ResNet50)
  pipeline/    - Split pipeline implementation
  bench/       - Benchmark and correctness harnesses
  profiling/   - Profiling utilities
  experiments/ - Experimental code
results/       - Benchmark outputs (CSV)
scripts/       - Run scripts, sweep scripts, profiling
docs/          - Documentation
```

## Quick Start

```bash
# Correctness check
python3 -m src.bench.correctness --model resnet18 --batch 2

# Baseline benchmark
python3 -m src.bench.bench --model resnet18 --mode baseline --batch 8

# Split benchmark
python3 -m src.bench.bench --model resnet18 --mode split --batch 8 --queue_depth 8
```

## Configuration

- FP32 only (no mixed precision)
- PyTorch eager mode only
- NVTX profiling via ENABLE_NVTX=1 environment variable
