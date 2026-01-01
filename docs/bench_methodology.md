# Benchmark Methodology

## Overview

This document describes the measurement approach used for benchmarking the UnifiedSplitting pipeline on Jetson AGX Orin.

## Hardware Configuration

- **Platform**: NVIDIA Jetson AGX Orin
- **Performance Mode**: nvpmodel -m 0 (MAX-N) + jetson_clocks
- **PyTorch**: Eager mode execution only

## Ground Rules

All benchmarks follow these non-negotiable requirements:

1. **FP32 Only**: No autocast, no FP16, no INT8
2. **PyTorch Eager**: No torch.compile, TorchScript, or TensorRT
3. **NVTX Disabled**: NVTX profiling OFF for all final benchmark runs
4. **CSV-Backed Results**: Every performance claim backed by bench_runs.csv output
5. **No CUDA Sync in Hot Path**: Avoid .item(), tensor printing, implicit host reads

## Measurement Approach

### Throughput Measurement

```
throughput = (num_batches * batch_size) / total_time_seconds
```

- **Warmup**: 20 iterations discarded before measurement
- **Measurement Iterations**: 100 iterations (default)
- **Timing**: Wall-clock time with `time.perf_counter()` after CUDA sync
- **CUDA Sync**: `torch.cuda.synchronize()` called only at measurement boundaries

### Latency Measurement

Per-batch latency captured for each iteration:

- **p50**: Median latency (50th percentile)
- **p95**: 95th percentile latency
- **p99**: 99th percentile latency
- **Mean**: Arithmetic mean of all measured latencies

### Modes

#### Baseline Mode
- Full model runs entirely on GPU
- Standard PyTorch eager inference path
- Used as reference for split mode comparison

#### Split Mode
- **GPU Stage**: ResNet backbone (conv layers through avgpool + flatten)
- **CPU Stage**: Fully-connected (FC) layer only
- **Pipeline**: Worker thread consumes GPU outputs from queue, runs FC on CPU
- **Queue Depth**: Configurable buffer size between GPU and CPU stages

### CPU Pinning Modes

For split mode, three CPU affinity configurations tested:

| Mode | Description | Cores |
|------|-------------|-------|
| none | No pinning, OS scheduler decides | All |
| mode1 | Pin to first 6 cores | 0-5 |
| mode2 | Pin to last 6 cores | 6-11 |

## Sweep Parameters

### Queue Depth Sweep
- Values tested: 2, 4, 8, 16, 32
- Fixed batch size: 8
- Purpose: Find optimal buffer depth for pipeline overlap

### Batch Size Sweep
- Values tested: 1, 2, 4, 8, 16, 32
- Both baseline and split modes
- Purpose: Characterize throughput/latency tradeoffs

### CPU Pinning Sweep
- All three modes (none, mode1, mode2)
- Fixed batch size and optimal queue depth
- Purpose: Determine if core affinity improves throughput

## Correctness Verification

Before benchmarking:

1. **Numerical Correctness**: Split outputs match baseline within tolerance
   - Relative tolerance: 1e-4
   - Absolute tolerance: 1e-3

2. **Accuracy Verification**: Both modes produce correct ImageNet predictions
   - Tested on 5000 ImageNet validation images
   - 100% prediction agreement required between baseline and split

## Output Format

All results logged to `results/bench_runs.csv` with fields:

| Field | Description |
|-------|-------------|
| timestamp | ISO format benchmark time |
| git_commit | Repository commit hash |
| model | resnet18 or resnet50 |
| mode | baseline or split |
| batch_size | Batch size used |
| iters | Number of measurement iterations |
| warmup | Number of warmup iterations |
| queue_depth | Pipeline queue depth (split mode) |
| cpu_pinning | CPU affinity mode |
| enable_nvtx | Whether NVTX was enabled (must be 0) |
| throughput_imgs_sec | Images processed per second |
| latency_p50_ms | 50th percentile latency |
| latency_p95_ms | 95th percentile latency |
| latency_p99_ms | 99th percentile latency |
| latency_mean_ms | Mean latency |

## Reproducing Results

```bash
# Set max performance mode
sudo nvpmodel -m 0
sudo jetson_clocks

# Run baseline benchmark
python3 -m src.bench.bench --model resnet18 --mode baseline --batch 8 --enable_nvtx 0

# Run split benchmark with optimal settings
python3 -m src.bench.bench --model resnet18 --mode split --batch 8 \
    --queue_depth 4 --cpu_pinning mode2 --enable_nvtx 0
```
