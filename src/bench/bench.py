"""
Benchmark harness for UnifiedSplitting.

Measures throughput and latency for baseline (full GPU) and split (GPU backbone + CPU FC) modes.
Outputs results to CSV.

Usage:
    python3 -m src.bench.bench --model resnet18 --mode baseline --batch 8
    python3 -m src.bench.bench --model resnet18 --mode split --batch 8 --queue_depth 8
"""

import argparse
import csv
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Import models and pipeline
from src.models.resnet import get_model, make_split_resnet18, make_split_resnet50


def get_git_commit() -> str:
    """Get current git commit hash, or 'unknown' if not in a git repo."""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return 'unknown'


def generate_input(batch_size: int, device: str = 'cuda') -> torch.Tensor:
    """Generate random input tensor for ResNet (ImageNet size)."""
    return torch.randn(batch_size, 3, 224, 224, device=device, dtype=torch.float32)


def benchmark_baseline(model: torch.nn.Module, batch_size: int,
                       iters: int, warmup: int) -> dict:
    """
    Benchmark baseline (full model on GPU).

    Returns dict with throughput and latency stats.
    """
    device = next(model.parameters()).device

    # Warmup
    for _ in range(warmup):
        x = generate_input(batch_size, device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            _ = model(x)
    torch.cuda.synchronize()

    # Benchmark
    latencies = []
    start_total = time.perf_counter()

    for _ in range(iters):
        x = generate_input(batch_size, device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            _ = model(x)
        torch.cuda.synchronize()
        end = time.perf_counter()
        latencies.append(end - start)

    end_total = time.perf_counter()
    total_time = end_total - start_total
    total_images = iters * batch_size

    latencies_ms = np.array(latencies) * 1000
    return {
        'throughput_imgs_per_sec': total_images / total_time,
        'latency_p50_ms': float(np.percentile(latencies_ms, 50)),
        'latency_p95_ms': float(np.percentile(latencies_ms, 95)),
        'latency_mean_ms': float(np.mean(latencies_ms)),
    }


def benchmark_split(model_name: str, batch_size: int, iters: int,
                    warmup: int, queue_depth: int, cpu_pinning: str) -> dict:
    """
    Benchmark split mode (GPU backbone + CPU FC with pipeline).

    Returns dict with throughput and latency stats.
    """
    from src.pipeline.split_fc import SplitPipeline

    # Create pipeline
    pipeline = SplitPipeline(
        model_name=model_name,
        queue_depth=queue_depth,
        cpu_pinning=cpu_pinning
    )

    try:
        # Warmup
        for _ in range(warmup):
            x = generate_input(batch_size, 'cuda')
            _ = pipeline.run_sync(x)
        torch.cuda.synchronize()

        # Benchmark
        latencies = []
        start_total = time.perf_counter()

        for _ in range(iters):
            x = generate_input(batch_size, 'cuda')
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = pipeline.run_sync(x)
            torch.cuda.synchronize()
            end = time.perf_counter()
            latencies.append(end - start)

        end_total = time.perf_counter()
        total_time = end_total - start_total
        total_images = iters * batch_size

        latencies_ms = np.array(latencies) * 1000
        return {
            'throughput_imgs_per_sec': total_images / total_time,
            'latency_p50_ms': float(np.percentile(latencies_ms, 50)),
            'latency_p95_ms': float(np.percentile(latencies_ms, 95)),
            'latency_mean_ms': float(np.mean(latencies_ms)),
        }
    finally:
        pipeline.shutdown()


def save_results(results: dict, output_path: str):
    """Append results to CSV file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    file_exists = output_file.exists()
    fieldnames = [
        'timestamp', 'git_commit', 'model', 'mode', 'batch_size',
        'iters', 'warmup', 'queue_depth', 'cpu_pinning', 'enable_nvtx',
        'throughput_imgs_per_sec', 'latency_p50_ms', 'latency_p95_ms', 'latency_mean_ms'
    ]

    with open(output_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(results)

    print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='UnifiedSplitting Benchmark Harness')
    parser.add_argument('--model', type=str, required=True,
                        choices=['resnet18', 'resnet50'],
                        help='Model to benchmark')
    parser.add_argument('--mode', type=str, required=True,
                        choices=['baseline', 'split'],
                        help='Benchmark mode')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--iters', type=int, default=100,
                        help='Number of benchmark iterations')
    parser.add_argument('--warmup', type=int, default=10,
                        help='Number of warmup iterations')
    parser.add_argument('--queue_depth', type=int, default=8,
                        help='Queue depth for split mode')
    parser.add_argument('--cpu_pinning', type=str, default='none',
                        choices=['none', 'mode1', 'mode2'],
                        help='CPU pinning mode for split worker')
    parser.add_argument('--enable_nvtx', type=int, default=0,
                        help='Enable NVTX profiling (0 or 1)')
    parser.add_argument('--output', type=str, default='results/bench_runs.csv',
                        help='Output CSV file path')
    args = parser.parse_args()

    # Set NVTX environment variable
    os.environ['ENABLE_NVTX'] = str(args.enable_nvtx)

    # Warn if NVTX is enabled (results should not be used for final benchmarks)
    if args.enable_nvtx:
        print("WARNING: NVTX profiling enabled. Results should NOT be used for final benchmarks.")
        print()

    print(f"Benchmarking {args.model} in {args.mode} mode")
    print(f"  Batch size: {args.batch}")
    print(f"  Iterations: {args.iters} (warmup: {args.warmup})")
    if args.mode == 'split':
        print(f"  Queue depth: {args.queue_depth}")
        print(f"  CPU pinning: {args.cpu_pinning}")
    print()

    # Run benchmark
    if args.mode == 'baseline':
        model = get_model(args.model, device='cuda')
        stats = benchmark_baseline(model, args.batch, args.iters, args.warmup)
    else:
        stats = benchmark_split(
            args.model, args.batch, args.iters, args.warmup,
            args.queue_depth, args.cpu_pinning
        )

    # Print results
    print(f"Results:")
    print(f"  Throughput: {stats['throughput_imgs_per_sec']:.2f} imgs/sec")
    print(f"  Latency p50: {stats['latency_p50_ms']:.2f} ms")
    print(f"  Latency p95: {stats['latency_p95_ms']:.2f} ms")
    print(f"  Latency mean: {stats['latency_mean_ms']:.2f} ms")

    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'git_commit': get_git_commit(),
        'model': args.model,
        'mode': args.mode,
        'batch_size': args.batch,
        'iters': args.iters,
        'warmup': args.warmup,
        'queue_depth': args.queue_depth if args.mode == 'split' else 0,
        'cpu_pinning': args.cpu_pinning if args.mode == 'split' else 'none',
        'enable_nvtx': args.enable_nvtx,
        **stats
    }
    save_results(results, args.output)


if __name__ == '__main__':
    main()
