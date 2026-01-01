#!/bin/bash
# Run benchmark wrapper script
# Usage: bash scripts/run_bench.sh --model resnet18 --mode baseline --batch 8
# Usage: bash scripts/run_bench.sh --model resnet18 --mode split --batch 8 --queue_depth 8

set -e

# Ensure results directory exists
mkdir -p results

# Default values (can be overridden via command line)
ITERS=${ITERS:-100}
WARMUP=${WARMUP:-20}
OUTPUT=${OUTPUT:-"results/bench_runs.csv"}

# Pass all arguments through to Python, with defaults for iters/warmup/output
# User can override these via command line args which take precedence
python3 -m src.bench.bench \
    --iters "$ITERS" \
    --warmup "$WARMUP" \
    --output "$OUTPUT" \
    --enable_nvtx 0 \
    "$@"
