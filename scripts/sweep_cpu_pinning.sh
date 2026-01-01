#!/bin/bash
# Sweep CPU pinning modes for split mode
# Usage: bash scripts/sweep_cpu_pinning.sh --model resnet18 --batch 8 --queue_depth 8

set -e

MODEL=""
BATCH=8
QUEUE_DEPTH=8
ITERS=100
WARMUP=20

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --batch)
            BATCH="$2"
            shift 2
            ;;
        --queue_depth)
            QUEUE_DEPTH="$2"
            shift 2
            ;;
        --iters)
            ITERS="$2"
            shift 2
            ;;
        --warmup)
            WARMUP="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$MODEL" ]; then
    echo "Usage: bash scripts/sweep_cpu_pinning.sh --model {resnet18,resnet50} [--batch N] [--queue_depth N]"
    exit 1
fi

PINNING_MODES="none mode1 mode2"

# Ensure results directory exists
mkdir -p results

echo "CPU pinning sweep for $MODEL (batch=$BATCH, queue_depth=$QUEUE_DEPTH)"
echo "Pinning modes: $PINNING_MODES"
echo

for PIN in $PINNING_MODES; do
    echo "=== CPU pinning: $PIN ==="
    python3 -m src.bench.bench \
        --model "$MODEL" \
        --mode split \
        --batch "$BATCH" \
        --queue_depth "$QUEUE_DEPTH" \
        --cpu_pinning "$PIN" \
        --iters "$ITERS" \
        --warmup "$WARMUP" \
        --enable_nvtx 0 \
        --output results/bench_runs.csv
    echo
done

echo "CPU pinning sweep complete. Results in results/bench_runs.csv"
