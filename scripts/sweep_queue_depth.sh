#!/bin/bash
# Sweep queue depths for split mode
# Usage: bash scripts/sweep_queue_depth.sh --model resnet18 --batch 8

set -e

MODEL=""
BATCH=8
ITERS=100
WARMUP=20
CPU_PINNING="none"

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
        --iters)
            ITERS="$2"
            shift 2
            ;;
        --warmup)
            WARMUP="$2"
            shift 2
            ;;
        --cpu_pinning)
            CPU_PINNING="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$MODEL" ]; then
    echo "Usage: bash scripts/sweep_queue_depth.sh --model {resnet18,resnet50} [--batch N]"
    exit 1
fi

QUEUE_DEPTHS="2 4 8 16 32"

# Ensure results directory exists
mkdir -p results

echo "Queue depth sweep for $MODEL (batch=$BATCH)"
echo "Queue depths: $QUEUE_DEPTHS"
echo

for QD in $QUEUE_DEPTHS; do
    echo "=== Queue depth: $QD ==="
    python3 -m src.bench.bench \
        --model "$MODEL" \
        --mode split \
        --batch "$BATCH" \
        --queue_depth "$QD" \
        --cpu_pinning "$CPU_PINNING" \
        --iters "$ITERS" \
        --warmup "$WARMUP" \
        --enable_nvtx 0 \
        --output results/bench_runs.csv
    echo
done

echo "Queue depth sweep complete. Results in results/bench_runs.csv"
