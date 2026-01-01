#!/bin/bash
# Sweep batch sizes for baseline or split mode
# Usage: bash scripts/sweep_batch_sizes.sh --model resnet18 --mode baseline
# Usage: bash scripts/sweep_batch_sizes.sh --model resnet18 --mode split --queue_depth 8

set -e

MODEL=""
MODE=""
QUEUE_DEPTH=8
ITERS=100
WARMUP=20
CPU_PINNING="none"

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --mode)
            MODE="$2"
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

if [ -z "$MODEL" ] || [ -z "$MODE" ]; then
    echo "Usage: bash scripts/sweep_batch_sizes.sh --model {resnet18,resnet50} --mode {baseline,split} [--queue_depth N]"
    exit 1
fi

BATCH_SIZES="1 2 4 8 16 32"

# Ensure results directory exists
mkdir -p results

echo "Batch size sweep for $MODEL in $MODE mode"
if [ "$MODE" = "split" ]; then
    echo "Queue depth: $QUEUE_DEPTH"
fi
echo "Batch sizes: $BATCH_SIZES"
echo

for BS in $BATCH_SIZES; do
    echo "=== Batch size: $BS ==="
    if [ "$MODE" = "split" ]; then
        python3 -m src.bench.bench \
            --model "$MODEL" \
            --mode "$MODE" \
            --batch "$BS" \
            --iters "$ITERS" \
            --warmup "$WARMUP" \
            --queue_depth "$QUEUE_DEPTH" \
            --cpu_pinning "$CPU_PINNING" \
            --enable_nvtx 0 \
            --output results/bench_runs.csv
    else
        python3 -m src.bench.bench \
            --model "$MODEL" \
            --mode "$MODE" \
            --batch "$BS" \
            --iters "$ITERS" \
            --warmup "$WARMUP" \
            --enable_nvtx 0 \
            --output results/bench_runs.csv
    fi
    echo
done

echo "Batch size sweep complete. Results in results/bench_runs.csv"
