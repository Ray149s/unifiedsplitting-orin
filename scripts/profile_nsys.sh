#!/bin/bash
# Nsight Systems profiling script for UnifiedSplitting
# Usage: ENABLE_NVTX=1 bash scripts/profile_nsys.sh --model resnet18 --mode split --batch 8 --queue_depth 8

set -e

# Parse arguments
MODEL=""
MODE=""
BATCH=8
QUEUE_DEPTH=8
ITERS=50
WARMUP=10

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

if [ -z "$MODEL" ] || [ -z "$MODE" ]; then
    echo "Usage: bash scripts/profile_nsys.sh --model {resnet18,resnet50} --mode {baseline,split} [--batch N] [--queue_depth N]"
    exit 1
fi

# Create output directory
mkdir -p results/nsys

# Generate output filename
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
NVTX_STR=""
if [ "${ENABLE_NVTX:-0}" = "1" ]; then
    NVTX_STR="_nvtx"
fi

OUTPUT_NAME="${MODEL}_${MODE}_b${BATCH}"
if [ "$MODE" = "split" ]; then
    OUTPUT_NAME="${OUTPUT_NAME}_q${QUEUE_DEPTH}"
fi
OUTPUT_NAME="${OUTPUT_NAME}${NVTX_STR}_${TIMESTAMP}"

echo "Profiling: $MODEL in $MODE mode"
echo "  Batch size: $BATCH"
echo "  Queue depth: $QUEUE_DEPTH (if split)"
echo "  Iterations: $ITERS (warmup: $WARMUP)"
echo "  NVTX enabled: ${ENABLE_NVTX:-0}"
echo "  Output: results/nsys/${OUTPUT_NAME}.nsys-rep"
echo

# Build command
CMD="python3 -m src.bench.bench --model $MODEL --mode $MODE --batch $BATCH --iters $ITERS --warmup $WARMUP"
if [ "$MODE" = "split" ]; then
    CMD="$CMD --queue_depth $QUEUE_DEPTH"
fi
CMD="$CMD --enable_nvtx ${ENABLE_NVTX:-0}"

# Run nsys profile
nsys profile \
    --output "results/nsys/${OUTPUT_NAME}" \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --force-overwrite=true \
    $CMD

echo
echo "Profile saved to: results/nsys/${OUTPUT_NAME}.nsys-rep"
