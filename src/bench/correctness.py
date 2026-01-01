"""
Correctness harness for UnifiedSplitting.

Verifies that split mode produces the same outputs as baseline mode.
FP32 tolerance: 1e-4 relative, 1e-3 absolute (accounting for CPU vs GPU numerical differences).

Usage:
    python3 -m src.bench.correctness --model resnet18 --batch 2
    python3 -m src.bench.correctness --model resnet50 --batch 2
"""

import argparse
import sys

import torch

from src.models.resnet import get_model, make_split_resnet18, make_split_resnet50


def check_correctness(model_name: str, batch_size: int, num_tests: int = 5,
                      rtol: float = 1e-4, atol: float = 1e-3) -> bool:
    """
    Check that split mode produces same outputs as baseline.

    Args:
        model_name: 'resnet18' or 'resnet50'
        batch_size: Batch size to test
        num_tests: Number of random inputs to test
        rtol: Relative tolerance for allclose
        atol: Absolute tolerance for allclose

    Returns:
        True if all tests pass, False otherwise
    """
    print(f"Correctness check: {model_name}, batch={batch_size}")
    print(f"  Tolerance: rtol={rtol}, atol={atol}")
    print(f"  Running {num_tests} tests...")
    print()

    # Load baseline model (full GPU)
    baseline_model = get_model(model_name, device='cuda')

    # Load split model (backbone GPU, FC CPU)
    if model_name == 'resnet18':
        backbone, fc_head = make_split_resnet18(backbone_device='cuda', fc_device='cpu')
    else:
        backbone, fc_head = make_split_resnet50(backbone_device='cuda', fc_device='cpu')

    all_passed = True
    max_abs_diff = 0.0
    max_rel_diff = 0.0

    for i in range(num_tests):
        # Generate random input
        torch.manual_seed(42 + i)
        x = torch.randn(batch_size, 3, 224, 224, device='cuda', dtype=torch.float32)

        # Baseline forward pass
        with torch.no_grad():
            baseline_out = baseline_model(x)
        torch.cuda.synchronize()

        # Split forward pass
        with torch.no_grad():
            # GPU backbone
            features = backbone(x)
            torch.cuda.synchronize()
            # Transfer to CPU
            features_cpu = features.cpu()
            # CPU FC
            split_out = fc_head(features_cpu)

        # Compare outputs (bring baseline to CPU for comparison)
        baseline_cpu = baseline_out.cpu()

        # Calculate differences
        abs_diff = torch.abs(baseline_cpu - split_out)
        max_abs = abs_diff.max().item()
        max_abs_diff = max(max_abs_diff, max_abs)

        # Relative difference (avoid division by zero)
        baseline_abs = torch.abs(baseline_cpu)
        rel_diff = abs_diff / (baseline_abs + 1e-8)
        max_rel = rel_diff.max().item()
        max_rel_diff = max(max_rel_diff, max_rel)

        # Check if outputs match within tolerance
        match = torch.allclose(baseline_cpu, split_out, rtol=rtol, atol=atol)

        status = "PASS" if match else "FAIL"
        print(f"  Test {i+1}/{num_tests}: {status} (max_abs={max_abs:.2e}, max_rel={max_rel:.2e})")

        if not match:
            all_passed = False
            # Print more details on failure
            print(f"    Baseline output shape: {baseline_cpu.shape}")
            print(f"    Split output shape: {split_out.shape}")
            print(f"    Baseline sample: {baseline_cpu[0, :5].tolist()}")
            print(f"    Split sample: {split_out[0, :5].tolist()}")

    print()
    print(f"Summary:")
    print(f"  Max absolute difference: {max_abs_diff:.2e}")
    print(f"  Max relative difference: {max_rel_diff:.2e}")
    print(f"  Overall: {'PASS' if all_passed else 'FAIL'}")

    return all_passed


def check_split_pipeline_correctness(model_name: str, batch_size: int,
                                     num_tests: int = 5, queue_depth: int = 4,
                                     rtol: float = 1e-4, atol: float = 1e-3) -> bool:
    """
    Check that the full split pipeline produces same outputs as baseline.

    This tests the actual pipeline implementation with threading.
    """
    from src.pipeline.split_fc import SplitPipeline

    print(f"Pipeline correctness check: {model_name}, batch={batch_size}, queue_depth={queue_depth}")
    print(f"  Tolerance: rtol={rtol}, atol={atol}")
    print(f"  Running {num_tests} tests...")
    print()

    # Load baseline model
    baseline_model = get_model(model_name, device='cuda')

    # Create pipeline
    pipeline = SplitPipeline(model_name=model_name, queue_depth=queue_depth, cpu_pinning='none')

    all_passed = True
    max_abs_diff = 0.0
    max_rel_diff = 0.0

    try:
        for i in range(num_tests):
            # Generate random input
            torch.manual_seed(42 + i)
            x = torch.randn(batch_size, 3, 224, 224, device='cuda', dtype=torch.float32)

            # Baseline forward pass
            with torch.no_grad():
                baseline_out = baseline_model(x)
            torch.cuda.synchronize()
            baseline_cpu = baseline_out.cpu()

            # Pipeline forward pass
            pipeline_out = pipeline.run_sync(x)
            torch.cuda.synchronize()

            # Ensure pipeline output is on CPU for comparison
            if pipeline_out.device.type != 'cpu':
                pipeline_out = pipeline_out.cpu()

            # Calculate differences
            abs_diff = torch.abs(baseline_cpu - pipeline_out)
            max_abs = abs_diff.max().item()
            max_abs_diff = max(max_abs_diff, max_abs)

            baseline_abs = torch.abs(baseline_cpu)
            rel_diff = abs_diff / (baseline_abs + 1e-8)
            max_rel = rel_diff.max().item()
            max_rel_diff = max(max_rel_diff, max_rel)

            match = torch.allclose(baseline_cpu, pipeline_out, rtol=rtol, atol=atol)
            status = "PASS" if match else "FAIL"
            print(f"  Test {i+1}/{num_tests}: {status} (max_abs={max_abs:.2e}, max_rel={max_rel:.2e})")

            if not match:
                all_passed = False

    finally:
        pipeline.shutdown()

    print()
    print(f"Summary:")
    print(f"  Max absolute difference: {max_abs_diff:.2e}")
    print(f"  Max relative difference: {max_rel_diff:.2e}")
    print(f"  Overall: {'PASS' if all_passed else 'FAIL'}")

    return all_passed


def main():
    parser = argparse.ArgumentParser(description='UnifiedSplitting Correctness Harness')
    parser.add_argument('--model', type=str, required=True,
                        choices=['resnet18', 'resnet50'],
                        help='Model to test')
    parser.add_argument('--batch', type=int, default=2,
                        help='Batch size')
    parser.add_argument('--num_tests', type=int, default=5,
                        help='Number of random inputs to test')
    parser.add_argument('--rtol', type=float, default=1e-4,
                        help='Relative tolerance')
    parser.add_argument('--atol', type=float, default=1e-3,
                        help='Absolute tolerance')
    parser.add_argument('--queue_depth', type=int, default=4,
                        help='Queue depth for pipeline test')
    parser.add_argument('--skip_pipeline', action='store_true',
                        help='Skip pipeline correctness test')
    args = parser.parse_args()

    print("=" * 60)
    print("UnifiedSplitting Correctness Verification")
    print("=" * 60)
    print()

    # Test 1: Direct split (no pipeline)
    print("-" * 60)
    print("Test 1: Direct split (backbone + FC, no pipeline)")
    print("-" * 60)
    direct_pass = check_correctness(
        args.model, args.batch, args.num_tests, args.rtol, args.atol
    )
    print()

    # Test 2: Full pipeline
    if not args.skip_pipeline:
        print("-" * 60)
        print("Test 2: Full split pipeline (with threading)")
        print("-" * 60)
        pipeline_pass = check_split_pipeline_correctness(
            args.model, args.batch, args.num_tests, args.queue_depth, args.rtol, args.atol
        )
    else:
        print("Skipping pipeline test")
        pipeline_pass = True

    print()
    print("=" * 60)
    overall_pass = direct_pass and pipeline_pass
    print(f"FINAL RESULT: {'PASS' if overall_pass else 'FAIL'}")
    print("=" * 60)

    sys.exit(0 if overall_pass else 1)


if __name__ == '__main__':
    main()
