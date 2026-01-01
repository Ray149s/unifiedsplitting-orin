"""
Split Pipeline: GPU backbone + CPU FC with pipelined execution.

The pipeline runs the backbone (all layers except FC) on GPU, then transfers
features to CPU where a worker thread runs the FC layer. This allows overlapping
GPU computation for batch N+1 with CPU FC for batch N.

Design:
- Stage A (GPU): conv1 -> bn1 -> relu -> maxpool -> layer1-4 -> avgpool -> flatten
- Stage B (CPU): fc layer only
- Queue connects GPU output to CPU worker
- Optional NVTX ranges for profiling (controlled by ENABLE_NVTX env var)
- CPU pinning modes for worker thread affinity
"""

import itertools
import os
import queue
import threading
from typing import Dict, Optional, Tuple

import torch

from src.models.resnet import make_split_resnet18, make_split_resnet50

# NVTX support (only active when ENABLE_NVTX=1)
_nvtx_enabled = False


def _nvtx_range_push(name: str):
    """Push NVTX range if enabled."""
    if _nvtx_enabled:
        torch.cuda.nvtx.range_push(name)


def _nvtx_range_pop():
    """Pop NVTX range if enabled."""
    if _nvtx_enabled:
        torch.cuda.nvtx.range_pop()


def _init_nvtx():
    """Initialize NVTX based on environment variable."""
    global _nvtx_enabled
    _nvtx_enabled = os.environ.get('ENABLE_NVTX', '0') == '1'


def _apply_cpu_pinning(mode: str):
    """
    Apply CPU pinning to the current thread.

    Modes:
    - 'none': No pinning
    - 'mode1': Pin to first half of cores (0-5 on 12-core Orin)
    - 'mode2': Pin to second half of cores (6-11 on 12-core Orin)
    """
    if mode == 'none':
        return

    try:
        import os
        cpu_count = os.cpu_count() or 12  # Default to 12 for Orin

        if mode == 'mode1':
            # First half of cores
            cores = set(range(cpu_count // 2))
        elif mode == 'mode2':
            # Second half of cores
            cores = set(range(cpu_count // 2, cpu_count))
        else:
            return

        os.sched_setaffinity(0, cores)
    except (AttributeError, OSError):
        # sched_setaffinity not available on all platforms
        pass


class _StopSignal:
    """Sentinel to signal worker thread to stop."""
    pass


class SplitPipeline:
    """
    Pipelined split inference: GPU backbone + CPU FC.

    The pipeline allows overlapping:
    - GPU processes batch N+1 backbone
    - CPU processes batch N FC

    Usage:
        with SplitPipeline('resnet18', queue_depth=8) as pipeline:
            output = pipeline.run_sync(input_tensor)

    Or manually:
        pipeline = SplitPipeline('resnet18', queue_depth=8)
        output = pipeline.run_sync(input_tensor)
        pipeline.shutdown()

    Note: run_sync is NOT thread-safe for concurrent callers. Use separate
    pipeline instances or external synchronization for multi-threaded use.
    """

    def __init__(self, model_name: str, queue_depth: int = 8,
                 cpu_pinning: str = 'none'):
        """
        Initialize split pipeline.

        Args:
            model_name: 'resnet18' or 'resnet50'
            queue_depth: Max items in queue between GPU and CPU stages
            cpu_pinning: CPU pinning mode ('none', 'mode1', 'mode2')
        """
        _init_nvtx()

        self.model_name = model_name
        self.queue_depth = queue_depth
        self.cpu_pinning = cpu_pinning

        # Load split model
        if model_name == 'resnet18':
            self.backbone, self.fc_head = make_split_resnet18(
                backbone_device='cuda', fc_device='cpu'
            )
        elif model_name == 'resnet50':
            self.backbone, self.fc_head = make_split_resnet50(
                backbone_device='cuda', fc_device='cpu'
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

        # Thread-safe request ID counter (avoids id(x) collision after GC)
        self._request_counter = itertools.count()

        # Queue for features (GPU -> CPU transfer point)
        self.feature_queue = queue.Queue(maxsize=queue_depth)

        # Dictionary for results keyed by request_id (thread-safe access via lock)
        self._results: Dict[int, torch.Tensor] = {}
        self._results_lock = threading.Lock()
        self._results_ready = threading.Condition(self._results_lock)

        # Start CPU worker thread
        self._shutdown_flag = False
        self._worker = threading.Thread(target=self._cpu_worker, daemon=True)
        self._worker.start()

    def _cpu_worker(self):
        """Worker thread that runs FC on CPU."""
        _apply_cpu_pinning(self.cpu_pinning)

        while True:
            try:
                item = self.feature_queue.get(timeout=0.1)
            except queue.Empty:
                if self._shutdown_flag:
                    break
                continue

            if isinstance(item, _StopSignal):
                break

            features_cpu, request_id = item

            _nvtx_range_push("cpu_fc")
            try:
                with torch.no_grad():
                    output = self.fc_head(features_cpu)
            finally:
                _nvtx_range_pop()

            # Store result in dictionary and notify waiting threads
            with self._results_ready:
                self._results[request_id] = output
                self._results_ready.notify_all()

    def run_sync(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run synchronous inference through the split pipeline.

        Args:
            x: Input tensor on GPU (N, 3, 224, 224)

        Returns:
            Output tensor on CPU (N, 1000)
        """
        request_id = next(self._request_counter)

        # GPU backbone
        _nvtx_range_push("gpu_backbone")
        try:
            with torch.no_grad():
                features = self.backbone(x)
        finally:
            _nvtx_range_pop()

        # Transfer to CPU (explicit sync point)
        _nvtx_range_push("gpu_to_cpu_transfer")
        try:
            features_cpu = features.cpu()
        finally:
            _nvtx_range_pop()

        # Enqueue for CPU worker
        _nvtx_range_push("enqueue")
        try:
            self.feature_queue.put((features_cpu, request_id))
        finally:
            _nvtx_range_pop()

        # Wait for result using condition variable (no infinite loop risk)
        _nvtx_range_push("wait_result")
        try:
            with self._results_ready:
                while request_id not in self._results:
                    self._results_ready.wait()
                output = self._results.pop(request_id)
                return output
        finally:
            _nvtx_range_pop()

    def run_async_submit(self, x: torch.Tensor) -> int:
        """
        Submit input for async processing. Returns request ID.

        Use run_async_get() to retrieve the result.
        """
        request_id = next(self._request_counter)

        _nvtx_range_push("gpu_backbone")
        try:
            with torch.no_grad():
                features = self.backbone(x)
        finally:
            _nvtx_range_pop()

        _nvtx_range_push("gpu_to_cpu_transfer")
        try:
            features_cpu = features.cpu()
        finally:
            _nvtx_range_pop()

        _nvtx_range_push("enqueue")
        try:
            self.feature_queue.put((features_cpu, request_id))
        finally:
            _nvtx_range_pop()

        return request_id

    def run_async_get(self, request_id: int, timeout: Optional[float] = None) -> torch.Tensor:
        """
        Get result for a previously submitted request.

        Args:
            request_id: ID returned by run_async_submit()
            timeout: Optional timeout in seconds

        Returns:
            Output tensor

        Raises:
            TimeoutError: If timeout expires before result is ready
        """
        _nvtx_range_push("wait_result")
        try:
            with self._results_ready:
                # Wait for result with optional timeout
                while request_id not in self._results:
                    if not self._results_ready.wait(timeout=timeout):
                        raise TimeoutError(f"Timeout waiting for request {request_id}")
                return self._results.pop(request_id)
        finally:
            _nvtx_range_pop()

    def shutdown(self):
        """Shutdown the pipeline and stop worker thread."""
        if self._shutdown_flag:
            return  # Already shut down
        self._shutdown_flag = True
        try:
            self.feature_queue.put(_StopSignal(), timeout=1.0)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures cleanup."""
        self.shutdown()
        return False

    def __del__(self):
        """Cleanup on deletion (fallback, prefer context manager)."""
        self.shutdown()


class PipelinedBatchRunner:
    """
    Runs multiple batches through the pipeline with true pipelining.

    This class demonstrates full pipeline utilization where GPU processes
    batch N+1 while CPU processes batch N.
    """

    def __init__(self, pipeline: SplitPipeline):
        self.pipeline = pipeline

    def run_batches(self, batches: list) -> list:
        """
        Run multiple batches with pipelined execution.

        Args:
            batches: List of input tensors

        Returns:
            List of output tensors in same order
        """
        if len(batches) == 0:
            return []

        if len(batches) == 1:
            return [self.pipeline.run_sync(batches[0])]

        outputs = [None] * len(batches)
        pending_requests = []  # (request_id, batch_index)

        # Submit all batches
        for i, batch in enumerate(batches):
            req_id = self.pipeline.run_async_submit(batch)
            pending_requests.append((req_id, i))

        # Collect results (may come out of order in theory, but in practice FIFO)
        for req_id, batch_idx in pending_requests:
            output = self.pipeline.run_async_get(req_id)
            outputs[batch_idx] = output

        return outputs
