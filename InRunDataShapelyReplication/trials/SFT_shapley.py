print('---------------------')

import time
import torch
import numpy as np

def benchmark_step(step_fn, warmup=10, iterations=100):
    # Warmup
    for _ in range(warmup):
        step_fn()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []

    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        step_fn()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        times.append(time.perf_counter() - start)

    return {
        "mean": np.mean(times),
        "median": np.median(times),
        "std": np.std(times),
        "min": np.min(times),
        "max": np.max(times),
    }

def baseline_step():
    # Your existing implementation
    pass

def combined_step():
    # Your new implementation
    pass


#results = {}
#
#for name, step_fn in [
#    ("baseline", baseline_step),
#    ("combined", combined_step)
#]:
#    with mlflow.start_run(run_name=name):
#
#        mlflow.log_params({
#            "warmup_iterations": 10,
#            "benchmark_iterations": 100,
#            "device": str(device),
#            "batch_size": batch_size,
#            "sequence_length": block_size,
#        })
#
#        if torch.cuda.is_available():
#            torch.cuda.reset_peak_memory_stats()
#
#        stats = benchmark_step(step_fn)
#
#        results[name] = stats
#
#        mlflow.log_metrics({
#            "mean_step_time": stats["mean"],
#            "median_step_time": stats["median"],
#            "std_step_time": stats["std"],
#            "min_step_time": stats["min"],
#            "max_step_time": stats["max"],
#            "peak_gpu_memory_mb": (
#                torch.cuda.max_memory_allocated() / 1024**2
#                if torch.cuda.is_available() else 0
#            )
#        })
#
#speedup = (
#    results["baseline"]["median"] /
#    results["combined"]["median"]
#)
#
#print(f"Speedup: {speedup:.2f}x")
#print(
#    f"Time reduction: "
#    f"{(1 - 1/speedup) * 100:.2f}%"
#)