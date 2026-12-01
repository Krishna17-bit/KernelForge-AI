import json
import platform

import numpy as np

from src.benchmarks import run_numpy_benchmark
from src.system_probe import probe_system


def main():
    result = run_numpy_benchmark("vector_add", n=1_000_000, matrix_dim=32, dtype="fp32", repeats=20)
    system = probe_system()
    print(json.dumps({
        "machine": platform.machine(),
        "platform": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "logical_cpu_count": system.cpu_count,
        "ram_gb": system.ram_gb,
        "cuda_available": system.cuda_available,
        "result": result.to_dict(),
    }, indent=2))


if __name__ == "__main__":
    main()
