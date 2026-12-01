import json
import platform

import numpy as np

from src.benchmarks import run_numpy_benchmark


def main():
    result = run_numpy_benchmark("vector_add", n=1_000_000, matrix_dim=32, dtype="fp32", repeats=20)
    print(json.dumps({
        "machine": platform.machine(),
        "platform": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "result": result.to_dict(),
    }, indent=2))


if __name__ == "__main__":
    main()
