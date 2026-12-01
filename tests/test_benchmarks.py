import zipfile
from io import BytesIO

import numpy as np
import pytest

from src.benchmarks import run_numpy_benchmark, run_torch_benchmark
from src.serving_export import make_serving_export_zip


@pytest.mark.parametrize("operation", ["vector_add", "reduction_sum", "softmax", "gelu", "layer_norm", "matmul"])
def test_numpy_runs_on_cpu(operation):
    result = run_numpy_benchmark(operation, n=2048, matrix_dim=8, dtype="fp32", repeats=2)
    assert (result.backend, result.device, result.status) == ("NumPy", "CPU", "ok")
    assert result.p50_ms >= 0
    assert np.isfinite(result.correctness_error)
    assert result.correctness_error <= 1e-6


def test_torch_cpu_matches_numpy():
    pytest.importorskip("torch")
    result = run_torch_benchmark("vector_add", n=1025, matrix_dim=8, dtype="fp32", repeats=2)
    assert result.status == "ok"
    assert result.correctness_error <= 1e-6


def test_serving_archive_contains_config_and_valid_python():
    archive = make_serving_export_zip("demo", 8, 16, 4, "onnxruntime", False)
    with zipfile.ZipFile(BytesIO(archive)) as bundle:
        config_path = next(name for name in bundle.namelist() if name.endswith("config.pbtxt"))
        config = bundle.read(config_path).decode()
        assert 'name: "demo"' in config
        assert "max_batch_size: 8" in config
        assert "dims: [ 16 ]" in config
        assert "dynamic_batching {" not in config
        client = next(name for name in bundle.namelist() if name.endswith(".py"))
        compile(bundle.read(client), client, "exec")


def test_serving_configuration_respects_max_batch_size():
    from src.serving_export import make_config_pbtxt

    config = make_config_pbtxt("demo", 8, 16, 4)
    assert "preferred_batch_size: [ 4, 8 ]" in config
    config = make_config_pbtxt("demo", 0, 16, 4)
    assert "dynamic_batching {" not in config
