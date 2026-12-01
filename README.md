# KernelForge AI

Local CPU/GPU kernel benchmarking and inference performance workbench.

## Business problem

AI systems engineers need reproducible latency comparisons, numerical checks and clear records of the backend and hardware used.

## Intended users

Inference engineers, performance engineers and applied ML developers.

## Implemented capabilities

NumPy and optional PyTorch benchmark paths, a custom Triton vector-add path and autotuning sweep, environment probing, and generation of example serving configuration and client code.

## System architecture

```mermaid
flowchart LR
    UI[Streamlit lab] --> Probe[System capability probe]
    UI --> Runner[Benchmark runner]
    Runner --> CPU[NumPy and optional PyTorch CPU]
    Runner --> GPU[Optional CUDA and Triton]
    Runner --> Metrics[Timing and correctness]
    UI --> Export[Serving configuration ZIP]
```

## Technology stack

Python, NumPy, Streamlit, optional PyTorch/CUDA/Triton and pytest.

## Repository structure

`src/` contains the benchmark, inference and serving export logic. `sample_kernels/` contains editable templates. `examples/` contains a CPU runner.

## Quick start

From a fresh clone, activate a Python virtual environment before installing dependencies. The terminal examples below use separate shell commands from the same start directory unless the snippet changes directory.

```bash
python -m pip install -r requirements.txt pytest
streamlit run app.py --server.address 127.0.0.1
```

## Reproducible demonstration

Run from the project directory containing the installed source. For the repositories with a nested app, follow the working directory shown in the command.

```bash
python -m examples.cpu_benchmark
```

### Example input and output

One verified Linux x86_64 run with Python 3.12.14 and NumPy 2.5.5 reported NumPy on CPU, float32, 1,000,000 elements, p50 0.088 ms, p95 0.104 ms and max absolute error 0.0. It uses seeded inputs, three warmups and 20 timed repeats. The NumPy error is a repeatability check against its reference. Timing varies by host.

## Testing

Install pytest if your project requirements did not already install it.

```bash
python -m pytest -q
```

## Security and privacy

Use trusted Python and kernel inputs. Serving export contains templates and a generated client. Review them before running a serving stack.

## Deployment boundaries

Use the terminal runner or local UI to explore backends. For GPU validation, install PyTorch and Triton compatible with the local driver, record their versions and GPU identity in System Check, enable CUDA and Triton in the benchmark panel, and compare the vector-add result with the CPU reference. Report only rows with status ok and an explicitly named backend.

## Known limitations

GPU results were not captured in the verified CPU run. Custom execution covers Triton vector add. Other Triton samples are templates. Throughput and bandwidth are estimates. Export does not include model weights.

## Roadmap

Add broader cross-backend parity checks, fixed hardware profiles and a serving integration smoke test.

## License

No standalone license file was found in this checkout.
