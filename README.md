# VectorFlow

A simple C++17 matrix and neural network library accelerated with CUDA and exposed through a clean Python API.

## Structure

- `include/vectorflow/` — C++ public headers (`matrix.hpp`, `model.hpp`, `cuda_ops.hpp`)
- `src/` — C++ implementation, CUDA kernels (`cuda_ops.cu`), and Python C-API bindings (`python_bindings.cpp`)
- `vectorflow/` — Python package wrapping the compiled `_core` extension
- `tests/` — C++ and Python test suites

## Installation (Python)

From the repository root:

```bash
pip install --no-build-isolation .
```

Or build in-place for local development:

```bash
python3 setup.py build_ext --inplace
```

If `nvcc` (CUDA Toolkit) is installed, `setup.py` automatically compiles `src/cuda_ops.cu` and links against `cudart`. Otherwise, it builds with the CPU C++ backend. Set `VECTORFLOW_NO_CUDA=1` to force a CPU-only build.

## Python API

```python
import vectorflow

print("CUDA active:", vectorflow.has_cuda())

a = [[1.0, 2.0], [3.0, 4.0]]
b = [[5.0, 6.0], [7.0, 8.0]]

c_add = vectorflow.add(a, b)
c_sub = vectorflow.subtract(a, b)
c_mul = vectorflow.multiply(a, b)
a_t = vectorflow.transpose(a)

# Train a small MLP on XOR
x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
y = [[0.0], [1.0], [1.0], [0.0]]

model = vectorflow.Model([2, 6, 1], activation="sigmoid", seed=42)
losses = model.train(x, y, epochs=2000, learning_rate=0.5)
preds = model.predict(x)
```

Inputs can be nested Python lists/tuples or any 2D buffer-protocol object (such as NumPy arrays).

## C++ Build & Tests (CMake)

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Python Tests

```bash
python3 -m unittest discover -s tests -v
```
