"""VectorFlow: Simple C++ and CUDA-accelerated matrix & neural network library."""

from ._core import Model, add, has_cuda, multiply, subtract, transpose

__version__ = "0.1.0"
__all__ = [
    "Model",
    "add",
    "subtract",
    "multiply",
    "transpose",
    "has_cuda",
    "__version__",
]
