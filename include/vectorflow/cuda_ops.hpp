#ifndef VECTORFLOW_CUDA_OPS_HPP
#define VECTORFLOW_CUDA_OPS_HPP

#include <cstddef>

namespace vectorflow {

/// Returns true if VectorFlow was compiled with CUDA support and at least one CUDA device is available.
bool cuda_available();

/// Elementwise addition: c[i] = a[i] + b[i].
void matadd_cuda(const float* a, const float* b, float* c, std::size_t size);

/// Elementwise subtraction: c[i] = a[i] - b[i].
void matsub_cuda(const float* a, const float* b, float* c, std::size_t size);

/// Matrix multiplication: C(m x n) = A(m x k) * B(k x n) in row-major order.
void matmul_cuda(const float* a, const float* b, float* c, std::size_t m, std::size_t k, std::size_t n);

/// Matrix transpose: B(cols x rows) = A(rows x cols)^T in row-major order.
void transpose_cuda(const float* a, float* b, std::size_t rows, std::size_t cols);

/// Fused linear layer forward pass: output(batch x out) = act(input(batch x in) * weights(in x out) + biases(out)).
/// activation: 0 = ReLU, 1 = Sigmoid, 2 = LeakyReLU, 3 = Linear.
void linear_forward_cuda(
    const float* input,
    const float* weights,
    const float* biases,
    float* output,
    std::size_t batch,
    std::size_t in_features,
    std::size_t out_features,
    int activation
);

}  // namespace vectorflow

#endif  // VECTORFLOW_CUDA_OPS_HPP
