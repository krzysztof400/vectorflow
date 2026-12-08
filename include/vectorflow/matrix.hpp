#ifndef VECTORFLOW_MATRIX_HPP
#define VECTORFLOW_MATRIX_HPP

#include <cstddef>
#include <vector>

namespace vectorflow {

/// Row-major 2D matrix backed by contiguous float storage.
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<float> data;

    Matrix() = default;
    Matrix(std::size_t r, std::size_t c, float init_val = 0.0f);
    Matrix(std::size_t r, std::size_t c, std::vector<float> values);

    static Matrix from_2d(const std::vector<std::vector<float>>& values);
    std::vector<std::vector<float>> to_2d() const;

    float& at(std::size_t r, std::size_t c) { return data[r * cols + c]; }
    float at(std::size_t r, std::size_t c) const { return data[r * cols + c]; }
    bool empty() const { return rows == 0 || cols == 0; }
};

/// Elementwise matrix addition: A + B.
Matrix add(const Matrix& a, const Matrix& b, bool use_cuda = true);

/// Elementwise matrix subtraction: A - B.
Matrix subtract(const Matrix& a, const Matrix& b, bool use_cuda = true);

/// Matrix multiplication: A(m x k) * B(k x n).
Matrix multiply(const Matrix& a, const Matrix& b, bool use_cuda = true);

/// Matrix transpose: A^T(cols x rows).
Matrix transpose(const Matrix& a, bool use_cuda = true);

}  // namespace vectorflow

#endif  // VECTORFLOW_MATRIX_HPP
