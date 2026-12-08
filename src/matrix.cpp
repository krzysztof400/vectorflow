#include "vectorflow/matrix.hpp"
#include "vectorflow/cuda_ops.hpp"

#include <stdexcept>
#include <utility>

namespace vectorflow {

#ifndef USE_CUDA
bool cuda_available() {
    return false;
}
#endif

Matrix::Matrix(std::size_t r, std::size_t c, float init_val)
    : rows(r), cols(c), data(r * c, init_val) {}

Matrix::Matrix(std::size_t r, std::size_t c, std::vector<float> values)
    : rows(r), cols(c), data(std::move(values)) {
    if (data.size() != rows * cols) {
        throw std::invalid_argument("Matrix data size does not match rows * cols.");
    }
}

Matrix Matrix::from_2d(const std::vector<std::vector<float>>& values) {
    if (values.empty() || values[0].empty()) {
        throw std::invalid_argument("Matrix cannot be empty.");
    }
    std::size_t r = values.size();
    std::size_t c = values[0].size();
    std::vector<float> flat;
    flat.reserve(r * c);
    for (const auto& row : values) {
        if (row.size() != c) {
            throw std::invalid_argument("All rows in a matrix must have the same length.");
        }
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return Matrix(r, c, std::move(flat));
}

std::vector<std::vector<float>> Matrix::to_2d() const {
    std::vector<std::vector<float>> out(rows, std::vector<float>(cols));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out[r][c] = data[r * cols + c];
        }
    }
    return out;
}

namespace {

void validate_same_shape(const Matrix& a, const Matrix& b, const char* op) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument(std::string(op) + ": input matrices must be non-empty.");
    }
    if (a.rows != b.rows || a.cols != b.cols) {
        throw std::invalid_argument(std::string(op) + ": matrix dimensions must match.");
    }
}

}  // namespace

Matrix add(const Matrix& a, const Matrix& b, bool use_cuda) {
    validate_same_shape(a, b, "add");
    Matrix out(a.rows, a.cols);

#ifdef USE_CUDA
    if (use_cuda && cuda_available()) {
        matadd_cuda(a.data.data(), b.data.data(), out.data.data(), a.data.size());
        return out;
    }
#else
    (void)use_cuda;
#endif

    for (std::size_t i = 0; i < a.data.size(); ++i) {
        out.data[i] = a.data[i] + b.data[i];
    }
    return out;
}

Matrix subtract(const Matrix& a, const Matrix& b, bool use_cuda) {
    validate_same_shape(a, b, "subtract");
    Matrix out(a.rows, a.cols);

#ifdef USE_CUDA
    if (use_cuda && cuda_available()) {
        matsub_cuda(a.data.data(), b.data.data(), out.data.data(), a.data.size());
        return out;
    }
#else
    (void)use_cuda;
#endif

    for (std::size_t i = 0; i < a.data.size(); ++i) {
        out.data[i] = a.data[i] - b.data[i];
    }
    return out;
}

Matrix multiply(const Matrix& a, const Matrix& b, bool use_cuda) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument("multiply: input matrices must be non-empty.");
    }
    if (a.cols != b.rows) {
        throw std::invalid_argument("multiply: inner dimensions (A.cols and B.rows) must match.");
    }
    Matrix out(a.rows, b.cols, 0.0f);

#ifdef USE_CUDA
    if (use_cuda && cuda_available()) {
        matmul_cuda(a.data.data(), b.data.data(), out.data.data(), a.rows, a.cols, b.cols);
        return out;
    }
#else
    (void)use_cuda;
#endif

    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            float a_ik = a.data[i * a.cols + k];
            for (std::size_t j = 0; j < b.cols; ++j) {
                out.data[i * b.cols + j] += a_ik * b.data[k * b.cols + j];
            }
        }
    }
    return out;
}

Matrix transpose(const Matrix& a, bool use_cuda) {
    if (a.empty()) {
        throw std::invalid_argument("transpose: input matrix must be non-empty.");
    }
    Matrix out(a.cols, a.rows);

#ifdef USE_CUDA
    if (use_cuda && cuda_available()) {
        transpose_cuda(a.data.data(), out.data.data(), a.rows, a.cols);
        return out;
    }
#else
    (void)use_cuda;
#endif

    for (std::size_t r = 0; r < a.rows; ++r) {
        for (std::size_t c = 0; c < a.cols; ++c) {
            out.data[c * a.rows + r] = a.data[r * a.cols + c];
        }
    }
    return out;
}

}  // namespace vectorflow
