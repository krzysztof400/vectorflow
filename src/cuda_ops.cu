#include "vectorflow/cuda_ops.hpp"

#include <cuda_runtime.h>
#include <math.h>
#include <stdexcept>
#include <string>

namespace vectorflow {
namespace {

constexpr int kBlockSize = 256;
constexpr int kTileSize = 16;

inline void check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : ptr_(nullptr) {
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr_, count * sizeof(T)), "cudaMalloc");
        }
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }

private:
    T* ptr_;
};

__device__ inline float apply_activation_device(int activation, float z) {
    switch (activation) {
        case 0:  // ReLU
            return z > 0.0f ? z : 0.0f;
        case 1:  // Sigmoid
            return 1.0f / (1.0f + expf(-z));
        case 2:  // LeakyReLU
            return z > 0.0f ? z : 0.01f * z;
        default:  // Linear
            return z;
    }
}

__global__ void matadd_kernel(const float* a, const float* b, float* c, std::size_t size) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        c[idx] = a[idx] + b[idx];
    }
}

__global__ void matsub_kernel(const float* a, const float* b, float* c, std::size_t size) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        c[idx] = a[idx] - b[idx];
    }
}

__global__ void matmul_tiled_kernel(
    const float* a,
    const float* b,
    float* c,
    std::size_t m,
    std::size_t k,
    std::size_t n
) {
    __shared__ float tile_a[kTileSize][kTileSize];
    __shared__ float tile_b[kTileSize][kTileSize];

    std::size_t row = static_cast<std::size_t>(blockIdx.y) * kTileSize + threadIdx.y;
    std::size_t col = static_cast<std::size_t>(blockIdx.x) * kTileSize + threadIdx.x;

    float acc = 0.0f;
    std::size_t num_tiles = (k + kTileSize - 1) / kTileSize;

    for (std::size_t t = 0; t < num_tiles; ++t) {
        std::size_t tiled_col = t * kTileSize + threadIdx.x;
        std::size_t tiled_row = t * kTileSize + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && tiled_col < k) ? a[row * k + tiled_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (tiled_row < k && col < n) ? b[tiled_row * n + col] : 0.0f;

        __syncthreads();

        for (int i = 0; i < kTileSize; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

__global__ void transpose_kernel(const float* a, float* b, std::size_t rows, std::size_t cols) {
    __shared__ float tile[kTileSize][kTileSize + 1];

    std::size_t col = static_cast<std::size_t>(blockIdx.x) * kTileSize + threadIdx.x;
    std::size_t row = static_cast<std::size_t>(blockIdx.y) * kTileSize + threadIdx.y;

    if (row < rows && col < cols) {
        tile[threadIdx.y][threadIdx.x] = a[row * cols + col];
    }

    __syncthreads();

    std::size_t out_col = static_cast<std::size_t>(blockIdx.y) * kTileSize + threadIdx.x;
    std::size_t out_row = static_cast<std::size_t>(blockIdx.x) * kTileSize + threadIdx.y;

    if (out_row < cols && out_col < rows) {
        b[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}

__global__ void linear_forward_kernel(
    const float* input,
    const float* weights,
    const float* biases,
    float* output,
    std::size_t batch,
    std::size_t in_features,
    std::size_t out_features,
    int activation
) {
    __shared__ float tile_in[kTileSize][kTileSize];
    __shared__ float tile_w[kTileSize][kTileSize];

    std::size_t row = static_cast<std::size_t>(blockIdx.y) * kTileSize + threadIdx.y;
    std::size_t col = static_cast<std::size_t>(blockIdx.x) * kTileSize + threadIdx.x;

    float acc = 0.0f;
    std::size_t num_tiles = (in_features + kTileSize - 1) / kTileSize;

    for (std::size_t t = 0; t < num_tiles; ++t) {
        std::size_t tiled_col = t * kTileSize + threadIdx.x;
        std::size_t tiled_row = t * kTileSize + threadIdx.y;

        tile_in[threadIdx.y][threadIdx.x] =
            (row < batch && tiled_col < in_features) ? input[row * in_features + tiled_col] : 0.0f;
        tile_w[threadIdx.y][threadIdx.x] =
            (tiled_row < in_features && col < out_features) ? weights[tiled_row * out_features + col] : 0.0f;

        __syncthreads();

        for (int i = 0; i < kTileSize; ++i) {
            acc += tile_in[threadIdx.y][i] * tile_w[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < batch && col < out_features) {
        output[row * out_features + col] = apply_activation_device(activation, acc + biases[col]);
    }
}

}  // namespace

bool cuda_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();  // clear sticky error when no driver/device is present
        return false;
    }
    return count > 0;
}

void matadd_cuda(const float* a, const float* b, float* c, std::size_t size) {
    if (size == 0) {
        return;
    }
    DeviceBuffer<float> d_a(size);
    DeviceBuffer<float> d_b(size);
    DeviceBuffer<float> d_c(size);

    check_cuda(cudaMemcpy(d_a.get(), a, size * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_a");
    check_cuda(cudaMemcpy(d_b.get(), b, size * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_b");

    unsigned int grid = static_cast<unsigned int>((size + kBlockSize - 1) / kBlockSize);
    matadd_kernel<<<grid, kBlockSize>>>(d_a.get(), d_b.get(), d_c.get(), size);
    check_cuda(cudaGetLastError(), "matadd_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "matadd_kernel sync");

    check_cuda(cudaMemcpy(c, d_c.get(), size * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy c");
}

void matsub_cuda(const float* a, const float* b, float* c, std::size_t size) {
    if (size == 0) {
        return;
    }
    DeviceBuffer<float> d_a(size);
    DeviceBuffer<float> d_b(size);
    DeviceBuffer<float> d_c(size);

    check_cuda(cudaMemcpy(d_a.get(), a, size * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_a");
    check_cuda(cudaMemcpy(d_b.get(), b, size * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_b");

    unsigned int grid = static_cast<unsigned int>((size + kBlockSize - 1) / kBlockSize);
    matsub_kernel<<<grid, kBlockSize>>>(d_a.get(), d_b.get(), d_c.get(), size);
    check_cuda(cudaGetLastError(), "matsub_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "matsub_kernel sync");

    check_cuda(cudaMemcpy(c, d_c.get(), size * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy c");
}

void matmul_cuda(const float* a, const float* b, float* c, std::size_t m, std::size_t k, std::size_t n) {
    if (m == 0 || k == 0 || n == 0) {
        return;
    }
    DeviceBuffer<float> d_a(m * k);
    DeviceBuffer<float> d_b(k * n);
    DeviceBuffer<float> d_c(m * n);

    check_cuda(cudaMemcpy(d_a.get(), a, m * k * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_a");
    check_cuda(cudaMemcpy(d_b.get(), b, k * n * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_b");

    dim3 threads(kTileSize, kTileSize);
    dim3 blocks(
        static_cast<unsigned int>((n + kTileSize - 1) / kTileSize),
        static_cast<unsigned int>((m + kTileSize - 1) / kTileSize)
    );
    matmul_tiled_kernel<<<blocks, threads>>>(d_a.get(), d_b.get(), d_c.get(), m, k, n);
    check_cuda(cudaGetLastError(), "matmul_tiled_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "matmul_tiled_kernel sync");

    check_cuda(cudaMemcpy(c, d_c.get(), m * n * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy c");
}

void transpose_cuda(const float* a, float* b, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) {
        return;
    }
    std::size_t total = rows * cols;
    DeviceBuffer<float> d_a(total);
    DeviceBuffer<float> d_b(total);

    check_cuda(cudaMemcpy(d_a.get(), a, total * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_a");

    dim3 threads(kTileSize, kTileSize);
    dim3 blocks(
        static_cast<unsigned int>((cols + kTileSize - 1) / kTileSize),
        static_cast<unsigned int>((rows + kTileSize - 1) / kTileSize)
    );
    transpose_kernel<<<blocks, threads>>>(d_a.get(), d_b.get(), rows, cols);
    check_cuda(cudaGetLastError(), "transpose_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "transpose_kernel sync");

    check_cuda(cudaMemcpy(b, d_b.get(), total * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy b");
}

void linear_forward_cuda(
    const float* input,
    const float* weights,
    const float* biases,
    float* output,
    std::size_t batch,
    std::size_t in_features,
    std::size_t out_features,
    int activation
) {
    if (batch == 0 || in_features == 0 || out_features == 0) {
        return;
    }
    DeviceBuffer<float> d_in(batch * in_features);
    DeviceBuffer<float> d_w(in_features * out_features);
    DeviceBuffer<float> d_b(out_features);
    DeviceBuffer<float> d_out(batch * out_features);

    check_cuda(cudaMemcpy(d_in.get(), input, batch * in_features * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_in");
    check_cuda(cudaMemcpy(d_w.get(), weights, in_features * out_features * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_w");
    check_cuda(cudaMemcpy(d_b.get(), biases, out_features * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_b");

    dim3 threads(kTileSize, kTileSize);
    dim3 blocks(
        static_cast<unsigned int>((out_features + kTileSize - 1) / kTileSize),
        static_cast<unsigned int>((batch + kTileSize - 1) / kTileSize)
    );
    linear_forward_kernel<<<blocks, threads>>>(
        d_in.get(), d_w.get(), d_b.get(), d_out.get(), batch, in_features, out_features, activation
    );
    check_cuda(cudaGetLastError(), "linear_forward_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "linear_forward_kernel sync");

    check_cuda(cudaMemcpy(output, d_out.get(), batch * out_features * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy d_out");
}

}  // namespace vectorflow
