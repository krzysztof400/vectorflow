#include "vectorflow/model.hpp"
#include "vectorflow/cuda_ops.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace vectorflow {

Activation parse_activation(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char ch : name) {
        lower.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (lower == "relu") return Activation::ReLU;
    if (lower == "sigmoid") return Activation::Sigmoid;
    if (lower == "leaky_relu" || lower == "leakyrelu") return Activation::LeakyReLU;
    if (lower == "linear" || lower == "none") return Activation::Linear;
    throw std::invalid_argument("Unsupported activation function: " + name);
}

std::string activation_name(Activation act) {
    switch (act) {
        case Activation::ReLU: return "relu";
        case Activation::Sigmoid: return "sigmoid";
        case Activation::LeakyReLU: return "leaky_relu";
        case Activation::Linear: return "linear";
    }
    return "unknown";
}

Model::Model(std::vector<int> layers, Activation activation, bool use_cuda, unsigned int seed)
    : layers_(std::move(layers)), activation_(activation), use_cuda_(use_cuda) {
    if (layers_.size() < 2) {
        throw std::invalid_argument("A neural network must have at least 2 layers (input and output).");
    }
    for (int size : layers_) {
        if (size <= 0) {
            throw std::invalid_argument("All layer sizes must be positive integers.");
        }
    }

    std::mt19937 rng(seed == 0 ? std::random_device{}() : seed);

    std::size_t num_transitions = layers_.size() - 1;
    weights_.resize(num_transitions);
    biases_.resize(num_transitions);

    for (std::size_t l = 0; l < num_transitions; ++l) {
        int in_size = layers_[l];
        int out_size = layers_[l + 1];

        float scale = (activation_ == Activation::ReLU || activation_ == Activation::LeakyReLU)
            ? std::sqrt(2.0f / static_cast<float>(in_size))
            : std::sqrt(2.0f / static_cast<float>(in_size + out_size));
        std::normal_distribution<float> dist(0.0f, scale);

        weights_[l].resize(static_cast<std::size_t>(in_size) * out_size);
        for (float& w : weights_[l]) {
            w = dist(rng);
        }
        biases_[l].assign(static_cast<std::size_t>(out_size), 0.0f);
    }
}

float Model::apply_activation(float z) const {
    switch (activation_) {
        case Activation::ReLU:
            return z > 0.0f ? z : 0.0f;
        case Activation::Sigmoid:
            return 1.0f / (1.0f + std::exp(-z));
        case Activation::LeakyReLU:
            return z > 0.0f ? z : 0.01f * z;
        case Activation::Linear:
            return z;
    }
    return z;
}

float Model::activation_derivative_from_output(float activated) const {
    switch (activation_) {
        case Activation::ReLU:
            return activated > 0.0f ? 1.0f : 0.0f;
        case Activation::Sigmoid:
            return activated * (1.0f - activated);
        case Activation::LeakyReLU:
            return activated > 0.0f ? 1.0f : 0.01f;
        case Activation::Linear:
            return 1.0f;
    }
    return 1.0f;
}

void Model::forward_layer(
    const float* input,
    std::size_t batch,
    std::size_t layer_idx,
    std::vector<float>& output
) const {
    std::size_t in_size = static_cast<std::size_t>(layers_[layer_idx]);
    std::size_t out_size = static_cast<std::size_t>(layers_[layer_idx + 1]);
    output.resize(batch * out_size);

#ifdef USE_CUDA
    if (use_cuda_ && cuda_available()) {
        linear_forward_cuda(
            input,
            weights_[layer_idx].data(),
            biases_[layer_idx].data(),
            output.data(),
            batch,
            in_size,
            out_size,
            static_cast<int>(activation_)
        );
        return;
    }
#endif

    const float* w = weights_[layer_idx].data();
    const float* b = biases_[layer_idx].data();
    for (std::size_t row = 0; row < batch; ++row) {
        const float* x_row = input + row * in_size;
        float* y_row = output.data() + row * out_size;
        for (std::size_t j = 0; j < out_size; ++j) {
            float z = b[j];
            for (std::size_t k = 0; k < in_size; ++k) {
                z += x_row[k] * w[k * out_size + j];
            }
            y_row[j] = apply_activation(z);
        }
    }
}

Matrix Model::predict(const Matrix& X) const {
    if (X.empty()) {
        throw std::invalid_argument("predict: input matrix must be non-empty.");
    }
    if (X.cols != static_cast<std::size_t>(layers_.front())) {
        throw std::invalid_argument("predict: input feature dimension does not match model input layer.");
    }

    std::size_t num_transitions = layers_.size() - 1;
    std::vector<float> current = X.data;
    std::vector<float> next;

    for (std::size_t l = 0; l < num_transitions; ++l) {
        forward_layer(current.data(), X.rows, l, next);
        current.swap(next);
    }

    return Matrix(X.rows, static_cast<std::size_t>(layers_.back()), std::move(current));
}

std::vector<float> Model::predict_one(const std::vector<float>& x) const {
    if (x.size() != static_cast<std::size_t>(layers_.front())) {
        throw std::invalid_argument("predict_one: input size does not match model input layer.");
    }
    Matrix batch(1, x.size(), x);
    Matrix out = predict(batch);
    return out.data;
}

std::vector<float> Model::train(
    const Matrix& X,
    const Matrix& Y,
    int epochs,
    float learning_rate,
    bool verbose
) {
    if (X.empty() || Y.empty()) {
        throw std::invalid_argument("train: X and Y must be non-empty.");
    }
    if (X.rows != Y.rows) {
        throw std::invalid_argument("train: X and Y must have the same number of samples.");
    }
    if (X.cols != static_cast<std::size_t>(layers_.front())) {
        throw std::invalid_argument("train: X feature count does not match model input layer.");
    }
    if (Y.cols != static_cast<std::size_t>(layers_.back())) {
        throw std::invalid_argument("train: Y target count does not match model output layer.");
    }
    if (epochs <= 0) {
        throw std::invalid_argument("train: epochs must be positive.");
    }
    if (learning_rate <= 0.0f) {
        throw std::invalid_argument("train: learning_rate must be positive.");
    }

    const std::size_t num_samples = X.rows;
    const std::size_t in_dim = X.cols;
    const std::size_t out_dim = Y.cols;
    const std::size_t num_transitions = layers_.size() - 1;

    std::vector<std::vector<float>> activations(num_transitions);
    std::vector<std::vector<float>> errors(num_transitions);
    for (std::size_t l = 0; l < num_transitions; ++l) {
        activations[l].resize(static_cast<std::size_t>(layers_[l + 1]));
        errors[l].resize(static_cast<std::size_t>(layers_[l + 1]));
    }

    std::vector<float> loss_history;
    loss_history.reserve(static_cast<std::size_t>(epochs));

    for (int epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0;

        for (std::size_t s = 0; s < num_samples; ++s) {
            const float* sample_x = X.data.data() + s * in_dim;
            const float* sample_y = Y.data.data() + s * out_dim;

            // Forward pass
            const float* layer_in = sample_x;
            for (std::size_t l = 0; l < num_transitions; ++l) {
                forward_layer(layer_in, 1, l, activations[l]);
                layer_in = activations[l].data();
            }

            // Output error & MSE accumulation
            std::size_t out_idx = num_transitions - 1;
            for (std::size_t j = 0; j < out_dim; ++j) {
                float pred = activations[out_idx][j];
                float diff = pred - sample_y[j];
                total_loss += static_cast<double>(diff) * diff;
                errors[out_idx][j] = diff * activation_derivative_from_output(pred);
            }

            // Backpropagate errors to hidden layers
            for (std::size_t l = num_transitions - 1; l-- > 0;) {
                std::size_t curr_out = static_cast<std::size_t>(layers_[l + 1]);
                std::size_t next_out = static_cast<std::size_t>(layers_[l + 2]);
                for (std::size_t j = 0; j < curr_out; ++j) {
                    float sum = 0.0f;
                    for (std::size_t k = 0; k < next_out; ++k) {
                        sum += errors[l + 1][k] * weights_[l + 1][j * next_out + k];
                    }
                    errors[l][j] = sum * activation_derivative_from_output(activations[l][j]);
                }
            }

            // SGD parameter update
            for (std::size_t l = 0; l < num_transitions; ++l) {
                std::size_t curr_in = static_cast<std::size_t>(layers_[l]);
                std::size_t curr_out = static_cast<std::size_t>(layers_[l + 1]);
                const float* prev_act = (l == 0) ? sample_x : activations[l - 1].data();

                for (std::size_t k = 0; k < curr_in; ++k) {
                    float a_k = prev_act[k];
                    for (std::size_t j = 0; j < curr_out; ++j) {
                        weights_[l][k * curr_out + j] -= learning_rate * errors[l][j] * a_k;
                    }
                }
                for (std::size_t j = 0; j < curr_out; ++j) {
                    biases_[l][j] -= learning_rate * errors[l][j];
                }
            }
        }

        float avg_loss = static_cast<float>(total_loss / static_cast<double>(num_samples * out_dim));
        loss_history.push_back(avg_loss);

        if (verbose && ((epoch + 1) % 100 == 0 || epoch == epochs - 1)) {
            std::printf("Epoch %d/%d - Loss: %.6f\n", epoch + 1, epochs, avg_loss);
        }
    }

    return loss_history;
}

}  // namespace vectorflow
