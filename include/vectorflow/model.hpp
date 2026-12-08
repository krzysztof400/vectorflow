#ifndef VECTORFLOW_MODEL_HPP
#define VECTORFLOW_MODEL_HPP

#include "vectorflow/matrix.hpp"
#include <string>
#include <vector>

namespace vectorflow {

enum class Activation {
    ReLU = 0,
    Sigmoid = 1,
    LeakyReLU = 2,
    Linear = 3
};

Activation parse_activation(const std::string& name);
std::string activation_name(Activation act);

/// Simple feed-forward multilayer perceptron with optional CUDA acceleration.
class Model {
public:
    Model(
        std::vector<int> layers,
        Activation activation = Activation::Sigmoid,
        bool use_cuda = true,
        unsigned int seed = 0
    );

    /// Trains the network using SGD and MSE loss. Returns average MSE loss per epoch.
    std::vector<float> train(
        const Matrix& X,
        const Matrix& Y,
        int epochs = 100,
        float learning_rate = 0.05f,
        bool verbose = false
    );

    /// Runs forward inference on a batch matrix (num_samples x input_dim).
    Matrix predict(const Matrix& X) const;

    /// Runs forward inference on a single sample vector.
    std::vector<float> predict_one(const std::vector<float>& x) const;

    const std::vector<int>& layers() const { return layers_; }
    Activation activation() const { return activation_; }
    bool use_cuda() const { return use_cuda_; }
    const std::vector<std::vector<float>>& weights() const { return weights_; }
    const std::vector<std::vector<float>>& biases() const { return biases_; }

private:
    std::vector<int> layers_;
    Activation activation_;
    bool use_cuda_;

    // Layer l has weights_ of shape (layers_[l] x layers_[l+1]) and biases_ of length layers_[l+1].
    std::vector<std::vector<float>> weights_;
    std::vector<std::vector<float>> biases_;

    void forward_layer(
        const float* input,
        std::size_t batch,
        std::size_t layer_idx,
        std::vector<float>& output
    ) const;

    float apply_activation(float z) const;
    float activation_derivative_from_output(float activated) const;
};

}  // namespace vectorflow

#endif  // VECTORFLOW_MODEL_HPP
