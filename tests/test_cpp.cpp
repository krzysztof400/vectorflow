#include "vectorflow/cuda_ops.hpp"
#include "vectorflow/matrix.hpp"
#include "vectorflow/model.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

bool approx_eq(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_matrix_ops() {
    auto a = vectorflow::Matrix::from_2d({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
    auto b = vectorflow::Matrix::from_2d({{6.0f, 5.0f, 4.0f}, {3.0f, 2.0f, 1.0f}});

    auto sum = vectorflow::add(a, b);
    assert(sum.rows == 2 && sum.cols == 3);
    for (float v : sum.data) {
        assert(approx_eq(v, 7.0f));
    }

    auto diff = vectorflow::subtract(a, b);
    assert(approx_eq(diff.at(0, 0), -5.0f));
    assert(approx_eq(diff.at(1, 2), 5.0f));

    auto at = vectorflow::transpose(a);
    assert(at.rows == 3 && at.cols == 2);
    assert(approx_eq(at.at(0, 1), 4.0f));
    assert(approx_eq(at.at(2, 0), 3.0f));

    auto prod = vectorflow::multiply(a, at);
    assert(prod.rows == 2 && prod.cols == 2);
    assert(approx_eq(prod.at(0, 0), 14.0f));
    assert(approx_eq(prod.at(0, 1), 32.0f));
    assert(approx_eq(prod.at(1, 0), 32.0f));
    assert(approx_eq(prod.at(1, 1), 77.0f));

    bool threw = false;
    try {
        vectorflow::multiply(a, b);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_model_xor() {
    auto x = vectorflow::Matrix::from_2d({
        {0.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 0.0f},
        {1.0f, 1.0f},
    });
    auto y = vectorflow::Matrix::from_2d({
        {0.0f},
        {1.0f},
        {1.0f},
        {0.0f},
    });

    vectorflow::Model model({2, 6, 1}, vectorflow::Activation::Sigmoid, true, 42);
    auto losses = model.train(x, y, 2500, 0.5f, false);
    assert(losses.size() == 2500);
    assert(losses.back() < 0.02f);
    assert(losses.back() < losses.front());

    auto preds = model.predict(x);
    assert(preds.rows == 4 && preds.cols == 1);
    assert(preds.at(0, 0) < 0.2f);
    assert(preds.at(1, 0) > 0.8f);
    assert(preds.at(2, 0) > 0.8f);
    assert(preds.at(3, 0) < 0.2f);

    auto single = model.predict_one({1.0f, 0.0f});
    assert(single.size() == 1);
    assert(single[0] > 0.8f);
}

}  // namespace

int main() {
    std::cout << "CUDA available: " << (vectorflow::cuda_available() ? "yes" : "no") << "\n";
    test_matrix_ops();
    test_model_xor();
    std::cout << "All C++ tests passed.\n";
    return 0;
}
