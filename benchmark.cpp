#include "rmsnorm.hpp"

#include <c10/cuda/CUDAStream.h>
#include <ATen/ops/rms_norm.h>
#include <torch/torch.h>

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

class Event {
public:
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t event = nullptr;
};

template <class Operation>
double microseconds(Operation operation, cudaStream_t stream, int iterations) {
    Event start;
    Event end;
    for (int i = 0; i < 20; ++i) {
        operation();
    }
    check(cudaEventRecord(start.event, stream));
    for (int i = 0; i < iterations; ++i) {
        operation();
    }
    check(cudaEventRecord(end.event, stream));
    check(cudaEventSynchronize(end.event));
    float elapsed_ms = 0.0F;
    check(cudaEventElapsedTime(&elapsed_ms, start.event, end.event));
    return 1000.0 * elapsed_ms / iterations;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc > 4) {
        throw std::invalid_argument("usage: rmsnorm_bench [rows] [width] [iterations]");
    }
    const int rows = argc > 1 ? std::stoi(argv[1]) : 4096;
    const int width = argc > 2 ? std::stoi(argv[2]) : 4096;
    const int iterations = argc > 3 ? std::stoi(argv[3]) : 100;
    if (rows <= 0 || width <= 0 || width > 8192 || iterations <= 0) {
        throw std::invalid_argument("positive rows and iterations required, width must be 1–8192");
    }

    constexpr double epsilon = 1e-5;
    torch::manual_seed(42);
    torch::NoGradGuard no_grad;
    const auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
    const auto input = torch::randn({rows, width}, options);
    const auto residual = torch::randn_like(input);
    const auto weight = torch::randn({width}, options);
    auto output = torch::empty_like(input);
    torch::Tensor native_output;
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto fused = [&] {
        check(launch_rmsnorm(input.data_ptr<float>(), residual.data_ptr<float>(),
                             weight.data_ptr<float>(), output.data_ptr<float>(),
                             rows, width, static_cast<float>(epsilon), stream));
    };
    const auto native = [&] {
        native_output = at::rms_norm(torch::add(input, residual), {width}, weight, epsilon);
    };
    fused();
    native();
    const double max_error = (output - native_output).abs().max().item<double>();
    if (!at::allclose(output, native_output, 1e-5, 1e-5)) {
        throw std::runtime_error("LibTorch comparison failed, max error " + std::to_string(max_error));
    }

    const double fused_us = microseconds(fused, stream, iterations);
    const double native_us = microseconds(native, stream, iterations);
    // Read both inputs and the shared weight vector, then write the output once.
    const double minimum_bytes = (3.0 * rows * width + width) * sizeof(float);
    std::cout << std::fixed << std::setprecision(6)
              << "rows,width,iterations,fused_us,libtorch_us,fused_effective_gb_s,speedup,max_abs_error\n"
              << rows << ',' << width << ',' << iterations << ',' << fused_us << ',' << native_us
              << ',' << minimum_bytes / (1000 * fused_us) << ',' << native_us / fused_us
              << ',' << max_error << '\n';
} catch (const std::exception& error) {
    std::cerr << "rmsnorm_bench: " << error.what() << '\n';
    return 1;
}
