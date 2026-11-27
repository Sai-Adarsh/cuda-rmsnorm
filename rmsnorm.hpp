#pragma once

#include <cuda_runtime_api.h>

cudaError_t launch_rmsnorm(const float* input, const float* residual, const float* weight,
                           float* output, int rows, int width, float epsilon,
                           cudaStream_t stream);
