#include "rmsnorm.hpp"

#include <cuda_runtime.h>

namespace {

constexpr int block_size = 256;
constexpr int warp_size = 32;

__device__ float warp_sum(float value) {
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void fused_residual_rmsnorm(const float* input, const float* residual,
                                      const float* weight, float* output,
                                      int width, float epsilon) {
    extern __shared__ float values[];
    __shared__ float partial[block_size / warp_size];
    __shared__ float inverse_rms;

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const auto row = static_cast<unsigned long long>(blockIdx.x) * width;
    float sum = 0.0F;
    for (int i = threadIdx.x; i < width; i += block_size) {
        const float value = input[row + i] + residual[row + i];
        values[i] = value;
        sum = fmaf(value, value, sum);
    }

    sum = warp_sum(sum);
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = warp_sum(lane < block_size / warp_size ? partial[lane] : 0.0F);
        if (lane == 0) {
            inverse_rms = rsqrtf(sum / width + epsilon);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < width; i += block_size) {
        output[row + i] = (values[i] * inverse_rms) * weight[i];
    }
}

}  // namespace

cudaError_t launch_rmsnorm(const float* input, const float* residual, const float* weight,
                           float* output, int rows, int width, float epsilon,
                           cudaStream_t stream) {
    if (rows <= 0 || width <= 0 || width > 8192) {
        return cudaErrorInvalidValue;
    }
    fused_residual_rmsnorm<<<rows, block_size, sizeof(float) * width, stream>>>(
        input, residual, weight, output, width, epsilon);
    return cudaGetLastError();
}
