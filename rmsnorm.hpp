#pragma once

#include <cuda_runtime_api.h>

enum class RmsDType { fp16, bf16 };
enum class RmsKernel { shared, tiled };

inline constexpr int rmsnorm_max_width = 16384;

// Dense row-major arrays of the same dtype, with one shared weight vector.
// Input, residual, and output each contain rows * width elements.
// All pointers must be device accessible and 2-byte aligned. Output cannot
// alias weight or partially overlap input or residual. The tiled path uses
// 16-byte vector I/O when every pointer and row is naturally aligned.
cudaError_t launch_rmsnorm(const void* input, const void* residual, const void* weight,
                           void* output, int rows, int width, float epsilon,
                           cudaStream_t stream, RmsDType dtype, RmsKernel kernel);
