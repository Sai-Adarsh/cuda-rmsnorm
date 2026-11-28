#include "rmsnorm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int block_size = 256;
constexpr int warp_size = 32;
constexpr int warps = block_size / warp_size;
constexpr int tile_elements = 8;
constexpr int elements_per_block_tile = block_size * tile_elements;

template<RmsDType> struct Element;

template<>
struct Element<RmsDType::fp16> {
    using Value = __half;

    __device__ static float to_float(Value value) { return __half2float(value); }
    __device__ static Value round(float value) { return __float2half_rn(value); }
    __device__ static Value from_bits(unsigned short bits) { return __ushort_as_half(bits); }
    __device__ static unsigned short bits(Value value) { return __half_as_ushort(value); }
};

template<>
struct Element<RmsDType::bf16> {
    using Value = __nv_bfloat16;

    __device__ static float to_float(Value value) { return __bfloat162float(value); }
    __device__ static Value round(float value) { return __float2bfloat16_rn(value); }
    __device__ static Value from_bits(unsigned short bits) { return __ushort_as_bfloat16(bits); }
    __device__ static unsigned short bits(Value value) { return __bfloat16_as_ushort(value); }
};

template<class D>
__device__ __forceinline__ typename D::Value residual_sum(typename D::Value x,
                                                          typename D::Value residual) {
    // Match storing the residual sum in the input dtype before normalization.
    return D::round(D::to_float(x) + D::to_float(residual));
}

template<class D>
__device__ __forceinline__ typename D::Value normalized(typename D::Value value,
                                                        typename D::Value weight, float inverse_rms) {
    return D::round((D::to_float(value) * inverse_rms) * D::to_float(weight));
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_inverse_rms(float sum, int width, float epsilon,
                                                   float* partial, float* inverse_rms) {
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    sum = warp_sum(sum);
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = warp_sum(lane < warps ? partial[lane] : 0.0F);
        if (lane == 0) {
            *inverse_rms = rsqrtf(sum / static_cast<float>(width) + epsilon);
        }
    }
    __syncthreads();
    return *inverse_rms;
}

template<class D>
__global__ void rmsnorm_shared_kernel(const typename D::Value* input,
                                      const typename D::Value* residual,
                                      const typename D::Value* weight,
                                      typename D::Value* output, int width, float epsilon) {
    extern __shared__ unsigned short values[];
    __shared__ float partial[warps];
    __shared__ float inverse_rms;

    const auto row = static_cast<std::size_t>(blockIdx.x) * width;
    float sum = 0.0F;
    for (int i = threadIdx.x; i < width; i += block_size) {
        const auto value = residual_sum<D>(input[row + i], residual[row + i]);
        values[i] = D::bits(value);
        const float rounded = D::to_float(value);
        sum = fmaf(rounded, rounded, sum);
    }
    const float scale = block_inverse_rms(sum, width, epsilon, partial, &inverse_rms);
    for (int i = threadIdx.x; i < width; i += block_size) {
        output[row + i] = normalized<D>(D::from_bits(values[i]), weight[i], scale);
    }
}

struct Pack {
    unsigned words[4];
};

// These addresses are checked on the host for 16-byte alignment. PTX vector
// instructions express the whole transaction without type-punning the storage.
__device__ __forceinline__ Pack load_pack(const void* pointer) {
    Pack result;
    const auto address = __cvta_generic_to_global(pointer);
    asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]), "=r"(result.words[3])
        : "l"(address) : "memory");
    return result;
}

__device__ __forceinline__ void store_pack(void* pointer, const Pack& value) {
    const auto address = __cvta_generic_to_global(pointer);
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
        "l"(address), "r"(value.words[0]), "r"(value.words[1]),
        "r"(value.words[2]), "r"(value.words[3]) : "memory");
}

template<class D>
__device__ typename D::Value low(unsigned word) {
    return D::from_bits(static_cast<unsigned short>(word));
}

template<class D>
__device__ typename D::Value high(unsigned word) {
    return D::from_bits(static_cast<unsigned short>(word >> 16));
}

template<class D>
__device__ unsigned pack_pair(typename D::Value first, typename D::Value second) {
    return static_cast<unsigned>(D::bits(first)) |
           (static_cast<unsigned>(D::bits(second)) << 16);
}

template<class D, int tiles>
__global__ void rmsnorm_tiled_vector_kernel(const typename D::Value* input,
                                            const typename D::Value* residual,
                                            const typename D::Value* weight,
                                            typename D::Value* output, int width, float epsilon) {
    __shared__ float partial[warps];
    __shared__ float inverse_rms;

    const auto row = static_cast<std::size_t>(blockIdx.x) * width;
    Pack rounded[tiles];
    float sum_lo = 0.0F;
    float sum_hi = 0.0F;
    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const int col = (tile * block_size + threadIdx.x) * tile_elements;
        if (col < width) {
            const Pack x = load_pack(input + row + col);
            const Pack r = load_pack(residual + row + col);
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                const auto first = residual_sum<D>(low<D>(x.words[word]), low<D>(r.words[word]));
                const auto second = residual_sum<D>(high<D>(x.words[word]), high<D>(r.words[word]));
                rounded[tile].words[word] = pack_pair<D>(first, second);
                const float a = D::to_float(first);
                const float b = D::to_float(second);
                sum_lo = fmaf(a, a, sum_lo);
                sum_hi = fmaf(b, b, sum_hi);
            }
        }
    }

    const float scale = block_inverse_rms(sum_lo + sum_hi, width, epsilon, partial, &inverse_rms);
    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const int col = (tile * block_size + threadIdx.x) * tile_elements;
        if (col < width) {
            const Pack w = load_pack(weight + col);
            Pack result;
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                const auto first = normalized<D>(low<D>(rounded[tile].words[word]),
                                                  low<D>(w.words[word]), scale);
                const auto second = normalized<D>(high<D>(rounded[tile].words[word]),
                                                   high<D>(w.words[word]), scale);
                result.words[word] = pack_pair<D>(first, second);
            }
            store_pack(output + row + col, result);
        }
    }
}

template<class D, int tiles>
__global__ void rmsnorm_tiled_scalar_kernel(const typename D::Value* input,
                                            const typename D::Value* residual,
                                            const typename D::Value* weight,
                                            typename D::Value* output, int width, float epsilon) {
    __shared__ float partial[warps];
    __shared__ float inverse_rms;

    const auto row = static_cast<std::size_t>(blockIdx.x) * width;
    unsigned short rounded[tiles * tile_elements];
    float sum = 0.0F;
    #pragma unroll
    for (int i = 0; i < tiles * tile_elements; ++i) {
        const int col = i * block_size + threadIdx.x;
        if (col < width) {
            const auto value = residual_sum<D>(input[row + col], residual[row + col]);
            rounded[i] = D::bits(value);
            const float f = D::to_float(value);
            sum = fmaf(f, f, sum);
        }
    }

    const float scale = block_inverse_rms(sum, width, epsilon, partial, &inverse_rms);
    #pragma unroll
    for (int i = 0; i < tiles * tile_elements; ++i) {
        const int col = i * block_size + threadIdx.x;
        if (col < width) {
            output[row + col] = normalized<D>(D::from_bits(rounded[i]), weight[col], scale);
        }
    }
}

template<class D, int tiles>
void launch_tiled(const typename D::Value* input, const typename D::Value* residual,
                  const typename D::Value* weight, typename D::Value* output,
                  int rows, int width, float epsilon, cudaStream_t stream, bool aligned) {
    if (aligned) {
        rmsnorm_tiled_vector_kernel<D, tiles><<<rows, block_size, 0, stream>>>(
            input, residual, weight, output, width, epsilon);
    } else {
        rmsnorm_tiled_scalar_kernel<D, tiles><<<rows, block_size, 0, stream>>>(
            input, residual, weight, output, width, epsilon);
    }
}

template<RmsDType dtype>
void launch(const void* input, const void* residual, const void* weight, void* output,
            int rows, int width, float epsilon, cudaStream_t stream, RmsKernel kernel, bool aligned) {
    using D = Element<dtype>;
    using Value = typename D::Value;
    const auto* x = static_cast<const Value*>(input);
    const auto* r = static_cast<const Value*>(residual);
    const auto* w = static_cast<const Value*>(weight);
    auto* y = static_cast<Value*>(output);

    if (kernel == RmsKernel::shared) {
        rmsnorm_shared_kernel<D><<<rows, block_size, sizeof(unsigned short) * width, stream>>>(
            x, r, w, y, width, epsilon);
    } else if (width <= elements_per_block_tile) {
        launch_tiled<D, 1>(x, r, w, y, rows, width, epsilon, stream, aligned);
    } else if (width <= 2 * elements_per_block_tile) {
        launch_tiled<D, 2>(x, r, w, y, rows, width, epsilon, stream, aligned);
    } else if (width <= 4 * elements_per_block_tile) {
        launch_tiled<D, 4>(x, r, w, y, rows, width, epsilon, stream, aligned);
    } else {
        launch_tiled<D, 8>(x, r, w, y, rows, width, epsilon, stream, aligned);
    }
}

}  // namespace

cudaError_t launch_rmsnorm(const void* input, const void* residual, const void* weight,
                           void* output, int rows, int width, float epsilon,
                           cudaStream_t stream, RmsDType dtype, RmsKernel kernel) {
    if (input == nullptr || residual == nullptr || weight == nullptr || output == nullptr ||
        rows <= 0 || width <= 0 || width > rmsnorm_max_width ||
        !std::isfinite(epsilon) || epsilon <= 0.0F ||
        (kernel != RmsKernel::shared && kernel != RmsKernel::tiled)) {
        return cudaErrorInvalidValue;
    }
    const auto address_bits = reinterpret_cast<std::uintptr_t>(input) |
                              reinterpret_cast<std::uintptr_t>(residual) |
                              reinterpret_cast<std::uintptr_t>(weight) |
                              reinterpret_cast<std::uintptr_t>(output);
    if ((address_bits & 1U) != 0) {
        return cudaErrorInvalidValue;
    }
    const bool aligned = (address_bits & 15U) == 0 && width % tile_elements == 0;
    switch (dtype) {
    case RmsDType::fp16:
        launch<RmsDType::fp16>(input, residual, weight, output, rows, width, epsilon, stream, kernel, aligned);
        break;
    case RmsDType::bf16:
        launch<RmsDType::bf16>(input, residual, weight, output, rows, width, epsilon, stream, kernel, aligned);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
