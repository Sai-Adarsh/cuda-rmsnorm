#include "rmsnorm.hpp"
#include "evidence_grid.hpp"

#include <ATen/core/grad_mode.h>
#include <ATen/ops/add.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/rms_norm.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cuda_profiler_api.h>
#include <torch/version.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#ifndef RMSNORM_BUILD_REVISION
#define RMSNORM_BUILD_REVISION "unknown"
#endif
#ifndef RMSNORM_CUDA_COMPILER
#define RMSNORM_CUDA_COMPILER "unknown"
#endif
#ifndef RMSNORM_CUDA_ARCHITECTURES
#define RMSNORM_CUDA_ARCHITECTURES "unknown"
#endif

namespace {

constexpr float epsilon = 1.e-5f;
constexpr std::uint32_t data_seed = 2027;
constexpr int max_reference_ulp = 2;
constexpr int max_pytorch_ulp = 4;

enum class Mode { info, case_run, sweep, verify, profile };
enum class Impl { shared, tiled, pytorch };
constexpr std::array implementations{Impl::shared, Impl::tiled, Impl::pytorch};
constexpr std::array dtypes{RmsDType::fp16, RmsDType::bf16};

struct Shape {
    int rows;
    int width;
};

struct Options {
    Mode mode = Mode::case_run;
    std::optional<RmsDType> dtype;
    Shape shape{1024, 4096};
    Impl impl = Impl::tiled;
    int device = 0;
    int warmup = 30;
    int iterations = 100;
    int trials = 7;
};

std::string_view name(Impl impl) {
    switch (impl) {
        case Impl::shared: return "shared";
        case Impl::tiled: return "tiled";
        case Impl::pytorch: return "pytorch";
    }
    throw std::logic_error("invalid implementation");
}

std::string_view name(RmsDType dtype) {
    return dtype == RmsDType::fp16 ? "fp16" : "bf16";
}

constexpr std::string_view usage = R"(Usage:
  rmsnorm_bench info [--device N]
  rmsnorm_bench verify [--dtype fp16|bf16] [--device N]
  rmsnorm_bench sweep [--dtype fp16|bf16] [--device N] [--warmup N] [--iterations N] [--trials N]
  rmsnorm_bench case [--dtype fp16|bf16] [--rows N] [--width N] [--device N] [--warmup N] [--iterations N] [--trials N]
  rmsnorm_bench profile [--dtype fp16|bf16] [--rows N] [--width N] [--impl shared|tiled|pytorch] [--device N] [--warmup N]
)";

int integer(std::string_view value, int min, int max, std::string_view flag) {
    int parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size()
        || parsed < min || parsed > max) {
        throw std::invalid_argument(std::string(flag) + " must be an integer in ["
                                    + std::to_string(min) + ", " + std::to_string(max) + "]");
    }
    return parsed;
}

Options parse_options(int argc, char** argv) {
    Options options;
    if (argc == 1) return options;
    const std::string_view mode = argv[1];
    if (mode == "info") options.mode = Mode::info;
    else if (mode == "case") options.mode = Mode::case_run;
    else if (mode == "sweep") options.mode = Mode::sweep;
    else if (mode == "verify") options.mode = Mode::verify;
    else if (mode == "profile") options.mode = Mode::profile;
    else throw std::invalid_argument("unknown command: " + std::string(mode));

    const bool timing = options.mode == Mode::case_run || options.mode == Mode::sweep;
    const bool one_shape = options.mode == Mode::case_run || options.mode == Mode::profile;
    for (int index = 2; index < argc; index += 2) {
        const std::string_view flag = argv[index];
        if (index + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        const std::string_view value = argv[index + 1];
        if (flag == "--device") {
            options.device = integer(value, 0, 127, flag);
        } else if (flag == "--dtype" && options.mode != Mode::info) {
            if (value == "fp16") options.dtype = RmsDType::fp16;
            else if (value == "bf16") options.dtype = RmsDType::bf16;
            else throw std::invalid_argument("--dtype must be fp16 or bf16");
        } else if (flag == "--rows" && one_shape) {
            options.shape.rows = integer(value, 1, 65536, flag);
        } else if (flag == "--width" && one_shape) {
            options.shape.width = integer(value, 1, rmsnorm_max_width, flag);
        } else if (flag == "--impl" && options.mode == Mode::profile) {
            const auto found = std::find_if(implementations.begin(), implementations.end(),
                                            [&](Impl impl) { return name(impl) == value; });
            if (found == implementations.end()) {
                throw std::invalid_argument("--impl must be shared, tiled or pytorch");
            }
            options.impl = *found;
        } else if (flag == "--warmup" && (timing || options.mode == Mode::profile)) {
            options.warmup = integer(value, 1, 10000, flag);
        } else if (flag == "--iterations" && timing) {
            options.iterations = integer(value, 1, 10000, flag);
        } else if (flag == "--trials" && timing) {
            options.trials = integer(value, 1, 100, flag);
        } else {
            throw std::invalid_argument(std::string(flag) + " is not an option for " + std::string(mode));
        }
    }
    if (static_cast<std::int64_t>(options.shape.rows) * options.shape.width > (1LL << 26)) {
        throw std::invalid_argument("rows times width must be at most 67108864");
    }
    return options;
}

void check(cudaError_t error, std::string_view operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

void print_device_info(int device, const cudaDeviceProp& properties) {
    int driver_version = 0;
    int runtime_version = 0;
    std::array<char, 32> pci_bus_id{};
    check(cudaDeviceGetPCIBusId(pci_bus_id.data(), static_cast<int>(pci_bus_id.size()), device),
          "read device PCI bus ID");
    check(cudaDriverGetVersion(&driver_version), "read CUDA driver API version");
    check(cudaRuntimeGetVersion(&runtime_version), "read CUDA runtime API version");
    std::cout << "source_revision=" << RMSNORM_BUILD_REVISION << '\n'
              << "cuda_compiler=" << RMSNORM_CUDA_COMPILER << '\n'
              << "cuda_architectures=" << RMSNORM_CUDA_ARCHITECTURES << '\n'
              << "device_ordinal=" << device << '\n'
              << "gpu_name=" << properties.name << '\n'
              << "pci_bus_id=" << pci_bus_id.data() << '\n'
              << "compute_capability=" << properties.major << '.' << properties.minor << '\n'
              << "sm_count=" << properties.multiProcessorCount << '\n'
              << "global_memory_bytes=" << properties.totalGlobalMem << '\n'
              << "l2_bytes=" << properties.l2CacheSize << '\n'
              << "cuda_driver_api_version=" << driver_version << '\n'
              << "cuda_runtime_api_version=" << runtime_version << '\n'
              << "libtorch_version=" << TORCH_VERSION << '\n'
              << "residual_rounding=round_to_input_dtype\n"
              << "epsilon=" << epsilon << '\n'
              << "data_seed=" << data_seed << '\n';
}

class Event {
public:
    Event() { check(cudaEventCreate(&event_), "create timing event"); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

class Profiler {
public:
    Profiler() { check(cudaProfilerStart(), "start CUDA profiler"); }
    ~Profiler() {
        if (active_) cudaProfilerStop();
    }
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;

    void stop() {
        active_ = false;
        check(cudaProfilerStop(), "stop CUDA profiler");
    }

private:
    bool active_ = true;
};

struct Batch {
    at::Tensor input;
    at::Tensor residual;
    at::Tensor weight;

    Batch copy_to(at::Device device, bool offset_input) const {
        if (!offset_input) {
            return {input.to(device), residual.to(device), weight.to(device)};
        }
        auto storage = at::empty({input.numel() + 1}, input.options().device(device));
        auto offset = storage.narrow(0, 1, input.numel()).view(input.sizes());
        offset.copy_(input);
        if (!offset.is_contiguous() || reinterpret_cast<std::uintptr_t>(offset.data_ptr()) % 16 != 2) {
            throw std::runtime_error("could not construct the 2-byte-offset input");
        }
        return {offset, residual.to(device), weight.to(device)};
    }
};

float unit(std::mt19937& rng) {
    // Convert the high 24 PRNG bits exactly, without relying on a distribution implementation.
    return static_cast<float>(rng() >> 8) * 0x1p-24f;
}

template <typename Value>
Batch make_inputs(Shape shape, bool edge) {
    const auto scalar = std::is_same_v<Value, c10::Half> ? at::kHalf : at::kBFloat16;
    const auto options = at::TensorOptions().device(at::kCPU).dtype(scalar);
    Batch batch{at::empty({shape.rows, shape.width}, options),
                at::empty({shape.rows, shape.width}, options),
                at::empty({shape.width}, options)};
    std::mt19937 rng(data_seed);
    auto* weights = batch.weight.data_ptr<Value>();
    for (int col = 0; col < shape.width; ++col) {
        float weight = 0.5f + unit(rng);
        if (edge) {
            if (col % 11 == 10) weight = 0.f;
            else if (col % 2 == 0) weight = -0.25f;
        }
        weights[col] = Value(weight);
    }

    auto* input = batch.input.data_ptr<Value>();
    auto* residual = batch.residual.data_ptr<Value>();
    for (int row = 0; row < shape.rows; ++row) {
        for (int col = 0; col < shape.width; ++col) {
            const auto offset = static_cast<std::size_t>(row) * shape.width + col;
            float x = 2.f * unit(rng) - 1.f;
            float r = 2.f * unit(rng) - 1.f;
            if (edge) {
                const float sign = col % 2 == 0 ? 1.f : -1.f;
                switch (row % 7) {
                    case 0: x = 0.f; r = -0.f; break;
                    case 1: r = -x; break;
                    case 2: x *= 0x1p-10f; r *= 0x1p-10f; break;
                    case 3: r = -x + sign * 0x1p-9f; break;
                    case 4:
                        x = col == 0 ? 384.f : x * 0x1p-6f;
                        r = col == 0 ? -64.f : r * 0x1p-6f;
                        break;
                    case 5:
                        x = sign * (std::is_same_v<Value, c10::Half> ? 0x1p-24f : 0x1p-133f);
                        r = 0.f;
                        break;
                    default: break;
                }
            }
            input[offset] = Value(x);
            residual[offset] = Value(r);
        }
    }
    return batch;
}

class Operations {
public:
    Operations(const Batch& batch, Shape shape, RmsDType dtype, cudaStream_t stream)
        : batch_(batch), shape_(shape), dtype_(dtype), stream_(stream),
          fused_output_(at::empty_like(batch.input)) {}

    const at::Tensor& run(Impl implementation) {
        if (implementation == Impl::pytorch) {
            // Preserve the native functional path and its round-to-input-dtype add.
            native_output_ = at::rms_norm(at::add(batch_.input, batch_.residual),
                                          {shape_.width}, batch_.weight, epsilon);
            return native_output_;
        }
        const auto kernel = implementation == Impl::shared ? RmsKernel::shared : RmsKernel::tiled;
        check(launch_rmsnorm(batch_.input.data_ptr(), batch_.residual.data_ptr(),
                            batch_.weight.data_ptr(), fused_output_.data_ptr(), shape_.rows,
                            shape_.width, epsilon, stream_, dtype_, kernel), name(implementation));
        return fused_output_;
    }

private:
    const Batch& batch_;
    Shape shape_;
    RmsDType dtype_;
    cudaStream_t stream_;
    at::Tensor fused_output_;
    at::Tensor native_output_;
};

struct Errors {
    double abs_reference = 0.0;
    int ulp_reference = 0;
    double abs_pytorch = 0.0;
    int ulp_pytorch = 0;
};

template <typename Value>
int ordered_bits(Value value) {
    // IEEE half and BF16 both sort by sign/magnitude. Map both signed zeros to 0.
    const int magnitude = value.x & 0x7fff;
    return (value.x & 0x8000) != 0 ? -magnitude : magnitude;
}

template <typename Value>
Value round_fp64(double value) {
    // The FP32 intermediate can double-round at a target midpoint. Compare the
    // nearby target encodings in double precision and break exact ties to even.
    const Value candidate(static_cast<float>(value));
    const double candidate_value = static_cast<float>(candidate);
    if (value == candidate_value || !std::isfinite(candidate_value)) return candidate;
    const int adjacent = ordered_bits(candidate) + (value > candidate_value ? 1 : -1);
    const auto bits = static_cast<std::uint16_t>(std::abs(adjacent) | (adjacent < 0 ? 0x8000 : 0));
    const Value alternative(bits, Value::from_bits());
    const double alternate_error = std::abs(static_cast<float>(alternative) - value);
    const double candidate_error = std::abs(candidate_value - value);
    return alternate_error < candidate_error || (alternate_error == candidate_error && (bits & 1) == 0)
        ? alternative : candidate;
}

template <typename Value>
std::array<Errors, implementations.size()> validate(const Batch& host, Operations& operations,
                                                     Shape shape, RmsDType dtype,
                                                     std::string_view pattern) {
    std::array<at::Tensor, implementations.size()> actual;
    std::array<const Value*, implementations.size()> values{};
    for (std::size_t i = 0; i < implementations.size(); ++i) {
        actual[i] = operations.run(implementations[i]).cpu();
        if (actual[i].scalar_type() != host.input.scalar_type()
            || actual[i].sizes() != host.input.sizes() || !actual[i].is_contiguous()) {
            throw std::runtime_error(std::string(name(implementations[i]))
                                     + " returned an unexpected dtype, shape or layout");
        }
        values[i] = actual[i].data_ptr<Value>();
    }
    const auto* input = host.input.data_ptr<Value>();
    const auto* residual = host.residual.data_ptr<Value>();
    const auto* weights = host.weight.data_ptr<Value>();
    std::array<Errors, implementations.size()> errors{};
    std::vector<double> rounded_residual(shape.width);
    for (int row = 0; row < shape.rows; ++row) {
        const auto begin = static_cast<std::size_t>(row) * shape.width;
        double sum_square = 0.0;
        for (int col = 0; col < shape.width; ++col) {
            // Independently round the residual addition, before using a double reduction.
            const double sum = static_cast<double>(static_cast<float>(input[begin + col]))
                               + static_cast<double>(static_cast<float>(residual[begin + col]));
            const double rounded = static_cast<float>(round_fp64<Value>(sum));
            rounded_residual[col] = rounded;
            sum_square += rounded * rounded;
        }
        const double scale = 1.0 / std::sqrt(sum_square / shape.width + epsilon);
        for (int col = 0; col < shape.width; ++col) {
            const auto offset = begin + col;
            const double reference = rounded_residual[col] * scale * static_cast<float>(weights[col]);
            const Value rounded_reference = round_fp64<Value>(reference);
            const Value pytorch = values.back()[offset];
            for (std::size_t i = 0; i < implementations.size(); ++i) {
                const Value result = values[i][offset];
                const double output = static_cast<float>(result);
                const int ulp_ref = std::abs(ordered_bits(result) - ordered_bits(rounded_reference));
                const int ulp_torch = std::abs(ordered_bits(result) - ordered_bits(pytorch));
                if (!std::isfinite(output) || !std::isfinite(reference)
                    || !std::isfinite(static_cast<float>(pytorch))
                    || ulp_ref > max_reference_ulp || ulp_torch > max_pytorch_ulp) {
                    throw std::runtime_error(
                        "numerical check failed: dtype=" + std::string(name(dtype))
                        + " impl=" + std::string(name(implementations[i]))
                        + " pattern=" + std::string(pattern)
                        + " rows=" + std::to_string(shape.rows) + " width=" + std::to_string(shape.width)
                        + " row=" + std::to_string(row) + " column=" + std::to_string(col)
                        + " reference_ulp=" + std::to_string(ulp_ref)
                        + " pytorch_ulp=" + std::to_string(ulp_torch));
                }
                auto& error = errors[i];
                error.abs_reference = std::max(error.abs_reference, std::abs(output - reference));
                error.ulp_reference = std::max(error.ulp_reference, ulp_ref);
                error.abs_pytorch = std::max(error.abs_pytorch,
                                              std::abs(output - static_cast<float>(pytorch)));
                error.ulp_pytorch = std::max(error.ulp_pytorch, ulp_torch);
            }
        }
    }
    return errors;
}

void warm(Operations& operations, Impl implementation, int count, cudaStream_t stream) {
    for (int i = 0; i < count; ++i) operations.run(implementation);
    check(cudaStreamSynchronize(stream), "synchronize benchmark warmup");
}

double elapsed_us(Operations& operations, Impl implementation, int count, cudaStream_t stream) {
    Event start;
    Event end;
    check(cudaEventRecord(start.get(), stream), "record start event");
    for (int i = 0; i < count; ++i) operations.run(implementation);
    check(cudaEventRecord(end.get(), stream), "record end event");
    check(cudaEventSynchronize(end.get()), "synchronize end event");
    float milliseconds = 0.f;
    check(cudaEventElapsedTime(&milliseconds, start.get(), end.get()), "read elapsed time");
    if (!std::isfinite(milliseconds) || milliseconds <= 0.f) {
        throw std::runtime_error("nonpositive CUDA event interval; increase --iterations");
    }
    return static_cast<double>(milliseconds) * 1000.0;
}

void print_errors(const Errors& error) {
    std::cout << error.abs_reference << ',' << error.ulp_reference << ','
              << error.abs_pytorch << ',' << error.ulp_pytorch << '\n';
}

template <typename Value>
void run_shape(const Options& options, RmsDType dtype, Shape shape, cudaStream_t stream,
               bool offset_input) {
    const bool verify_only = options.mode == Mode::verify;
    const std::string_view pattern = offset_input ? "edge_mix_offset_input" : verify_only ? "edge_mix" : "regular";
    const auto host = make_inputs<Value>(shape, verify_only);
    const auto device_batch = host.copy_to(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(options.device)),
                                           offset_input);
    Operations operations(device_batch, shape, dtype, stream);
    if (options.mode == Mode::profile) {
        warm(operations, options.impl, options.warmup, stream);
        Profiler profiler;
        operations.run(options.impl);
        check(cudaStreamSynchronize(stream), "synchronize profiled operation");
        profiler.stop();
        return;
    }

    const auto errors = validate<Value>(host, operations, shape, dtype, pattern);
    if (verify_only) {
        for (std::size_t i = 0; i < implementations.size(); ++i) {
            std::cout << name(dtype) << ',' << shape.rows << ',' << shape.width << ',' << pattern << ','
                      << name(implementations[i]) << ',';
            print_errors(errors[i]);
        }
        return;
    }

    static_assert(sizeof(Value) == 2);
    // Logical algorithmic I/O. This excludes cache effects, reloads, and ATen temporaries.
    const auto compulsory = evidence::compulsory_bytes(shape.rows, shape.width);
    for (int trial = 0; trial < options.trials; ++trial) {
        for (std::size_t offset = 0; offset < implementations.size(); ++offset) {
            const auto i = (static_cast<std::size_t>(trial) + offset) % implementations.size();
            const auto implementation = implementations[i];
            warm(operations, implementation, options.warmup, stream);
            const auto elapsed = elapsed_us(operations, implementation, options.iterations, stream);
            const auto per_op = elapsed / options.iterations;
            std::cout << name(dtype) << ',' << shape.rows << ',' << shape.width << ','
                      << name(implementation) << ',' << trial + 1 << ',' << options.iterations << ','
                      << options.warmup << ',' << elapsed << ',' << per_op << ',' << compulsory
                      << ',' << compulsory / (1000.0 * per_op) << ',';
            print_errors(errors[i]);
        }
    }
}

void run(const Options& options, cudaStream_t stream) {
    if (options.mode == Mode::case_run || options.mode == Mode::sweep) {
        std::cout << "dtype,rows,width,impl,trial,iterations,warmup,elapsed_us,us_per_op,"
                     "compulsory_bytes,compulsory_gb_s,max_abs_ref,max_ulp_ref,max_abs_pytorch,max_ulp_pytorch\n";
    } else if (options.mode == Mode::verify) {
        std::cout << "dtype,rows,width,pattern,impl,max_abs_ref,max_ulp_ref,"
                     "max_abs_pytorch,max_ulp_pytorch\n";
    }

    const auto execute_shape = [&](RmsDType dtype, Shape shape, bool offset_input = false) {
        if (dtype == RmsDType::fp16) run_shape<c10::Half>(options, dtype, shape, stream, offset_input);
        else run_shape<c10::BFloat16>(options, dtype, shape, stream, offset_input);
    };
    if (options.mode == Mode::profile || options.mode == Mode::case_run) {
        execute_shape(options.dtype.value_or(RmsDType::bf16), options.shape);
        return;
    }
    for (auto dtype : dtypes) {
        if (options.dtype && *options.dtype != dtype) continue;
        if (options.mode == Mode::verify) {
            static_assert(evidence::verify_widths.back() == rmsnorm_max_width);
            for (const int width : evidence::verify_widths) {
                execute_shape(dtype, {evidence::verify_rows, width});
            }
            execute_shape(dtype, {evidence::verify_rows, evidence::offset_width}, true);
        } else {
            for (const int rows : evidence::sweep_rows) {
                for (const int width : evidence::sweep_widths) {
                    execute_shape(dtype, {rows, width});
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    const auto options = parse_options(argc, argv);
    check(cudaSetDevice(options.device), "select CUDA device");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, options.device), "read device properties");
    if (properties.major < 8) {
        throw std::runtime_error("RMSNorm benchmark requires CUDA compute capability 8.0 or newer");
    }
    if (options.mode == Mode::info) {
        print_device_info(options.device, properties);
        return 0;
    }
    at::NoGradGuard no_grad;
    const auto stream = c10::cuda::getCurrentCUDAStream(options.device).stream();
    std::cout << std::setprecision(10);
    run(options, stream);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "rmsnorm_bench: " << error.what() << '\n';
    return 1;
}
