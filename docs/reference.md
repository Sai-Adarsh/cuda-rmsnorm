# Fused residual RMSNorm reference

Run commands from the repository root.

Benchmarks compare two fused CUDA kernels against native PyTorch through LibTorch. The operation accepts FP16 or BF16 input, residual, and weights. First round the residual sum back to the input type. Reduce its squared values in FP32, multiply by the reciprocal RMS and weight, then round the output to the input type.

```text
r = round_to_dtype(x + residual)
output = round_to_dtype(r * rsqrt(mean(float(r)^2) + epsilon) * weight)
```

- `shared` stages one rounded row in shared memory and reduces its sum of squares across the block.
- `tiled` keeps the rounded values in registers. Its vector path requires a width divisible by eight and 16-byte alignment of all four buffer addresses. Other layouts use its scalar path.
- `pytorch` runs `at::add` followed by `at::rms_norm` on the same stream and with the same data and epsilon. Its operations allocate outputs through the PyTorch caching allocator. Both custom kernels write into a preallocated buffer.

Both CUDA kernels use one block per row and support widths through 16,384. Few rows limit grid parallelism. For wide rows, shared memory and register usage may limit occupancy differently. The Nsight reports provide the measurements needed to check those effects.

## Build

Use Linux, a BF16-capable NVIDIA GPU (compute capability 8.0 or higher), CUDA, a matching CUDA LibTorch build, and CMake 3.21 or later. CMake's architecture value must match the GPU. The example uses `90` for H100. Nsight Compute also needs permission to read GPU performance counters.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build -j
./build/rmsnorm_bench info
```

## Check correctness and time the kernels

```sh
./build/rmsnorm_bench verify > correctness.csv
./build/rmsnorm_bench sweep > timings.csv
./build/rmsnorm_bench case --dtype bf16 --rows 64 --width 4096
```

The independent reference evaluates RMSNorm in FP64 after the same residual rounding. The output records errors against this reference and native PyTorch. The correctness run covers zeros, near cancellation, subnormal inputs, odd widths, and a contiguous input offset by two bytes. It requires finite outputs within two output ULPs of the rounded reference and four ULPs of PyTorch.

CUDA events measure the elapsed stream interval for a sequence of eager calls on reused buffers. Each trial divides that time by its iteration count. Report the median and dispersion across trials. Small shapes can include host submission gaps. Report this as an eager comparison, with the native allocation and intermediate above, rather than attributing the whole difference to GPU arithmetic. Label the repeated-buffer cache regime when discussing bandwidth.

The timing grid crosses rows 1, 16, 128, 1024, and 4096 with widths 3072, 4096, 5120, and 8192, in both input types. It records seven trials per implementation and rotates the order each trial. Each trial defaults to 30 warmup calls and 100 timed calls. Use `--warmup`, `--iterations`, and `--trials` to override those defaults for independent reruns.

The compulsory byte count is `2 * (3 * rows * width + width)`: two matrix inputs, the matrix output, and one weight vector. Dividing it by time gives an effective rate with an ideal minimum byte count. For DRAM traffic, use the measured counters in the profiler export. The PyTorch operation can launch multiple kernels. Sum its DRAM bytes across the captured operation and retain the per-kernel measurements.

## Collect raw evidence on the GPU

Run from a clean source commit. The capture workflow builds a fresh binary, checks its recorded commit, probes profiler access, measures timing outside the profiler, and saves individual Nsight Compute reports. It profiles both data types and all three implementations at `1 x 4096`, `128 x 4096`, and `4096 x 8192`.

```sh
cmake -DGPU_ARCH=90 -DTORCH_PREFIX=/path/to/libtorch \
      -DOUT="$PWD/runs/h100-01" -P capture.cmake
```

Pass `-DDEVICE=N` to choose a different CUDA device ordinal. The runner checks that the selected device matches `GPU_ARCH` and records its PCI address. It writes raw `.ncu-rep` files, metric exports, timing and correctness CSVs, the source revision, the executable checksum, and build and command logs. The temporary `.build` directory holds build products. A complete run has a `CAPTURED` marker, which requires valid DRAM counters and launch records for every profile.

Application replay restarts the program and collects counters per kernel. Nsight cache and clock control are disabled. Each profile warms up before capture. Use the CUDA event timings for operation latency. The sum of profiled kernel durations omits gaps and comes from a separate run.

Open a report directly in Nsight Compute or inspect its counters:

```sh
ncu --import runs/h100-01/bf16-r1-w4096-tiled.ncu-rep --page raw --csv --print-units base --print-kernel-base function
```

The runner writes `summary.csv` before marking the capture complete. To regenerate it into a separate file, run

```sh
./runs/h100-01/.build/sweep_report runs/h100-01 > runs/h100-01/recomputed-summary.csv
```

The report requires every timing trial, every row in the correctness grid, and
each expected Nsight artifact. The raw Nsight CSV must have one units row before
the first launch, with bytes for DRAM traffic and nanoseconds for kernel time.
Re-export the binary report with the command above if that row is missing.
The report recalculates kernel counts, DRAM bytes, and durations and checks each sidecar
summary. It also derives logical bandwidth from shape and median latency. Keep the original binary reports for inspection in Nsight Compute. It gives the median, p10 and p90 eager latency, and speedup against PyTorch for each shape. The percentiles describe trial spread rather than a confidence interval. For profiled shapes it also computes DRAM GB/s from measured bytes and summed kernel durations. Keep that figure separate from logical bandwidth and eager operation latency.

Interpret the memory and roofline results against the observed GPU and its clock and cache conditions. Report where the tiled kernel loses, including small grids and shapes affected by alignment or register use. Provide the raw captures alongside any summary.

References: [native PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html), [LibTorch build setup](https://docs.pytorch.org/tutorials/advanced/cpp_frontend.html), and [Nsight Compute profile options](https://docs.nvidia.com/nsight-compute/NsightComputeCli/).

## Tests

The host tests cover Nsight CSV parsing, invalid capture rejection, and
aggregation across all 840 expected timing entries. Test fixtures contain
synthetic numbers.

```sh
cmake -S . -B build/host -DRMSNORM_ENABLE_CUDA=OFF
cmake --build build/host --parallel
ctest --test-dir build/host --output-on-failure
```

For production line and branch coverage, use Clang and its matching
`llvm-profdata` and `llvm-cov`. On macOS, run those tools through `xcrun`.
Start from a fresh build directory.

```sh
CXX=clang++ cmake -S . -B build/cov -DRMSNORM_ENABLE_CUDA=OFF \
  -DCMAKE_CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping"
cmake --build build/cov --parallel
LLVM_PROFILE_FILE="$PWD/build/cov/%p-%m.profraw" \
  ctest --test-dir build/cov --output-on-failure
llvm-profdata merge -sparse build/cov/*.profraw -o build/cov/run.profdata
llvm-cov report build/cov/ncu_metrics -object build/cov/sweep_report \
  -instr-profile build/cov/run.profdata
```

For the GPU correctness suite, configure the CUDA build with
`-DRMSNORM_TEST_GPU=ON` and run `ctest --test-dir build -L gpu`.
Run the capture workflow separately to collect timings and Nsight counters.
