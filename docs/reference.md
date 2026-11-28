# Fused residual RMSNorm in CUDA reference

Run the commands from the repository root.

A CUDA kernel computes `RMSNorm(x + residual) * weight` in FP32 for row widths from 1 to 8192. Each block keeps one summed row in shared memory, reduces the sum of squares with warp shuffles, and writes the weighted output. The benchmark checks numerical agreement and times the fused kernel and LibTorch's separate addition and ATen RMSNorm on the same CUDA stream.

## Build and benchmark

Use Linux with an NVIDIA GPU, the CUDA toolkit, and a matching CUDA LibTorch distribution. Use architecture `90` for H100 or `89` for L40.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_PREFIX_PATH=/absolute/path/to/libtorch
cmake --build build -j
./build/rmsnorm_bench 4096 4096 100
```

The arguments are row count, row width, and timed iterations. The CSV reports CUDA event times, speedup, maximum absolute error, and effective bandwidth. Effective bandwidth divides a lower bound on logical bytes by kernel time and counts the weight vector once across all rows. The executable exits with an error if the result exceeds the comparison tolerance.

## Profile with Nsight Compute

```sh
ncu --section MemoryWorkloadAnalysis --section SpeedOfLight_RooflineChart \
  --kernel-name 'regex:fused_residual_rmsnorm' --launch-count 1 \
  --export rmsnorm ./build/rmsnorm_bench 4096 4096 100
```

Use the report for achieved DRAM bandwidth and the roofline point. Collect CUDA event timings in a separate run because Nsight replay changes timing. Record the GPU, driver, toolkit, and LibTorch build with each result.

[LibTorch C++ build setup](https://docs.pytorch.org/tutorials/advanced/cpp_frontend.html) · [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) · [Nsight Compute roofline guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
