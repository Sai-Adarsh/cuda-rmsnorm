# Fused residual RMSNorm in CUDA

## What it is

Two CUDA kernels fuse residual addition and RMSNorm for BF16 and FP16. The benchmark uses LibTorch for the PyTorch baseline.

## How to run

From the repo root, build the CPU report tools and test them with synthetic capture data. Requires CMake 3.21+ and a C++20 compiler.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DRMSNORM_ENABLE_CUDA=OFF
cmake --build build/host --parallel
ctest --test-dir build/host --output-on-failure
```

## Reference

[Build the GPU benchmark, collect Nsight Compute captures, and read the reports](docs/reference.md)
