# Fused residual RMSNorm in CUDA

## What it is

Two CUDA kernels fuse residual addition and RMSNorm for BF16 and FP16. The benchmark compares them with PyTorch.

## How to run

Run the CPU-only tests from the repo root. Requires CMake 3.21+ and a C++20 compiler.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DRMSNORM_ENABLE_CUDA=OFF
cmake --build build/host --parallel
ctest --test-dir build/host --output-on-failure
```

## Other things

[GPU setup, benchmarks, and Nsight Compute captures](docs/reference.md)
