# Fused residual RMSNorm in CUDA

A CUDA kernel fuses residual addition and RMSNorm, with a benchmark against LibTorch.

Run from the repo root on Linux with CMake 3.21+, an NVIDIA GPU, the CUDA toolkit, and matching CUDA LibTorch. Use architecture `90` for H100 or `89` for L40.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_PREFIX_PATH=/absolute/path/to/libtorch
cmake --build build -j
./build/rmsnorm_bench 4096 4096 100
```

[Benchmark and profiling reference](docs/reference.md)
