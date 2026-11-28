# Fused residual RMSNorm in CUDA

Two fused BF16 and FP16 kernels, benchmarked against PyTorch through LibTorch.

Run the capture-validation tests with CMake 3.21+ and a C++20 compiler.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DRMSNORM_ENABLE_CUDA=OFF
cmake --build build/host --parallel
ctest --test-dir build/host --output-on-failure
```

[CUDA setup, benchmark method, and capture format](docs/reference.md)
