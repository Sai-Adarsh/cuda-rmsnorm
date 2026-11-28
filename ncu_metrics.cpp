#include "ncu_profile.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("usage: ncu_metrics RAW_CSV shared|tiled|pytorch");
    const std::string_view implementation = argv[2];
    if (implementation != "shared" && implementation != "tiled" && implementation != "pytorch") {
        throw std::invalid_argument("unknown implementation");
    }
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Cannot open Nsight CSV");
    const auto profile = evidence::read_ncu_profile(input, implementation);
    std::cout << "impl,kernels,dram_read_bytes,dram_write_bytes,sum_profiled_kernel_ns\n"
              << implementation << ',' << profile.kernels << std::setprecision(17)
              << ',' << profile.read_bytes << ',' << profile.write_bytes << ',' << profile.kernel_ns << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "ncu_metrics: " << error.what() << '\n';
    return 1;
}
