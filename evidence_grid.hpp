#pragma once

#include <array>

namespace evidence {

inline constexpr std::array sweep_rows{1, 16, 128, 1024, 4096};
inline constexpr std::array sweep_widths{3072, 4096, 5120, 8192};
inline constexpr std::array verify_widths{1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1025,
                                         3072, 4095, 4096, 4097, 8192, 8193, 16384};
inline constexpr int verify_rows = 37;
inline constexpr int offset_width = 4096;

constexpr unsigned long long compulsory_bytes(int rows, int width) {
    return 2 * (3ULL * rows * width + width);
}

} // namespace evidence
