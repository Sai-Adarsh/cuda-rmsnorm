#pragma once

#include <cstddef>
#include <iosfwd>
#include <string_view>

namespace evidence {

struct NcuProfile {
    std::size_t kernels;
    double read_bytes;
    double write_bytes;
    double kernel_ns;

    bool operator==(const NcuProfile&) const = default;
    double dram_gb_s() const;
};

NcuProfile read_ncu_profile(std::istream& input, std::string_view implementation);

} // namespace evidence
