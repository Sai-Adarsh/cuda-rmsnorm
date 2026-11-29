#include "evidence_csv.hpp"
#include "ncu_profile.hpp"

#include <array>
#include <cmath>
#include <istream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace evidence {
namespace {

double metric(const std::string& field, std::string_view name) {
    std::size_t used = 0;
    double value = 0.0;
    try {
        value = std::stod(field, &used);
    } catch (const std::logic_error&) {
        throw std::runtime_error("Missing numeric Nsight counter " + std::string(name));
    }
    if (used != field.size() || !std::isfinite(value) || value < 0) {
        throw std::runtime_error("Invalid numeric Nsight counter " + std::string(name));
    }
    return value;
}

std::string_view fused_implementation(std::string_view name) {
    // New captures use function names; older exports can contain a signature.
    if (name.starts_with("void ")) name.remove_prefix(5);
    for (const std::string_view scope : {"::", "(anonymous namespace)::", "<unnamed>::"}) {
        if (name.starts_with(scope)) name.remove_prefix(scope.size());
    }
    auto function = name.substr(0, name.find_first_of("<("));
    const auto last = function.find_last_not_of(" \t");
    if (last == std::string_view::npos) return {};
    function = function.substr(0, last + 1);
    if (function == "rmsnorm_shared_kernel") return "shared";
    if (function == "rmsnorm_tiled_vector_kernel") return "tiled";
    return {};
}

} // namespace

double NcuProfile::dram_gb_s() const {
    const double rate = read_bytes / kernel_ns + write_bytes / kernel_ns;
    if (!std::isfinite(rate)) throw std::runtime_error("Nsight DRAM bandwidth overflow");
    return rate;
}

NcuProfile read_ncu_profile(std::istream& input, std::string_view implementation) {
    constexpr std::array<std::string_view, 3> metrics{
        "dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum"
    };
    std::array<std::size_t, metrics.size()> columns{};
    std::array<double, metrics.size()> totals{};
    std::size_t id = 0;
    std::size_t kernel = 0;
    std::set<std::string> launches;
    bool found_header = false;
    bool found_units = false;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.starts_with("==") || line.starts_with("Warning:")) continue;
        if (!found_header && !(line.starts_with("\"ID\",") || line.starts_with("ID,"))) continue;
        const auto fields = csv_fields(line);
        if (!found_header) {
            id = column(fields, "ID");
            kernel = column(fields, "Kernel Name");
            for (std::size_t i = 0; i < metrics.size(); ++i) {
                columns[i] = column(fields, metrics[i]);
            }
            found_header = true;
            continue;
        }
        if (fields.at(id).empty()) {
            if (found_units) throw std::runtime_error("Unexpected Nsight units row");
            const auto is_bytes = [](std::string_view unit) {
                return unit == "byte" || unit == "bytes" || unit == "B";
            };
            const std::string_view duration = fields.at(columns[2]);
            if (!is_bytes(fields.at(columns[0])) || !is_bytes(fields.at(columns[1]))
                || (duration != "nsecond" && duration != "ns" && duration != "nanosecond"
                    && duration != "nanoseconds")) {
                throw std::runtime_error("Nsight metrics must use bytes and nanoseconds");
            }
            found_units = true;
            continue;
        }
        if (!found_units) throw std::runtime_error("Missing Nsight units row before launches");
        const auto launch = fields.at(id);
        if (launch.find_first_not_of("0123456789") != std::string::npos) {
            throw std::runtime_error("Invalid Nsight launch ID");
        }
        const auto first_nonzero = launch.find_first_not_of('0');
        if (!launches.insert(first_nonzero == std::string::npos ? "0" : launch.substr(first_nonzero)).second) {
            throw std::runtime_error("Duplicate Nsight launch ID");
        }
        const std::string_view name = fields.at(kernel);
        const auto fused = fused_implementation(name);
        if (name.empty() || (implementation == "pytorch" ? !fused.empty() : fused != implementation)) {
            throw std::runtime_error("Unexpected profiled kernel for " + std::string(implementation));
        }
        for (std::size_t i = 0; i < metrics.size(); ++i) {
            const auto value = metric(fields.at(columns[i]), metrics[i]);
            if (i == 2 && value <= 0) throw std::runtime_error("Nonpositive profiled kernel duration");
            totals[i] += value;
            if (!std::isfinite(totals[i])) throw std::runtime_error("Nsight counter total overflow");
        }
    }
    if (input.bad()) throw std::runtime_error("Failed to read Nsight CSV");
    if (found_header && !found_units) throw std::runtime_error("Missing Nsight units row");
    const auto kernels = launches.size();
    if (implementation == "pytorch" ? kernels < 2 : kernels != 1) {
        throw std::runtime_error("Unexpected number of profiled kernels: " + std::to_string(kernels));
    }
    NcuProfile profile{kernels, totals[0], totals[1], totals[2]};
    (void)profile.dram_gb_s();
    return profile;
}

} // namespace evidence
