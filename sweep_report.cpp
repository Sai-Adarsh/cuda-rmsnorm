#include "evidence_csv.hpp"
#include "evidence_grid.hpp"
#include "ncu_profile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <stdexcept>
#include <utility>

namespace {
namespace fs = std::filesystem;
using evidence::column;
using evidence::csv_fields;

constexpr std::array<std::string_view, 3> implementations{"shared", "tiled", "pytorch"};
constexpr std::array<std::string_view, 2> dtypes{"fp16", "bf16"};
using evidence::sweep_rows;
using evidence::sweep_widths;
constexpr std::array trials{1, 2, 3, 4, 5, 6, 7};

struct Shape {
    std::string dtype;
    int rows;
    int width;
    auto operator<=>(const Shape&) const = default;
};

struct Trial {
    double us;
    double error_ulp;
    double pytorch_ulp;
    int iterations;
    int warmup;
};

using Measurements = std::map<Shape, std::map<std::string, std::map<int, Trial>>>;
using Row = std::vector<std::string>;

struct Csv {
    explicit Csv(const fs::path& path) : file(path) {
        if (!next(header)) throw std::runtime_error("Missing CSV header: " + path.string());
    }

    bool next(Row& row) {
        std::string line;
        if (!std::getline(file, line)) {
            if (file.bad()) throw std::runtime_error("Failed reading CSV row");
            return false;
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        row = csv_fields(line);
        return true;
    }

    std::ifstream file;
    Row header;
};

double number(const std::string& field) {
    std::size_t used = 0;
    const auto value = std::stod(field, &used);
    if (used != field.size() || !std::isfinite(value) || value < 0) {
        throw std::runtime_error("Invalid nonnegative number: " + field);
    }
    return value;
}

double ulp_count(const std::string& field) {
    const auto value = number(field);
    if (std::trunc(value) != value) throw std::runtime_error("Expected nonnegative integer ULP count");
    return value;
}

int integer(const std::string& field) {
    std::size_t used = 0;
    const auto value = std::stoi(field, &used);
    if (used != field.size() || value < 1) throw std::runtime_error("Expected positive integer: " + field);
    return value;
}

Measurements read_trials(const fs::path& directory) {
    Csv csv(directory / "timings.csv");
    const auto dtype = column(csv.header, "dtype");
    const auto row_count = column(csv.header, "rows");
    const auto width = column(csv.header, "width");
    const auto impl = column(csv.header, "impl");
    const auto trial = column(csv.header, "trial");
    const auto elapsed = column(csv.header, "elapsed_us");
    const auto us = column(csv.header, "us_per_op");
    const auto ulp = column(csv.header, "max_ulp_ref");
    const auto torch_ulp = column(csv.header, "max_ulp_pytorch");
    const auto iters = column(csv.header, "iterations");
    const auto warmup = column(csv.header, "warmup");
    std::optional<std::pair<int, int>> settings;
    Measurements values;
    Row row;
    while (csv.next(row)) {
        Shape shape{row.at(dtype), integer(row.at(row_count)), integer(row.at(width))};
        if (std::ranges::find(dtypes, shape.dtype) == dtypes.end()
            || std::ranges::find(sweep_rows, shape.rows) == sweep_rows.end()
            || std::ranges::find(sweep_widths, shape.width) == sweep_widths.end()
            || std::ranges::find(implementations, row.at(impl)) == implementations.end()) {
            throw std::runtime_error("Timing row outside the capture grid");
        }
        Trial sample{number(row.at(us)), ulp_count(row.at(ulp)),
                     ulp_count(row.at(torch_ulp)), integer(row.at(iters)), integer(row.at(warmup))};
        const auto trial_id = integer(row.at(trial));
        const auto configuration = std::pair{sample.iterations, sample.warmup};
        if (!settings) settings = configuration;
        if (sample.us <= 0 || sample.error_ulp > 2 || sample.pytorch_ulp > 4
            || configuration != *settings || trial_id > trials.back()
            || !values[shape][row.at(impl)].try_emplace(trial_id, sample).second) {
            throw std::runtime_error("Invalid, inconsistent or duplicate timing trial");
        }
        const auto derived_us = number(row.at(elapsed)) / sample.iterations;
        // The producer rounds elapsed and per-operation times independently to 10 significant digits.
        constexpr double timing_relative_tolerance = 2e-9;
        if (std::abs(derived_us - sample.us) / std::max(derived_us, sample.us) > timing_relative_tolerance) {
            throw std::runtime_error("Timing sample disagrees with elapsed_us / iterations");
        }
    }
    if (values.size() != sweep_rows.size() * sweep_widths.size() * dtypes.size()) {
        throw std::runtime_error("Missing shapes in the timing grid");
    }
    for (const auto& [shape, variants] : values) {
        if (variants.size() != implementations.size()) throw std::runtime_error("Missing implementation");
        for (const auto& [impl, samples] : variants) {
            if (samples.size() != trials.size()) throw std::runtime_error("Missing timing trial");
        }
    }
    return values;
}

double quantile(std::vector<double> values, double percent) {
    std::ranges::sort(values);
    const double rank = (values.size() - 1) * percent;
    const auto lo = static_cast<std::size_t>(rank);
    const auto hi = static_cast<std::size_t>(std::ceil(rank));
    return std::lerp(values[lo], values[hi], rank - lo);
}

struct Timing {
    double median;
    double p10;
    double p90;
    double reference_ulp;
    double pytorch_ulp;
};

Timing timing(const std::map<int, Trial>& trials_by_id) {
    std::vector<double> times;
    double reference_ulp = 0;
    double pytorch_ulp = 0;
    for (const auto& [id, trial] : trials_by_id) {
        times.push_back(trial.us);
        reference_ulp = std::max(reference_ulp, trial.error_ulp);
        pytorch_ulp = std::max(pytorch_ulp, trial.pytorch_ulp);
    }
    return {quantile(times, 0.5), quantile(times, 0.1), quantile(times, 0.9),
            reference_ulp, pytorch_ulp};
}

void verify_correctness(const fs::path& directory) {
    Csv csv(directory / "correctness.csv");
    const auto dtype = column(csv.header, "dtype");
    const auto rows = column(csv.header, "rows");
    const auto width = column(csv.header, "width");
    const auto pattern = column(csv.header, "pattern");
    const auto impl = column(csv.header, "impl");
    const auto ref_abs = column(csv.header, "max_abs_ref");
    const auto torch_abs = column(csv.header, "max_abs_pytorch");
    const auto ref_ulp = column(csv.header, "max_ulp_ref");
    const auto torch_ulp = column(csv.header, "max_ulp_pytorch");
    std::set<std::tuple<std::string, int, std::string, std::string>> seen;
    Row row;
    while (csv.next(row)) {
        const auto cols = integer(row.at(width));
        const auto& label = row.at(pattern);
        const bool valid_shape = label == "edge_mix"
            ? std::ranges::find(evidence::verify_widths, cols) != evidence::verify_widths.end()
            : label == "edge_mix_offset_input" && cols == evidence::offset_width;
        if (!valid_shape || integer(row.at(rows)) != evidence::verify_rows
            || std::ranges::find(dtypes, row.at(dtype)) == dtypes.end()
            || std::ranges::find(implementations, row.at(impl)) == implementations.end()) {
            throw std::runtime_error("Correctness row outside the validation grid");
        }
        (void)number(row.at(ref_abs));
        (void)number(row.at(torch_abs));
        if (ulp_count(row.at(ref_ulp)) > 2 || ulp_count(row.at(torch_ulp)) > 4) {
            throw std::runtime_error("Correctness row exceeds the error tolerance");
        }
        if (!seen.emplace(row.at(dtype), cols, label, row.at(impl)).second) {
            throw std::runtime_error("Duplicate correctness row");
        }
    }
    if (seen.size() != dtypes.size() * implementations.size() * (evidence::verify_widths.size() + 1)) {
        throw std::runtime_error("Missing correctness rows");
    }
}

using evidence::NcuProfile;

bool is_profiled(const Shape& shape) {
    return (shape.width == 4096 && (shape.rows == 1 || shape.rows == 128))
        || (shape.width == 8192 && shape.rows == 4096);
}

NcuProfile profile(const fs::path& directory, const Shape& shape, const std::string& impl) {
    const auto name = shape.dtype + "-r" + std::to_string(shape.rows)
        + "-w" + std::to_string(shape.width) + "-" + impl;
    if (!fs::is_regular_file(directory / (name + ".ncu-rep"))
        || fs::file_size(directory / (name + ".ncu-rep")) == 0
        || !fs::is_regular_file(directory / (name + ".ncu.csv"))
        || fs::file_size(directory / (name + ".ncu.csv")) == 0) {
        throw std::runtime_error("Missing original Nsight report or raw CSV for " + name);
    }
    Csv csv(directory / (name + ".metrics.csv"));
    Row row;
    if (!csv.next(row) || row.at(column(csv.header, "impl")) != impl) {
        throw std::runtime_error("Invalid Nsight metric summary for " + name);
    }
    NcuProfile result{
        static_cast<std::size_t>(integer(row.at(column(csv.header, "kernels")))),
        number(row.at(column(csv.header, "dram_read_bytes"))),
        number(row.at(column(csv.header, "dram_write_bytes"))),
        number(row.at(column(csv.header, "sum_profiled_kernel_ns"))),
    };
    if ((impl == "pytorch" ? result.kernels < 2 : result.kernels != 1)
        || result.kernel_ns <= 0 || csv.next(row)) {
        throw std::runtime_error("Invalid Nsight kernel count or duration for " + name);
    }
    std::ifstream raw(directory / (name + ".ncu.csv"));
    const auto imported = evidence::read_ncu_profile(raw, impl);
    if (imported != result) throw std::runtime_error("Nsight metric summary disagrees with raw CSV for " + name);
    return imported;
}

void report(const fs::path& directory, bool in_progress) {
    const auto required = directory / (in_progress ? "INCOMPLETE" : "CAPTURED");
    const auto conflicting = directory / (in_progress ? "CAPTURED" : "INCOMPLETE");
    if (!fs::is_regular_file(required) || fs::exists(conflicting)) {
        throw std::runtime_error(in_progress
            ? "An in-progress GPU capture directory is required"
            : "A completed GPU capture directory is required");
    }
    const auto measurements = read_trials(directory);
    verify_correctness(directory);
    // Validate every report before writing the header or any result row.
    std::map<std::pair<Shape, std::string>, NcuProfile> profiles;
    for (const auto& [shape, variants] : measurements) {
        if (!is_profiled(shape)) continue;
        for (const auto& [impl, samples] : variants) {
            profiles.emplace(std::pair{shape, impl}, profile(directory, shape, impl));
        }
    }
    std::ostringstream output;
    output << "dtype,rows,width,impl,trials,median_us,p10_us,p90_us,speedup_vs_pytorch,"
                 "median_logical_gb_s,max_ulp_ref,max_ulp_pytorch,profiled_kernels,dram_read_bytes,"
                 "dram_write_bytes,sum_profiled_kernel_ns,profiled_dram_gb_s\n";
    output << std::setprecision(10);
    for (const auto& [shape, variants] : measurements) {
        const auto baseline = timing(variants.at("pytorch")).median;
        for (const auto& [impl, samples] : variants) {
            const auto point = timing(samples);
            const auto speedup = baseline / point.median;
            const auto logical_gb_s = (evidence::compulsory_bytes(shape.rows, shape.width) / 1000.0)
                / point.median;
            if (!std::isfinite(speedup) || !std::isfinite(logical_gb_s) || speedup <= 0 || logical_gb_s <= 0) {
                throw std::runtime_error("Nonfinite timing aggregate or nonpositive rate");
            }
            output << shape.dtype << ',' << shape.rows << ',' << shape.width << ',' << impl << ','
                      << samples.size() << ',' << point.median << ',' << point.p10 << ',' << point.p90 << ','
                      << speedup << ',' << logical_gb_s << ','
                      << point.reference_ulp << ',' << point.pytorch_ulp;
            if (const auto found = profiles.find({shape, impl}); found != profiles.end()) {
                const auto& p = found->second;
                output << ',' << p.kernels << ',' << p.read_bytes << ',' << p.write_bytes
                          << ',' << p.kernel_ns << ',' << p.dram_gb_s();
            } else {
                output << ",,,,,";
            }
            output << '\n';
        }
    }
    std::cout << output.str();
}
} // namespace

int main(int argc, char** argv) try {
    const bool in_progress = argc == 3 && std::string_view(argv[1]) == "--validate-in-progress";
    if (argc != 2 && !in_progress) {
        throw std::invalid_argument("usage: sweep_report [--validate-in-progress] PATH_TO_CAPTURE_DIRECTORY");
    }
    report(argv[in_progress ? 2 : 1], in_progress);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "sweep_report: " << error.what() << '\n';
    return 1;
}
