#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace evidence {

inline std::vector<std::string> csv_fields(std::string_view line) {
    std::vector<std::string> result;
    std::size_t index = 0;
    for (;;) {
        auto& field = result.emplace_back();
        if (index < line.size() && line[index] == '"') {
            ++index;
            bool closed = false;
            while (index < line.size()) {
                const char next = line[index++];
                if (next != '"') {
                    field.push_back(next);
                } else if (index < line.size() && line[index] == '"') {
                    ++index;
                    field.push_back('"');
                } else {
                    closed = true;
                    break;
                }
            }
            if (!closed || (index < line.size() && line[index] != ',')) {
                throw std::runtime_error("Invalid quoted field in CSV");
            }
        } else {
            const auto delimiter = line.find(',', index);
            field = line.substr(index, delimiter == std::string_view::npos ? delimiter : delimiter - index);
            if (field.find('"') != std::string::npos) {
                throw std::runtime_error("Invalid quoted field in CSV");
            }
            index = delimiter == std::string_view::npos ? line.size() : delimiter;
        }
        if (index == line.size()) {
            return result;
        }
        ++index;
    }
}

inline std::size_t column(const std::vector<std::string>& fields, std::string_view name) {
    std::size_t match = fields.size();
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (fields[i] != name) continue;
        if (match != fields.size()) {
            throw std::runtime_error("Duplicate CSV column " + std::string(name));
        }
        match = i;
    }
    if (match == fields.size()) throw std::runtime_error("Missing CSV column " + std::string(name));
    return match;
}

} // namespace evidence
