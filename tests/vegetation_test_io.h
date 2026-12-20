#pragma once
// Reference dump loading and comparison shared by the vegetation port tests.
#include "Vegetation/Recipe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

using namespace Vegetation;

inline int failures = 0;

inline void check(bool ok, const std::string& what) {
    if (ok) return;
    if (++failures <= 40) std::printf("  FAIL %s\n", what.c_str());
}

template <class T>
std::vector<T> load(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    std::vector<T> out(bytes.size() / sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
    if (out.empty()) check(false, "missing " + path.string());
    return out;
}

// The resolved recipe is one flat object of numbers, strings and nulls.
inline RecipeInput loadRecipe(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    RecipeInput out;
    size_t i = 0;
    const auto quoted = [&] {
        const size_t end = text.find('"', i + 1u);
        const std::string value = text.substr(i + 1u, end - i - 1u);
        i = end + 1u;
        return value;
    };
    while ((i = text.find('"', i)) != std::string::npos) {
        const std::string key = quoted();
        i = text.find_first_not_of(": ", i);
        if (text[i] == '"') out.emplace_back(key, quoted());
        else if (text[i] == 'n') out.emplace_back(key, nullptr);
        else out.emplace_back(key, std::strtod(text.c_str() + i, nullptr));
    }
    return out;
}

// "width" components per element; an element's error is its largest component error.
inline void compare(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double tolerance) {
    if (actual.size() != expected.size())
        return check(false, std::string(name) + " count " + std::to_string(actual.size()) + " want " +
                                std::to_string(expected.size()));
    size_t different = 0, above = 0, worst = 0;
    double largest = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] == expected[i]) continue;
        ++different;
        const double d = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        if (!(d <= tolerance)) ++above;
        if (!(d <= largest)) {
            largest = d;
            worst = i;
        }
    }
    std::printf("  %-10s %8zu values %7zu different  max %.3g at %zu  tolerance %.3g\n", name, actual.size(), different,
                largest, worst, tolerance);
    check(above == 0, std::string(name) + ": " + std::to_string(above) + " values above tolerance");
}
