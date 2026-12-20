#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace Backend::ScatterSlices {
// Each band is a contiguous indexed range. Neither vertex IDs (wind lookup)
// nor the three corners of any triangle are changed.
template<class Output>
void partition(Output& out, float* bands) {
    const size_t n = out.indices.size() / 3;
    if (n < 2048 || n > 1000000 || out.positions.empty()) {
        return;
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<float> height(n);
    for (size_t i = 0; i < n * 3; ++i) {
        const size_t v = out.indices[i];
        if (v >= out.positions.size() / 3) {
            return;
        }
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(out.positions[v * 3 + k])) {
                return;
            }
        }
        height[i / 3] += out.positions[v * 3 + 1];
        if (!std::isfinite(height[i / 3])) {
            return;
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return height[a] < height[b];
    });
    const auto original = out.indices;
    for (size_t j = 0; j < 8; ++j) {
        // Keep the source locality within a slice. Sorting every triangle
        // by height also separates neighbours that reuse the same vertices.
        std::sort(order.begin() + n * j / 8, order.begin() + n * (j + 1) / 8);
        float* band = bands + 5 * j;
        float lo[3] = {1e30f, 1e30f, 1e30f};
        float hi[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t t = n * j / 8; t < n * (j + 1) / 8; ++t) {
            for (size_t k = 0; k < 3; ++k) {
                const auto vertex = original[3 * order[t] + k];
                out.indices[3 * t + k] = vertex;
                for (int d = 0; d < 3; ++d) {
                    const float x = out.positions[size_t(vertex) * 3 + d];
                    lo[d] = (std::min)(lo[d], x);
                    hi[d] = (std::max)(hi[d], x);
                }
            }
        }
        float r2 = 0;
        for (int k = 0; k < 3; ++k) {
            band[k] = (lo[k] + hi[k]) * 0.5f;
            const float half = (hi[k] - lo[k]) * 0.5f;
            r2 += half * half;
        }
        band[3] = std::sqrt(r2) + 0.001f;
        band[4] = -1.f;
    }
}

// Bound the branch swing using each vertex's actual pivot and the shader's
// 0.30 rad limit. Leaf displacement and trunk rotation are added per plant.
template<class Geometry>
void windBounds(const Geometry& geo, const std::vector<uint32_t>& record, float* bands) {
    if (!(bands[3] > 0) || record.size() < 16) {
        return;
    }
    const size_t vertices = 16 + size_t(record[1]) * 8;
    if (vertices + record[0] > record.size()) {
        return;
    }
    const size_t n = geo.indices.size() / 3;
    for (size_t j = 0; j < 8; ++j) {
        float swing = 0;
        for (size_t i = 3 * (n * j / 8); i < 3 * (n * (j + 1) / 8); ++i) {
            const size_t v = geo.indices[i];
            if (v >= record[0] || v >= geo.positions.size() / 3) {
                return;
            }
            const uint32_t branch = (record[vertices + v] >> 2) & 4095u;
            if (branch >= record[1]) {
                continue;
            }
            float pivot[3];
            std::memcpy(pivot, record.data() + 16 + branch * 8, sizeof(pivot));
            float length2 = 0;
            for (int d = 0; d < 3; ++d) {
                const float x = geo.positions[3 * v + d] - pivot[d];
                length2 += x * x;
            }
            if (!std::isfinite(length2)) {
                return;
            }
            swing = (std::max)(swing, 0.301f * std::sqrt(length2));
        }
        bands[5 * j + 4] = swing;
    }
}
}
