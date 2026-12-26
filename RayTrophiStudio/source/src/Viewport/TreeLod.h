#pragma once

#include "Viewport/ScatterLodBuilder.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

// Grid resampling and projected leaf area compensation follow the approach
// in SamG-Coder/ProcThreeTree src/lod.js (MIT). No generator dependency here.
namespace TreeLod {
using namespace ScatterLodBuilder;

inline bool generate(const Input& in, const std::vector<uint32_t>& p,
                     float keep, Output& out) {
    if (p.size() < 8 || p[0] != 1 || !in.indices || !in.positions ||
        p[1] >= in.vertexCount || p[2] > p.size() / 5 || !(keep > 0 && keep < 1)) {
        return false;
    }
    out = {};
    out.sourceTriangles = in.indexCount / 3;
    const float factor = std::clamp(keep * 0.3f, 0.02f, 0.95f);
    const float step = std::sqrt(factor);
    const auto vertex = [&](size_t i, size_t pivot, float scale) {
        for (size_t k = 0; k < 3; ++k) {
            const float b = in.positions[3 * pivot + k];
            out.positions.push_back(b + (in.positions[3 * i + k] - b) * scale);
            out.normals.push_back(in.normals ? in.normals[3 * i + k] : float(k == 1));
        }
        if (in.uvs) {
            out.uvs.insert(out.uvs.end(), in.uvs + i * 2, in.uvs + i * 2 + 2);
        }
        if (in.matIds) {
            out.matIds.push_back(in.matIds[i]);
        }
    };
    std::vector<bool> alive(p[2]);
    size_t cursor = 3;
    size_t previousEnd = 0;
    for (size_t i = 0; i < alive.size(); ++i) {
        if (cursor + 5 > p.size()) {
            return false;
        }
        const auto parent = p[cursor++];
        const auto level = p[cursor++];
        const auto radius = p[cursor++];
        size_t base = p[cursor++];
        const auto count = p[cursor++];
        if (parent > i || base < previousEnd || base > p[1]) {
            return false;
        }
        // Parents precede children. The radius cutoff is monotone across levels.
        alive[i] = (!parent || alive[parent - 1]) &&
                   (level < 3 || factor >= 0.12f || radius >= p[5] * 0.015f ||
                    std::fmod(i * 0.754877666, 1.0) >= 0.06);
        out.keptComponents += alive[i];
        for (size_t g = 0; g < count; ++g) {
            if (cursor + 2 > p.size()) {
                return false;
            }
            const size_t rows = p[cursor++];
            const size_t cols = p[cursor++];
            if (!rows || !cols || rows >= p[1] || cols >= p[1] ||
                rows + 1 > (p[1] - base) / (cols + 1)) {
                return false;
            }
            if (alive[i]) {
                const size_t h = (std::min)(rows, std::max<size_t>(2, std::lround(rows * step)));
                const size_t w = (std::min)(cols, std::max<size_t>(3, std::lround(cols * step)));
                for (size_t r = 0; r <= h; ++r) {
                    const size_t row = (r * rows + h / 2) / h;
                    for (size_t c = 0; c <= w; ++c) {
                        const size_t col = (c * cols + w / 2) / w;
                        const size_t v = base + row * (cols + 1) + col;
                        vertex(v, v, 1.f);
                        if (r && c) {
                            const uint32_t d = uint32_t(out.positions.size() / 3 - 1);
                            const uint32_t a = d - uint32_t(w) - 2;
                            out.indices.insert(out.indices.end(), {a, a + 1, d, a, d, d - 1});
                        }
                    }
                }
            }
            base += (rows + 1) * (cols + 1);
        }
        previousEnd = base;
    }
    size_t blades = 0;
    for (size_t c = cursor; c + 1 < p.size(); c += 2) {
        blades += p[c + 1];
    }
    if (!blades || p[1] + blades * 6 > in.vertexCount || blades > in.indexCount / 12) {
        return false;
    }
    std::vector<size_t> selected;
    size_t blade = 0;
    const double share = (std::min)(1.0, 1.3 * std::pow(double(factor), 0.65));
    while (cursor < p.size()) {
        if (cursor + 2 > p.size()) {
            return false;
        }
        const auto owner = p[cursor++];
        const auto count = p[cursor++];
        if (owner >= alive.size() || count > blades - blade) {
            return false;
        }
        for (size_t j = 0; j < count; ++j, ++blade) {
            // Independent of the atlas quadrant. Lower levels keep a subset.
            if (alive[owner] && std::fmod(blade * 0.61803398875, 1.0) < share) {
                selected.push_back(blade);
            }
        }
    }
    if (blade != blades || selected.empty()) {
        return false;
    }
    out.components = alive.size() + blades;
    out.keptComponents += selected.size();
    out.keptAreaShare = float(selected.size()) / float(blades);
    out.widen = (std::min)(2.1f, std::pow(1.f / out.keptAreaShare, 0.4f));
    for (const size_t i : selected) {
        const size_t base = p[1] + 6 * i;
        const auto a = uint32_t(out.positions.size() / 3);
        // Preserve the petiole at the centre of the first row.
        for (size_t k : {0u, 2u, 5u, 3u}) {
            vertex(base + k, base + 1, out.widen);
        }
        out.indices.insert(out.indices.end(), {a, a + 1, a + 2, a, a + 2, a + 3});
    }
    out.triangles = out.indices.size() / 3;
    return out.triangles > 0 && out.triangles < out.sourceTriangles;
}
} // namespace TreeLod
