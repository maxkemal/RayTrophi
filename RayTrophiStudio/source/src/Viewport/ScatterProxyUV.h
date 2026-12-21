#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ScatterProxy {

struct UVMean {
    double u = 0;
    double v = 0;
    std::size_t count = 0;

    void add(float x, float y) {
        u += x;
        v += y;
        ++count;
    }

    void write(float* dst) const {
        dst[0] = static_cast<float>(u / count);
        dst[1] = static_cast<float>(v / count);
    }
};

struct UVBand {
    UVMean all;
    std::array<UVMean, 3> rows;
};

template<std::size_t Count>
struct MaterialBands {
    std::uint32_t id;
    std::array<UVBand, Count> samples{};
    bool discrete = true;

    // PlantColourAtlas uses three padded 64-pixel atlas bands for separate
    // flower organs. Flipping V exchanges the outer rows without moving them.
    void add(std::size_t band, float u, float v) {
        samples[band].all.add(u, v);
        if (!discrete) {
            return;
        }
        constexpr float centres[] = {11.f / 64.f, 0.5f, 53.f / 64.f};
        for (std::size_t i = 0; i < 3; ++i) {
            if (std::abs(v - centres[i]) < 1e-5f) {
                samples[band].rows[i].add(u, v);
                return;
            }
        }
        discrete = false;
    }

    const UVBand* nearest(std::size_t band) const {
        for (std::size_t d = 0; d < Count; ++d) {
            if (d <= band && samples[band - d].all.count) {
                return &samples[band - d];
            }
            if (band + d < Count && samples[band + d].all.count) {
                return &samples[band + d];
            }
        }
        return nullptr;
    }
};

// Recompute only the UV stream after profile construction. The existing
// material vote, impostor flag, winding and vertex order stay authoritative.
template<std::size_t Count>
void resolveUVs(const std::vector<float>* srcPositions, const std::vector<float>* srcUVs,
                const std::vector<std::uint32_t>* srcMatIds, float minY, float height,
                const std::vector<float>& positions, const std::vector<std::uint32_t>& matIds,
                std::vector<float>& uvs) {
    static_assert(Count > 1);
    if (!srcPositions || !srcUVs || !srcMatIds || !(height > 0) ||
        !std::isfinite(height) || !std::isfinite(minY) || matIds.empty() ||
        positions.size() != matIds.size() * 3 || uvs.size() != matIds.size() * 2 ||
        matIds.size() % 3 != 0) {
        return;
    }
    const auto vertices = srcPositions->size() / 3;
    if (srcUVs->size() < vertices * 2 || srcMatIds->size() < vertices) {
        return;
    }
    const auto bandAt = [=](float y) {
        const float t = std::clamp((y - minY) / height, 0.f, 1.f);
        return static_cast<std::size_t>(std::round(t * (Count - 1)));
    };

    // Only materials actually selected by the small proxy need accumulators.
    constexpr std::uint32_t mask = 0x7fffffffu;
    std::vector<MaterialBands<Count>> materials;
    const auto find = [&](std::uint32_t id) -> MaterialBands<Count>* {
        for (auto& material : materials) {
            if (material.id == (id & mask)) {
                return &material;
            }
        }
        return nullptr;
    };
    for (const auto id : matIds) {
        if (!find(id)) {
            materials.push_back({id & mask});
        }
    }
    for (std::size_t i = 0; i < vertices; ++i) {
        auto* material = find((*srcMatIds)[i]);
        if (!material) {
            continue;
        }
        const float y = (*srcPositions)[3 * i + 1];
        const float u = (*srcUVs)[2 * i];
        const float v = (*srcUVs)[2 * i + 1];
        if (std::isfinite(y) && std::isfinite(u) && std::isfinite(v)) {
            material->add(bandAt(y), u, v);
        }
    }

    for (std::size_t i = 0; i < matIds.size(); i += 3) {
        if (matIds[i] != matIds[i + 1] || matIds[i] != matIds[i + 2]) {
            continue;
        }
        const auto* material = find(matIds[i]);
        const UVBand* bands[3]{};
        for (std::size_t j = 0; j < 3; ++j) {
            const float y = positions[3 * (i + j) + 1];
            if (std::isfinite(y)) {
                bands[j] = material->nearest(bandAt(y));
            }
        }
        if (!bands[0] || !bands[1] || !bands[2]) {
            continue;
        }
        if (!material->discrete) {
            for (std::size_t j = 0; j < 3; ++j) {
                bands[j]->all.write(uvs.data() + 2 * (i + j));
            }
            continue;
        }
        // Vote once per distinct edge, not per corner. Both triangles of
        // the ribbon and their back faces must select the same atlas row.
        std::size_t winner = 0;
        std::size_t best = 0;
        for (std::size_t row = 0; row < 3; ++row) {
            std::size_t votes = bands[0]->rows[row].count;
            if (bands[1] != bands[0]) {
                votes += bands[1]->rows[row].count;
            }
            if (bands[2] != bands[0] && bands[2] != bands[1]) {
                votes += bands[2]->rows[row].count;
            }
            if (votes > best) {
                best = votes;
                winner = row;
            }
        }
        const UVMean* fallback = nullptr;
        for (const auto* band : bands) {
            if (band->rows[winner].count) {
                fallback = &band->rows[winner];
                break;
            }
        }
        if (fallback) {
            for (std::size_t j = 0; j < 3; ++j) {
                const auto& mean = bands[j]->rows[winner];
                (mean.count ? mean : *fallback).write(uvs.data() + 2 * (i + j));
            }
        }
    }
}

} // namespace ScatterProxy
