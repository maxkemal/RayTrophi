#pragma once

#include "Vegetation/PttColor.h"
#include "Vegetation/VegetationBuild.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace Vegetation::PlantColour {

// The raster LOD and profile proxy retain material IDs and UVs. Encode the native
// generator's colour field in that shared representation. No additional vertex
// stream, shader binding or per-instance texture is required.
using RGB = std::array<float, 3>;

inline float distance2(const RGB& a, const RGB& b) {
    float d = 0;
    for (size_t k = 0; k < 3; ++k) {
        const auto delta = a[k] - b[k];
        d += delta * delta;
    }
    return d;
}

inline bool bake(Part& part, Image& image, bool flower) {
    const size_t count = part.position.size() / 3;
    if (!count || part.color.size() != count * 3 || part.uv.size() != count * 2) {
        return false;
    }
    const auto intensity = [&](size_t i) {
        const auto* c = part.color.data() + 3 * i;
        return c[0] + c[1] + c[2];
    };
    const auto chroma = [&](size_t i) {
        const auto* c = part.color.data() + 3 * i;
        const float w = intensity(i);
        if (w <= 1e-8f) {
            return RGB{};
        }
        return RGB{c[0] / w, c[1] / w, c[2] / w};
    };

    // Stems have one tint. Grass, shrub and fern colours are shaded mixtures
    // of two tints, hence a line segment after dividing by channel sum.
    float peak = 0;
    size_t brightest = 0;
    for (size_t i = 0; i < count; ++i) {
        if (intensity(i) > peak) {
            peak = intensity(i);
            brightest = i;
        }
    }
    const auto furthest = [&](const RGB& from) {
        RGB best = from;
        float largest = 0;
        for (size_t i = 0; i < count; ++i) {
            if (intensity(i) <= 1e-8f) {
                continue;
            }
            const auto tint = chroma(i);
            const float d = distance2(from, tint);
            if (d > largest) {
                best = tint;
                largest = d;
            }
        }
        return best;
    };
    const auto a = furthest(chroma(brightest));
    const auto b = furthest(a);
    const auto length2 = distance2(a, b);
    const bool bands = flower && part.slot == Slot::Leaf;
    // Petals, centres and basal leaves are separate pieces. Place each hue
    // inside its own padded band so triangles cannot blend between organs.
    RGB middle = a;
    if (bands) {
        float best = 0;
        for (size_t i = 0; i < count; ++i) {
            if (intensity(i) <= 1e-8f) {
                continue;
            }
            const auto tint = chroma(i);
            const auto d = (std::min)(distance2(tint, a), distance2(tint, b));
            if (d > best) {
                best = d;
                middle = tint;
            }
        }
    }
    constexpr unsigned side = 64;
    image.size = side;
    image.rgba.resize(side * side * 4, 255);
    for (unsigned y = 0; y < side; ++y) {
        const float t = float(y) / (side - 1);
        RGB tint{};
        for (size_t k = 0; k < 3; ++k) {
            tint[k] = a[k] + (b[k] - a[k]) * t;
        }
        if (bands) {
            tint = y < 21 ? a : (y < 43 ? middle : b);
        }
        for (unsigned x = 0; x < side; ++x) {
            const float value = peak * float(x) / (side - 1);
            for (size_t k = 0; k < 3; ++k) {
                const float linear = std::clamp(value * tint[k], 0.f, 1.f);
                image.rgba[4 * (y * side + x) + k] = static_cast<uint8_t>(
                    std::lround(Ptt::linearToSrgb(linear) * 255.0));
            }
        }
    }
    const auto uv = [](float v) {
        return (0.5f + std::clamp(v, 0.f, 1.f) * (side - 1)) / side;
    };
    for (size_t i = 0; i < count; ++i) {
        const auto tint = chroma(i);
        float t = 0.5f;
        if (bands) {
            const float da = distance2(tint, a);
            const float db = distance2(tint, b);
            if ((std::min)(da, db) < distance2(tint, middle)) {
                t = da < db ? 1.f / 6 : 5.f / 6;
            }
        } else if (length2 > 1e-8f) {
            t = 0;
            for (size_t k = 0; k < 3; ++k) {
                t += (tint[k] - a[k]) * (b[k] - a[k]);
            }
            t /= length2;
        }
        part.uv[2 * i] = uv(peak > 0 ? intensity(i) / peak : 0.f);
        part.uv[2 * i + 1] = uv(t);
    }
    // The colour is now sampled exactly once, including by glTF viewers.
    std::vector<float>().swap(part.color);
    return true;
}

} // namespace Vegetation::PlantColour
