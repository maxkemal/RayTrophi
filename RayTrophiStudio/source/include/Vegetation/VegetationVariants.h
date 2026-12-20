#pragma once

#include "json.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

class TriangleMesh;
struct InstanceGroup;

namespace Vegetation {
struct PreviewCache;

// Portable recipe math. No global RNG or dependency on the order of painted instances.
namespace Variants {
using Json = nlohmann::json;

inline uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline unsigned placement(uint32_t seed, float x, float y, float z, unsigned count) {
    auto key = mix(seed ^ std::bit_cast<uint32_t>(x));
    key = mix(key ^ std::bit_cast<uint32_t>(y));
    return mix(key ^ std::bit_cast<uint32_t>(z)) % count;
}

inline std::string tint(const std::string& hex, double brightness, double warmth) {
    unsigned r = 0, g = 0, b = 0;
    if (hex.size() != 7 || std::sscanf(hex.c_str(), "#%2x%2x%2x", &r, &g, &b) != 3) {
        return hex;
    }
    const auto byte = [](double v) {
        return static_cast<unsigned>(std::clamp(std::round(v), 0.0, 255.0));
    };
    char result[8];
    std::snprintf(result, sizeof(result), "#%02x%02x%02x",
                  byte(r * (1 + brightness + warmth)), byte(g * (1 + brightness)),
                  byte(b * (1 + brightness - warmth)));
    return result;
}

// Ordinal zero is the linked source. Vary dimensions without changing the texture seed.
inline Json recipe(const Json& base, uint32_t seed, unsigned ordinal,
                   double shape, double color) {
    Json next = base;
    if (!ordinal) {
        return next;
    }
    const auto sample = [=](uint32_t channel) {
        const uint32_t offset = mix(seed ^ channel);
        const double magnitude = 0.45 + 0.55 * (mix(offset + ordinal) & 65535u) / 65535.0;
        return ((offset + ordinal) & 1u) ? magnitude : -magnitude;
    };
    if (shape > 0) {
        const double height = shape * sample(1);
        const double width = shape * sample(2);
        next["height"] = base.at("height").get<double>() * (1 + 0.22 * height);
        next["radius"] = base.at("radius").get<double>() * (1 + 0.16 * height);
        next["spread"] = base.at("spread").get<double>() * (1 + 0.28 * width);
        next["lean"] = base.at("lean").get<double>() + 0.11 * shape * sample(3);
    }
    if (color > 0) {
        for (const char* key : {"leaf", "tips"}) {
            next[key] = tint(base.at(key).get<std::string>(), 0.16 * color * sample(4),
                             0.22 * color * sample(5));
        }
        next["bark"] = tint(base.at("bark").get<std::string>(), 0.21 * color * sample(6), 0);
    }
    return next;
}
} // namespace Variants

std::shared_ptr<TriangleMesh> makeVariantMesh(const PreviewCache& cache,
                                              const nlohmann::json& prepared,
                                              const std::string& name);
} // namespace Vegetation
