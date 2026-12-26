#pragma once

#include "LiveWorld/EntityKey.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace Fauna {
struct AnimalVariation {
    bool active = false;
    float size = 0, value = 0, hue = 0, ratio = 0.5f, femaleScale = 1;
    std::string femalePath;

    bool female(uint64_t seed, const LiveWorld::EntityKey& key) const {
        return active && LiveWorld::random01(seed, key, 0x534558u) < ratio;
    }

    float scale(uint64_t seed, const LiveWorld::EntityKey& key) const {
        const float draw = LiveWorld::random01(seed, key, 0x53495au);
        return (1 + size * (2 * draw - 1)) * (female(seed, key) ? femaleScale : 1.f);
    }

    uint16_t tint(uint64_t seed, const LiveWorld::EntityKey& key) const {
        if (!active || (value == 0 && hue == 0)) {
            return 0;
        }
        auto sample = [&](uint32_t stream, float range) {
            const float x = range * (2 * LiveWorld::random01(seed, key, stream) - 1);
            return uint16_t(128 + std::lround(x * 600));
        };
        return sample(0x56414cu, value) | (sample(0x485545u, hue) << 8);
    }
};

inline bool parseVariation(const nlohmann::json& root, AnimalVariation& out, std::string& error) {
    if (!root.contains("variation")) {
        return true;
    }
    const auto& node = root.at("variation");
    if (!node.is_object()) {
        error = "variation: expected object";
        return false;
    }
    out.active = true;
    for (const auto& [key, val] : node.items()) {
        auto read = [&](float& target, double lo, double hi) {
            if (!val.is_number()) {
                return false;
            }
            const double x = val.get<double>();
            if (!std::isfinite(x) || x < lo || x > hi) {
                return false;
            }
            target = static_cast<float>(x);
            return true;
        };
        if (key == "female_model" && val.is_string() && !val.get_ref<const std::string&>().empty()) {
            out.femalePath = val.get<std::string>();
        } else if (!((key == "scale_jitter" && read(out.size, 0, 0.25)) ||
                     (key == "tint_value_jitter" && read(out.value, 0, 0.20)) ||
                     (key == "tint_hue_shift" && read(out.hue, 0, 0.08)) ||
                     (key == "female_ratio" && read(out.ratio, 0, 1)) ||
                     (key == "female_scale" && read(out.femaleScale, 0.5, 1.2)))) {
            error = "variation." + key + ": unknown field or invalid value";
            return false;
        }
    }
    return true;
}
} // namespace Fauna
