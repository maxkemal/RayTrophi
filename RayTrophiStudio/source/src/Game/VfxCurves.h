#pragma once

#include "Game/TransientVfx.h"
#include <algorithm>
#include <array>
#include <vector>

namespace Game::TransientVfx::Curves {
using RGB = std::array<float, 3>;
using Json = nlohmann::json;
enum Channel { Scale, Bloom, Emission, Color, Count };
constexpr const char* names[] = {"scale", "bloom", "emission", "color"};
constexpr float minimum[] = {.05f, 0.f, 0.f, 0.f};
constexpr float maximum[] = {4.f, 2.f, 8.f, 1.f};
constexpr int limit = 32;

struct Key {
    float time;
    RGB value;
};

struct Curve {
    enum Mode { Linear, Smooth, Step };
    Mode mode = Smooth;
    std::vector<Key> keys;

    // Called only on validated documents, never in the render loop.
    void load(const Json& source, int channel) {
        const auto& name = source.at("mode");
        mode = name == "linear" ? Linear : name == "step" ? Step : Smooth;
        keys.clear();
        for (const auto& pair : source.at("keys")) {
            const auto& v = pair[1];
            keys.push_back({pair[0].get<float>(),
                            channel == Color ? v.get<RGB>() : RGB{v.get<float>()}});
        }
    }

    RGB sample(float time) const {
        const auto next = std::upper_bound(keys.begin(), keys.end(), time,
            [](float t, const Key& key) { return t < key.time; });
        if (next == keys.begin()) {
            return next->value;
        }
        const auto& prev = *(next - 1);
        if (next == keys.end() || mode == Step) {
            return prev.value;
        }
        float t = (time - prev.time) / (next->time - prev.time);
        if (mode == Smooth) {
            t = t * t * (3.f - 2.f * t);
        }
        RGB result = prev.value;
        for (int k = 0; k < 3; ++k) {
            result[k] += (next->value[k] - result[k]) * t;
        }
        return result;
    }
};

struct Style {
    std::array<Curve, Count> channels;
    RGB tint{};
    bool custom = false;

    void load(const Json& layer) {
        custom = layer.contains("color");
        if (custom) {
            tint = layer.at("color").get<RGB>();
        }
        if (layer.contains("curves")) {
            const auto& curves = layer.at("curves");
            for (int i = 0; i < Count; ++i) {
                if (curves.contains(names[i])) {
                    channels[i].load(curves.at(names[i]), i);
                }
            }
        }
    }

    float scalar(Channel channel, float time, float fallback) const {
        const auto& curve = channels[channel];
        return curve.keys.empty() ? fallback : curve.sample(time)[0];
    }
};
} // namespace Game::TransientVfx::Curves
