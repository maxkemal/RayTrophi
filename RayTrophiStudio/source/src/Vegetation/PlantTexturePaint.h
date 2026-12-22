#pragma once

#include "Vegetation/VegetationBuild.h"
#include "Paint/BrushMath.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>

namespace Vegetation::TexturePaint {
using Json = nlohmann::json;
inline constexpr size_t maxDabs = 512;

inline constexpr std::array<const char*, 5> modes{
    "normal", "add", "multiply", "screen", "overlay"
};

inline size_t count(const Json& paint) {
    if (paint.is_array()) {
        return paint.size();
    }
    size_t total = 0;
    for (const auto& layer : paint.at("layers")) {
        total += layer.at("dabs").size();
    }
    return total;
}

inline std::string validateDabs(const Json& dabs) {
    if (!dabs.is_array() || dabs.size() > maxDabs) {
        return "Supply up to 512 texture dabs.";
    }
    const auto unit = [](const Json& n) {
        return n.is_number() && std::isfinite(n.get<double>()) && n >= 0 && n <= 1;
    };
    for (const auto& dab : dabs) {
        if (!dab.is_object() || dab.size() != (dab.contains("falloff") ? 7 : 6) ||
            (dab.contains("falloff") && !unit(dab["falloff"])) || !dab.contains("slot") ||
            (dab["slot"] != "bark" && dab["slot"] != "leaf") ||
            !dab.contains("u") || !unit(dab["u"]) || !dab.contains("v") || !unit(dab["v"]) ||
            !dab.contains("opacity") || !unit(dab["opacity"]) ||
            !dab.contains("radius") || !unit(dab["radius"]) ||
            dab["radius"] < 0.002 || dab["radius"] > 0.125 ||
            !dab.contains("rgb") || !dab["rgb"].is_array() || dab["rgb"].size() != 3 ||
            !std::all_of(dab["rgb"].begin(), dab["rgb"].end(), unit)) {
            return "Each dab needs slot bark/leaf, u, v, opacity and RGB in [0,1], radius 0.002–0.125.";
        }
    }
    return {};
}

inline std::string decode(const Json& paint, Recipe& recipe) {
    if (paint.is_object()) {
        if (paint.size() != 1 || !paint.contains("layers") || !paint["layers"].is_array() ||
            paint["layers"].empty() || paint["layers"].size() > 8) {
            return "Supply 1 to 8 paint layers, bottom first.";
        }
        for (const auto& layer : paint["layers"]) {
            if (!layer.is_object() || layer.size() != 5 || !layer.contains("name") ||
                !layer["name"].is_string() || !layer.contains("visible") ||
                !layer["visible"].is_boolean() || !layer.contains("opacity") ||
                !layer["opacity"].is_number() || !(layer["opacity"] >= 0 && layer["opacity"] <= 1) ||
                !layer.contains("blend") ||
                std::find(modes.begin(), modes.end(), layer["blend"]) == modes.end() ||
                !layer.contains("dabs")) {
                return "Expected name, visible, opacity in [0,1], blend mode and dabs.";
            }
            const auto& name = layer["name"].get_ref<const std::string&>();
            if (name.empty() || name.size() > 64 || name.find('\0') != std::string::npos) {
                return "Layer names must be 1 to 64 UTF-8 bytes without NUL.";
            }
            if (auto error = validateDabs(layer["dabs"]); !error.empty()) {
                return error;
            }
        }
        if (count(paint) > maxDabs) {
            return "Use at most 512 dabs across all layers.";
        }
    } else if (auto error = validateDabs(paint); !error.empty()) {
        return error;
    }
    recipe.texturePaint = paint.empty() ? std::string{} : paint.dump();
    return {};
}

// Row zero is V=0 in the material, editor and GLB. Bark tiles in UV space.
// Leaves share a cutout atlas. Never wrap across its boundary or alter alpha.
template<class Stamp>
inline void raster(const Json& dabs, const Image& image, bool wrap, Stamp stamp,
                   int firstRow = 0, int rows = 4096) {
    for (const auto& dab : dabs) {
        if ((dab.at("slot") == "bark") != wrap) {
            continue;
        }
        const int n = int(image.size);
        if (n <= 0 || image.rgba.size() != size_t(n) * n * 4) {
            continue;
        }
        const double x = dab.at("u").get<double>() * n;
        const double y = dab.at("v").get<double>() * n;
        const double r = std::max(0.75, dab.at("radius").get<double>() * n);
        const float opacity = dab.at("opacity").get<float>();
        const float falloff = dab.value("falloff", 0.65f);
        const auto rgb = dab.at("rgb").get<std::array<double, 3>>();
        for (int j = int(std::floor(y - r)); j < y + r; ++j) {
            const int row = (j + n) % n;
            if (row < firstRow || row >= firstRow + rows) {
                continue;
            }
            for (int i = int(std::floor(x - r)); i < x + r; ++i) {
                if (!wrap && (i < 0 || i >= n || j < 0 || j >= n)) {
                    continue;
                }
                const double dx = (i + 0.5 - x) / r;
                const double dy = (j + 0.5 - y) / r;
                const float distance = float(std::sqrt(dx * dx + dy * dy));
                if (distance > 1) {
                    continue;
                }
                const size_t offset = 4 * (size_t((j + n) % n) * n + (i + n) % n);
                if (!image.rgba[offset + 3]) {
                    continue;
                }
                const float alpha = opacity * Paint::BrushMath::computeBrushWeightNormalized(
                    distance, float(r), falloff);
                stamp(offset, rgb, alpha);
            }
        }
    }
}
} // namespace Vegetation::TexturePaint
