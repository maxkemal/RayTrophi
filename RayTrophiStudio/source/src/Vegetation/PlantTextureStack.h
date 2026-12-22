#pragma once

#include "PlantTexturePaint.h"
#include "Paint/PaintLayerStack.h"

namespace Vegetation::TexturePaint {
inline void compositeRows(const Json& paint, Image& image, bool bark, int start, int rows) {
    if (!image.size || image.rgba.size() != size_t(image.size) * image.size * 4) {
        return;
    }
    if (paint.is_array()) {
        // Keep flat recipes byte-compatible, including rounding between dabs.
        raster(paint, image, bark, [&](size_t offset, const auto& rgb, float alpha) {
            for (int k = 0; k < 3; ++k) {
                Paint::BrushMath::blendPixelChannel(image.rgba[offset + k],
                    uint8_t(std::lround(255 * rgb[k])), alpha);
            }
        });
        return;
    }

    // A build-local stack never mutates the scene's active material or undo queue.
    constexpr auto channel = Paint::PaintChannel::BaseColor;
    Paint::PaintLayerStack stack;
    stack.setResolution(int(image.size), rows);
    const size_t first = size_t(start) * image.size;
    for (const auto& layer : paint.at("layers")) {
        if (!layer.at("visible").get<bool>() || layer.at("opacity") == 0) {
            continue;
        }
        Paint::PaintLayerData* data = nullptr;
        raster(layer.at("dabs"), image, bark, [&](size_t offset, const auto& rgb, float a) {
            if (a <= 0) {
                return;
            }
            if (!data) {
                if (stack.empty()) {
                    const int base = stack.addLayer("Generated");
                    auto& pixels = stack.layerAt(base)->ensurePixels(channel);
                    for (size_t i = 0; i < pixels.size(); ++i) {
                        const auto* c = &image.rgba[4 * (first + i)];
                        pixels[i] = CompactVec4(c[0], c[1], c[2], 255);
                    }
                }
                const int index = stack.addLayer(layer.at("name").get<std::string>());
                data = stack.layerAt(index);
                data->meta.opacity = layer.at("opacity").get<float>();
                const auto mode = std::find(modes.begin(), modes.end(), layer.at("blend"));
                data->meta.blend_mode = static_cast<Paint::LayerBlendMode>(mode - modes.begin());
            }
            // Straight alpha within the layer. Layer opacity is applied once by Mesh Paint.
            auto& c = data->ensurePixels(channel)[offset / 4 - first];
            const float coverage = a + (c.a / 255.f) * (1.f - a);
            auto mix = [&](uint8_t old, double value) {
                return uint8_t(std::lround(std::lerp(double(old), value * 255, double(a / coverage))));
            };
            c = CompactVec4(mix(c.r, rgb[0]), mix(c.g, rgb[1]), mix(c.b, rgb[2]),
                            uint8_t(std::lround(coverage * 255)));
        }, start, rows);
    }
    if (stack.empty()) {
        return;
    }
    std::vector<CompactVec4> result;
    stack.compositeChannel(channel, result, int(image.size), rows);
    for (size_t i = 0; i < result.size(); ++i) {
        auto* c = &image.rgba[4 * (first + i)];
        c[0] = result[i].r;
        c[1] = result[i].g;
        c[2] = result[i].b;
    }
}

inline bool apply(const Recipe& recipe, Material& bark, Material& leaf,
                  const std::atomic<bool>* cancel) {
    if (!recipe.texturePaint.empty()) {
        const auto paint = Json::parse(recipe.texturePaint);
        for (auto* target : {&bark, &leaf}) {
            // Limit layer buffers to 20 MiB even for eight 4K layers plus base and result.
            const int size = int(target->albedo.size);
            const int step = paint.is_array() ? std::max(1, size) : 128;
            for (int row = 0; row < size; row += step) {
                if (cancel && cancel->load()) {
                    return false;
                }
                compositeRows(paint, target->albedo, target == &bark, row,
                              std::min(step, size - row));
            }
        }
    }
    return true;
}
} // namespace Vegetation::TexturePaint
