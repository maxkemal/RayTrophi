#pragma once

#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include <array>
#include <cstdint>
#include <memory>

namespace atmosphere {

// Shared decoding for the lens and airborne precipitation. The material is
// a static, linear data texture. Invalid or absent maps mean open sky.
struct CloudShelter {
    static constexpr unsigned side = 512;
    std::shared_ptr<const Texture> texture;
    std::array<float, 4> transform{};

    static CloudShelter fromMaterial(int slot) {
        if (slot < 0 || slot >= 65535) {
            return {};
        }
        const auto material = MaterialManager::getInstance().getMaterialShared(
            static_cast<std::uint16_t>(slot));
        const auto* field = dynamic_cast<const PrincipledBSDF*>(material.get());
        if (!field) {
            return {};
        }
        const auto& image = field->roughnessProperty.texture;
        if (!image || image->width != side || image->height != side ||
            image->pixels.size() != side * side) {
            return {};
        }
        const auto& uv = field->textureTransform;
        return {image, {uv.scale.u, uv.scale.v, uv.translation.u, uv.translation.v}};
    }

    std::uint32_t heightCode(unsigned index) const {
        const auto pixel = texture->pixels[index];
        return pixel.b == 73 ? pixel.r + 256u * pixel.g : 0u;
    }

    bool covered(const Vec3& position) const {
        const float u = position.x * transform[0] + transform[2];
        const float v = position.z * transform[1] + transform[3];
        if (!texture || !(u >= 0 && u < 1 && v >= 0 && v < 1)) {
            return false;
        }
        const auto code = heightCode(static_cast<unsigned>(v * side) * side +
                                     static_cast<unsigned>(u * side));
        return code != 0 && position.y + 0.065f < code / 128.0f - 128.0f;
    }
};

} // namespace atmosphere
