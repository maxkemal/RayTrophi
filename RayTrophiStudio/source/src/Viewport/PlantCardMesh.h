#pragma once

#include "Vegetation/PlantCard.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "Texture.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace PlantCard {
// Match plant_card_id.glsl. The vertex shader adds sector and blend in bits
// 16..28. Opaque ribbons keep bit 31. CPU classification sees the real ID.
inline constexpr uint32_t marker = 0x40000000u;

inline bool build(const Mesh& mesh, const std::vector<float>* source,
                  float x, float y, float z, float height,
                  std::vector<float>& positions, std::vector<float>& normals,
                  std::vector<float>& uvs, std::vector<uint32_t>& ids) {
    if (!mesh || !source || source->empty()) {
        return false;
    }
    const auto name = lookup(mesh);
    if (name.empty()) {
        return false;
    }
    auto& manager = MaterialManager::getInstance();
    const auto id = manager.getMaterialID(name);
    if (id == MaterialManager::INVALID_MATERIAL_ID) {
        return false;
    }
    const auto mat = std::dynamic_pointer_cast<PrincipledBSDF>(manager.getMaterialShared(id));
    if (!mat || !mat->coverage.alphaCutout || !mat->opacityProperty.texture) {
        return false;
    }
    const auto& atlas = mat->albedoProperty.texture;
    const auto& opacity = mat->opacityProperty.texture;
    if (!atlas || !atlas->is_loaded() || !opacity->is_loaded() ||
        atlas->width != 384 || atlas->height != 192 ||
        opacity->width != atlas->width || opacity->height != atlas->height) {
        return false;
    }

    // Reconstruct the same all-azimuth fit as PreviewCache, in source space.
    float radius2 = 0.0f;
    for (size_t i = 0; i + 2 < source->size(); i += 3) {
        const float dx = (*source)[i] - x;
        const float dz = (*source)[i + 2] - z;
        radius2 = (std::max)(radius2, dx * dx + dz * dz);
    }
    const float half = (std::max)({0.001f, height, 2.f * std::sqrt(radius2)}) / 1.84f;
    if (!(half > 0.f) || !std::isfinite(half)) {
        return false;
    }
    // Keep the exact same pivot for every vertex, even at sector boundaries.
    // The shader recovers the signed corner offset from the position.
    for (int corner : {0, 1, 3, 0, 3, 2}) {
        const float px = x + ((corner & 1) ? half : -half);
        const float py = y + ((corner & 2) ? half : -half);
        positions.insert(positions.end(), {px, py, z});
        normals.insert(normals.end(), {0.f, 0.f, 1.f});
        uvs.insert(uvs.end(), {x, y});
        ids.push_back(marker | id);
    }
    return true;
}

inline bool restoreMaterialIds(std::vector<uint32_t>& ids) {
    bool packed = false;
    for (auto& id : ids) {
        if ((id & 0xe0000000u) == marker) {
            id &= 0xffffu;
            packed = true;
        }
    }
    return packed;
}
} // namespace PlantCard
