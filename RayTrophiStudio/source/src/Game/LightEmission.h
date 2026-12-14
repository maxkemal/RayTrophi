#pragma once

#include "Game/GameModule.h"
#include "Material.h"
#include "MaterialManager.h"
#include "globals.h"

#include <algorithm>
#include <array>

namespace Game::LightEmission {

inline std::vector<uint16_t> pending;

inline bool validate(const nlohmann::json& action, std::string& error) {
    if (!action.contains("emission")) {
        return true;
    }
    const auto& values = action.at("emission");
    if (!values.is_object() || values.empty() || values.size() > 8) {
        error = "light_set_invalid_emission";
        return false;
    }
    for (auto it = values.begin(); it != values.end(); ++it) {
        if (it.key().empty() || it.key().size() > 128 || !jsonScalar(it.value(), 0., 1.e4)) {
            error = "light_set_invalid_emission";
            return false;
        }
    }
    return true;
}

inline bool apply(const nlohmann::json& action, std::string& error) {
    if (!action.contains("emission")) {
        return true;
    }
    if (!validate(action, error)) {
        return false;
    }
    // Resolve every name before changing either the fixture or its light.
    auto& manager = MaterialManager::getInstance();
    struct Change {
        uint16_t id;
        Material* material;
        float strength;
    };
    std::array<Change, 8> changes{};
    size_t count = 0;
    const auto& values = action.at("emission");
    for (auto it = values.begin(); it != values.end(); ++it) {
        const auto id = manager.getMaterialID(it.key());
        auto* material = manager.getMaterial(id);
        if (!material) {
            error = "light_set_material_not_found: " + it.key();
            return false;
        }
        changes[count++] = {id, material, it.value().get<float>()};
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& change = changes[i];
        auto& strength = change.material->emissionProperty.intensity;
        if (strength == change.strength) {
            continue;
        }
        strength = change.strength;
#ifdef RT_PLAYER
        if (std::find(pending.begin(), pending.end(), change.id) == pending.end()) {
            pending.push_back(change.id);
        }
#else
        g_materials_dirty = true;
#endif
    }
    return true;
}

inline bool publish(Backend::IBackend*, std::vector<uint16_t>& materials) {
    if (pending.empty()) {
        return false;
    }
    materials.insert(materials.end(), pending.begin(), pending.end());
    pending.clear();
    return true;
}

} // namespace Game::LightEmission
