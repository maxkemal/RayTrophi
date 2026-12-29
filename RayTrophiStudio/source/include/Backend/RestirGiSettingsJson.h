#pragma once

#include "Backend/RestirGiTypes.h"
#include "json.hpp"
#include <stdexcept>
#include <string>

namespace VulkanRT {

inline nlohmann::json serializeRestirGiSettings(const RestirGiSettings& settings) {
    return {
        {"enabled", settings.enabled},
        {"temporal_m_max", settings.temporal_m_max},
        {"spatial_samples", settings.spatial_samples},
        {"visibility_ray", settings.visibility_ray},
    };
}

inline RestirGiSettings deserializeRestirGiSettings(const nlohmann::json& renderSettings) {
    RestirGiSettings settings;
    const auto entry = renderSettings.find("restir_gi");
    if (entry == renderSettings.end()) {
        return settings; // Old projects and New Project start disabled.
    }
    if (!entry->is_object()) {
        throw std::invalid_argument("render_settings.restir_gi must be an object");
    }
    const auto readBool = [&](const char* key, bool fallback) {
        const auto field = entry->find(key);
        if (field == entry->end()) {
            return fallback;
        }
        if (!field->is_boolean()) {
            throw std::invalid_argument(std::string("invalid restir_gi.") + key);
        }
        return field->get<bool>();
    };
    const auto readInt = [&](const char* key, int fallback, int minimum, int maximum) {
        const auto field = entry->find(key);
        if (field == entry->end()) {
            return fallback;
        }
        if (!field->is_number_integer() || *field < minimum || *field > maximum) {
            throw std::invalid_argument(std::string("invalid restir_gi.") + key);
        }
        return field->get<int>();
    };
    settings.enabled = readBool("enabled", settings.enabled);
    settings.temporal_m_max = readInt("temporal_m_max", settings.temporal_m_max, 1, 20);
    settings.spatial_samples = readInt("spatial_samples", settings.spatial_samples, 0, 3);
    settings.visibility_ray = readBool("visibility_ray", settings.visibility_ray);
    return settings;
}

} // namespace VulkanRT
