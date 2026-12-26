#include "Atmosphere/VolumetricLightSettings.h"

#include <cmath>

namespace atmosphere {
namespace {

VolumetricLightSettings g_settings;

struct Field {
    const char* name;
    float VolumetricLightSettings::* value;
    float lo, hi;
};
constexpr Field kFields[] = {
    {"dust_density", &VolumetricLightSettings::dust_density, 0.0f, 1.0f},
    {"dust_height_m", &VolumetricLightSettings::dust_height_m, -10000.0f, 10000.0f},
    {"dust_falloff", &VolumetricLightSettings::dust_falloff, 0.0f, 10.0f},
    {"dust_anisotropy", &VolumetricLightSettings::dust_anisotropy, -0.95f, 0.95f},
    {"dust_gain", &VolumetricLightSettings::dust_gain, 0.0f, 20.0f},
    {"patchiness", &VolumetricLightSettings::patchiness, 0.0f, 1.0f},
    {"patch_size_m", &VolumetricLightSettings::patch_size_m, 0.5f, 1000.0f},
};

} // namespace

const VolumetricLightSettings& volumetricLight() { return g_settings; }
void setVolumetricLight(const VolumetricLightSettings& settings) { g_settings = settings; }

nlohmann::json volumetricLightToJson(const VolumetricLightSettings& settings) {
    nlohmann::json out = nlohmann::json::object();
    out["enabled"] = settings.enabled;
    for (const Field& f : kFields) out[f.name] = settings.*f.value;
    return out;
}

bool volumetricLightFromJson(const nlohmann::json& patch, VolumetricLightSettings& settings,
                             std::string& error) {
    if (!patch.is_object()) { error = "expected object"; return false; }
    VolumetricLightSettings next = settings;
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        if (it.key() == "enabled") {
            if (!it->is_boolean()) { error = "enabled: expected bool"; return false; }
            next.enabled = it->get<bool>();
            continue;
        }
        const Field* field = nullptr;
        for (const Field& f : kFields) if (it.key() == f.name) field = &f;
        if (!field) { error = it.key() + ": unknown field"; return false; }
        if (!it->is_number()) { error = it.key() + ": expected number"; return false; }
        const double v = it->get<double>();
        if (!std::isfinite(v) || v < field->lo || v > field->hi) {
            error = it.key() + ": must be within " + std::to_string(field->lo) + " .. " +
                    std::to_string(field->hi);
            return false;
        }
        next.*field->value = static_cast<float>(v);
    }
    settings = next;
    return true;
}

} // namespace atmosphere
