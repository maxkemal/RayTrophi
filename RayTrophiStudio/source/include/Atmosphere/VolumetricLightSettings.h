#pragma once
// Authored state of the realtime light volume (light shafts, lit fog and dust).
// Engine-wide like the shadow cascade tuning, saved with the project.
// Fog density itself is NOT here: the volume lights the height fog of
// world.set_aerial. Design: docs/dev/VOLUMETRIC_LIGHT.md.

#include <string>
#include "json.hpp"

namespace atmosphere {

struct VolumetricLightSettings {
    bool  enabled = true;
    // Dust exists to show shafts: it fades out where the sun shadow cascades end.
    // Little of it, strongly lit, keeps the view behind clear (hence the gain).
    float dust_density = 0.001f;   // extinction, 1/m (0.001 clear air, 0.02 thick dust)
    float dust_height_m = 0.0f;    // scene y: uniform below, thinning above
    float dust_falloff = 0.02f;    // 1/m above dust_height_m
    float dust_anisotropy = 0.75f;  // Henyey-Greenstein g, -0.95..0.95
    float dust_gain = 3.0f;        // times the physical direct light on the dust
    float patchiness = 0.5f;       // 0 even haze .. 1 separate banks
    float patch_size_m = 25.0f;
};

const VolumetricLightSettings& volumetricLight();
void setVolumetricLight(const VolumetricLightSettings& settings);
nlohmann::json volumetricLightToJson(const VolumetricLightSettings& settings);
// Partial patch. Unknown fields, wrong types and out-of-range values are
// refused and leave `settings` untouched.
bool volumetricLightFromJson(const nlohmann::json& patch, VolumetricLightSettings& settings,
                             std::string& error);

} // namespace atmosphere
