#include "Water/WaterWorld.h"
#include "Water/WaterRiverCurve.h"

#include "Water/WaterSpectrum.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace Water {

namespace {

using json = nlohmann::json;

bool isFiniteVec3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

json vec3ToJson(const Vec3& v) {
    return json::array({v.x, v.y, v.z});
}

bool readVec3(const json& j, const char* key, Vec3& out) {
    if (!j.contains(key)) {
        return true;
    }
    const json& val = j[key];
    if (!val.is_array() || val.size() != 3 ||
        !val[0].is_number() || !val[1].is_number() || !val[2].is_number()) {
        return false;
    }
    out = Vec3(val[0].get<float>(), val[1].get<float>(), val[2].get<float>());
    return isFiniteVec3(out);
}

bool readFloat(const json& j, const char* key, float& out) {
    if (!j.contains(key)) {
        return true;
    }
    if (!j[key].is_number()) {
        return false;
    }
    const float v = j[key].get<float>();
    if (!std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

bool readInt(const json& j, const char* key, int& out) {
    if (!j.contains(key)) {
        return true;
    }
    if (!j[key].is_number_integer()) {
        return false;
    }
    out = j[key].get<int>();
    return true;
}

bool readBool(const json& j, const char* key, bool& out) {
    if (!j.contains(key)) {
        return true;
    }
    if (!j[key].is_boolean()) {
        return false;
    }
    out = j[key].get<bool>();
    return true;
}

json wavesToJson(const WaterWaveSpectrumDesc& w) {
    return {
        {"wind_speed_mps", w.windSpeedMps},
        {"wind_direction_rad", w.windDirectionRad},
        {"inherit_atmosphere", w.inheritAtmosphere},
        {"fetch_km", w.fetchKm},
        {"height_scale", w.heightScale},
        {"choppiness", w.choppiness},
        {"time_scale", w.timeScale},
        {"seed", w.seed},
        {"swell_hm0_m", w.swellHm0Meters},
        {"swell_period_s", w.swellPeriodSeconds},
        {"swell_direction_rad", w.swellDirectionRad},
        {"shoaling_strength", w.shoalingStrength},
        {"swash_strength", w.swashStrength},
        {"micro_ripple_strength", w.microRippleStrength},
        {"micro_ripple_scale", w.microRippleScale}
    };
}

WaterError applyWavesPatch(const json& j, WaterWaveSpectrumDesc& w) {
    if (!j.is_object()) {
        return WaterError::fail("invalid_parameter", "waves", "waves must be an object");
    }
    if (!readFloat(j, "wind_speed_mps", w.windSpeedMps)) {
        return WaterError::fail("invalid_parameter", "waves.wind_speed_mps", "expected number");
    }
    if (!readFloat(j, "wind_direction_rad", w.windDirectionRad)) {
        return WaterError::fail("invalid_parameter", "waves.wind_direction_rad", "expected number");
    }
    if (!readBool(j, "inherit_atmosphere", w.inheritAtmosphere)) {
        return WaterError::fail("invalid_parameter", "waves.inherit_atmosphere", "expected bool");
    }
    if (!readFloat(j, "fetch_km", w.fetchKm)) {
        return WaterError::fail("invalid_parameter", "waves.fetch_km", "expected number");
    }
    // `amplitude` changed meaning in file version 5 and was renamed so an old
    // number cannot be read as the new physical scale. A live caller still
    // sending it gets told, instead of the value being dropped silently.
    if (j.contains("amplitude")) {
        return WaterError::fail("invalid_parameter", "waves.amplitude",
                                "renamed to waves.height_scale (1.0 = physical sea for "
                                "this wind/fetch/depth; water.get reports hm0_m)");
    }
    if (!readFloat(j, "height_scale", w.heightScale)) {
        return WaterError::fail("invalid_parameter", "waves.height_scale", "expected number");
    }
    if (!readFloat(j, "choppiness", w.choppiness)) {
        return WaterError::fail("invalid_parameter", "waves.choppiness", "expected number");
    }
    // Removed in file version 6: it stretched wavelengths without changing
    // the dispersion, i.e. it made physically impossible waves, and the GPU
    // never read it. Wind, fetch and depth set the wavelength.
    if (j.contains("frequency_scale")) {
        return WaterError::fail("invalid_parameter", "waves.frequency_scale",
                                "removed: wavelength follows wind_speed_mps, fetch_km and "
                                "default_depth (water.get derived.peak_wavelength_m)");
    }
    if (!readFloat(j, "time_scale", w.timeScale)) {
        return WaterError::fail("invalid_parameter", "waves.time_scale", "expected number");
    }
    if (j.contains("seed")) {
        if (!j["seed"].is_number_integer() && !j["seed"].is_number_unsigned()) {
            return WaterError::fail("invalid_parameter", "waves.seed", "expected integer");
        }
        const int64_t seed = j["seed"].get<int64_t>();
        if (seed < 0 || seed > 0xFFFFFFFFll) {
            return WaterError::fail("invalid_parameter", "waves.seed", "seed must be in [0, 2^32)");
        }
        w.seed = static_cast<uint32_t>(seed);
    }
    if (!readFloat(j, "swell_hm0_m", w.swellHm0Meters)) {
        return WaterError::fail("invalid_parameter", "waves.swell_hm0_m", "expected number");
    }
    if (!readFloat(j, "swell_period_s", w.swellPeriodSeconds)) {
        return WaterError::fail("invalid_parameter", "waves.swell_period_s", "expected number");
    }
    if (!readFloat(j, "swell_direction_rad", w.swellDirectionRad)) {
        return WaterError::fail("invalid_parameter", "waves.swell_direction_rad", "expected number");
    }
    if (!readFloat(j, "shoaling_strength", w.shoalingStrength)) {
        return WaterError::fail("invalid_parameter", "waves.shoaling_strength", "expected number");
    }
    if (!readFloat(j, "swash_strength", w.swashStrength)) {
        return WaterError::fail("invalid_parameter", "waves.swash_strength", "expected number");
    }
    if (!readFloat(j, "micro_ripple_strength", w.microRippleStrength)) {
        return WaterError::fail("invalid_parameter", "waves.micro_ripple_strength", "expected number");
    }
    if (!readFloat(j, "micro_ripple_scale", w.microRippleScale)) {
        return WaterError::fail("invalid_parameter", "waves.micro_ripple_scale", "expected number");
    }
    return WaterError::success();
}

// Pre-version-5 files: `amplitude` scaled an unnormalised spectrum and
// time_scale never reached the GPU. Convert explicitly so an old scene keeps
// the wave HEIGHT it showed (heightScale = old Hm0 / physical Hm0) and the
// speed it showed (time_scale 1), and log what changed. Removed foam fields
// are dropped here so the strict patch reader can reject them from callers.
void convertPreVersion5Body(json& item) {
    if (!item.is_object()) return;
    if (item.contains("foam") && item["foam"].is_object()) {
        item["foam"].erase("threshold");
        item["foam"].erase("noise_scale");
    }
    if (!item.contains("waves") || !item["waves"].is_object()) return;
    json& w = item["waves"];
    const std::string name = item.value("name", std::string("?"));
    const std::string kind = item.value("kind", std::string("ocean"));
    if (w.contains("amplitude") && w["amplitude"].is_number() &&
        (kind == "river" || kind == "stream" || kind == "volume")) {
        // Not spectral. A river's ribbon undulation was `amplitude` metres
        // directly and is 0.10 m * height_scale now; a volume has no waves.
        const float oldAmp = w["amplitude"].get<float>();
        const double scale = (kind == "volume") ? 1.0 : std::clamp(oldAmp / 0.10, 0.0, 8.0);
        w.erase("amplitude");
        w["height_scale"] = scale;
        if (kind != "volume") {
            std::fprintf(stderr,
                         "[WaterV4] converted river '%s' from file version < 5: amplitude "
                         "%.3f m -> height_scale %.3f (x 0.10 m)\n",
                         name.c_str(), oldAmp, scale);
        }
    }
    if (w.contains("amplitude") && w["amplitude"].is_number()) {
        const float oldAmp = w["amplitude"].get<float>();
        WaterWaveSpectrumDesc desc;
        readFloat(w, "wind_speed_mps", desc.windSpeedMps);
        readFloat(w, "wind_direction_rad", desc.windDirectionRad);
        readFloat(w, "fetch_km", desc.fetchKm);
        float depth = 15.0f;
        readFloat(item, "default_depth", depth);
        desc.heightScale = 1.0f;
        const double oldHm0 = legacyAmplitudeGridHm0(desc, oldAmp, depth, 128u);
        const double newHm0 = computeWaterSpectrumStats(desc, depth, 128u).hm0Grid;
        double scale = (newHm0 > 1e-6) ? oldHm0 / newHm0 : 1.0;
        scale = std::clamp(scale, 0.0, 8.0);
        w.erase("amplitude");
        w["height_scale"] = scale;
        std::fprintf(stderr,
                     "[WaterV4] converted '%s' from file version < 5: amplitude %.3f -> "
                     "height_scale %.3f (Hm0 kept at %.3f m; physical Hm0 %.3f m)\n",
                     name.c_str(), oldAmp, scale, oldHm0, newHm0);
    }
    if (w.contains("time_scale") && w["time_scale"].is_number() &&
        std::abs(w["time_scale"].get<float>() - 1.0f) > 1e-6f) {
        std::fprintf(stderr,
                     "[WaterV4] '%s': time_scale %.3f was never applied on the GPU before "
                     "version 5; reset to 1.0 to keep the speed the scene showed\n",
                     name.c_str(), w["time_scale"].get<float>());
        w["time_scale"] = 1.0f;
    }
}

json materialToJson(const WaterMaterialDesc& m) {
    return {
        {"absorption_rgb", vec3ToJson(m.absorptionRgb)},
        {"absorption_density", m.absorptionDensity},
        {"scattering_rgb", vec3ToJson(m.scatteringRgb)},
        {"scattering_anisotropy", m.scatteringAnisotropy},
        {"depth_max", m.depthMax},
        {"ior", m.ior},
        {"roughness", m.roughness},
        {"clarity", m.clarity},
        {"turbidity", m.turbidity},
        {"caustic_intensity", m.causticIntensity},
        {"caustic_scale", m.causticScale},
        {"caustic_speed", m.causticSpeed}
    };
}

WaterError applyMaterialPatch(const json& j, WaterMaterialDesc& m) {
    if (!j.is_object()) {
        return WaterError::fail("invalid_parameter", "material", "material must be an object");
    }
    if (!readVec3(j, "absorption_rgb", m.absorptionRgb)) {
        return WaterError::fail("invalid_parameter", "material.absorption_rgb", "expected [r,g,b]");
    }
    if (!readFloat(j, "absorption_density", m.absorptionDensity)) {
        return WaterError::fail("invalid_parameter", "material.absorption_density", "expected number");
    }
    if (!readVec3(j, "scattering_rgb", m.scatteringRgb)) {
        return WaterError::fail("invalid_parameter", "material.scattering_rgb", "expected [r,g,b]");
    }
    if (!readFloat(j, "scattering_anisotropy", m.scatteringAnisotropy)) {
        return WaterError::fail("invalid_parameter", "material.scattering_anisotropy", "expected number");
    }
    if (!readFloat(j, "depth_max", m.depthMax)) {
        return WaterError::fail("invalid_parameter", "material.depth_max", "expected number");
    }
    if (!readFloat(j, "ior", m.ior)) {
        return WaterError::fail("invalid_parameter", "material.ior", "expected number");
    }
    if (!readFloat(j, "roughness", m.roughness)) {
        return WaterError::fail("invalid_parameter", "material.roughness", "expected number");
    }
    if (!readFloat(j, "turbidity", m.turbidity)) {
        return WaterError::fail("invalid_parameter", "material.turbidity", "expected number");
    }
    if (!readFloat(j, "clarity", m.clarity)) {
        return WaterError::fail("invalid_parameter", "material.clarity", "expected number");
    }
    if (!readFloat(j, "caustic_intensity", m.causticIntensity)) {
        return WaterError::fail("invalid_parameter", "material.caustic_intensity", "expected number");
    }
    if (!readFloat(j, "caustic_scale", m.causticScale)) {
        return WaterError::fail("invalid_parameter", "material.caustic_scale", "expected number");
    }
    if (!readFloat(j, "caustic_speed", m.causticSpeed)) {
        return WaterError::fail("invalid_parameter", "material.caustic_speed", "expected number");
    }
    return WaterError::success();
}

json foamToJson(const WaterFoamDesc& f) {
    return {
        {"amount", f.amount},
        {"shore_distance", f.shoreDistance},
        {"shore_intensity", f.shoreIntensity},
        {"decay_rate", f.decayRate},
        {"jacobian_threshold", f.jacobianThreshold}
    };
}

WaterError applyFoamPatch(const json& j, WaterFoamDesc& f) {
    if (!j.is_object()) {
        return WaterError::fail("invalid_parameter", "foam", "foam must be an object");
    }
    // threshold / noise_scale were stored, packed and never read by any
    // shader (plan section 2.4); deleted in file version 5.
    if (j.contains("threshold") || j.contains("noise_scale")) {
        return WaterError::fail("invalid_parameter", "foam",
                                "foam.threshold and foam.noise_scale were removed (never "
                                "used); whitecaps follow foam.jacobian_threshold");
    }
    if (!readFloat(j, "amount", f.amount) ||
        !readFloat(j, "shore_distance", f.shoreDistance) ||
        !readFloat(j, "shore_intensity", f.shoreIntensity) ||
        !readFloat(j, "decay_rate", f.decayRate) ||
        !readFloat(j, "jacobian_threshold", f.jacobianThreshold)) {
        return WaterError::fail("invalid_parameter", "foam", "expected finite numeric foam values");
    }
    return WaterError::success();
}

json underwaterToJson(const WaterUnderwaterDesc& u) {
    return {
        {"enabled", u.enabled},
        {"fog_density", u.fogDensity},
        {"fog_absorption_rgb", vec3ToJson(u.fogAbsorptionRgb)},
        {"fog_scattering_rgb", vec3ToJson(u.fogScatteringRgb)},
        {"god_ray_intensity", u.godRayIntensity},
        {"caustic_projection", u.causticProjection},
        {"meniscus_thickness", u.meniscusThickness},
        {"audio_low_pass_hz", u.audioLowPassHz}
    };
}

WaterError applyUnderwaterPatch(const json& j, WaterUnderwaterDesc& u) {
    if (!j.is_object()) {
        return WaterError::fail("invalid_parameter", "underwater", "underwater must be an object");
    }
    if (!readBool(j, "enabled", u.enabled) ||
        !readFloat(j, "fog_density", u.fogDensity) ||
        !readVec3(j, "fog_absorption_rgb", u.fogAbsorptionRgb) ||
        !readVec3(j, "fog_scattering_rgb", u.fogScatteringRgb) ||
        !readFloat(j, "god_ray_intensity", u.godRayIntensity) ||
        !readFloat(j, "caustic_projection", u.causticProjection) ||
        !readFloat(j, "meniscus_thickness", u.meniscusThickness) ||
        !readFloat(j, "audio_low_pass_hz", u.audioLowPassHz)) {
        return WaterError::fail("invalid_parameter", "underwater", "invalid underwater parameters");
    }
    return WaterError::success();
}

json riverPointToJson(const WaterRiverPoint& p) {
    return {
        {"position", vec3ToJson(p.position)},
        {"tangent_in", vec3ToJson(p.tangentIn)},
        {"tangent_out", vec3ToJson(p.tangentOut)},
        {"width", p.width},
        {"depth", p.depth},
        {"discharge", p.discharge},
        {"flow_speed", p.flowSpeed},
        {"froude", p.froude},
        {"foam_potential", p.foamPotential},
        {"auto_tangent", p.autoTangent}
    };
}

WaterError parseRiverPoints(const json& arr, std::vector<WaterRiverPoint>& out) {
    if (!arr.is_array()) {
        return WaterError::fail("invalid_parameter", "river_points", "expected array");
    }
    std::vector<WaterRiverPoint> parsed;
    parsed.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        const json& pj = arr[i];
        if (!pj.is_object()) {
            return WaterError::fail("invalid_parameter", "river_points", "each point must be object");
        }
        WaterRiverPoint pt;
        if (!readVec3(pj, "position", pt.position) ||
            !readVec3(pj, "tangent_in", pt.tangentIn) ||
            !readVec3(pj, "tangent_out", pt.tangentOut) ||
            !readFloat(pj, "width", pt.width) ||
            !readFloat(pj, "depth", pt.depth) ||
            !readFloat(pj, "discharge", pt.discharge) ||
            !readFloat(pj, "flow_speed", pt.flowSpeed) ||
            !readFloat(pj, "froude", pt.froude) ||
            !readFloat(pj, "foam_potential", pt.foamPotential) ||
            !readBool(pj, "auto_tangent", pt.autoTangent)) {
            return WaterError::fail("invalid_parameter", "river_points", "invalid river point field");
        }
        if (pt.width <= 0.0f) {
            return WaterError::fail("invalid_parameter", "river_points.width", "width must be > 0");
        }
        if (pt.depth < 0.0f) {
            return WaterError::fail("invalid_parameter", "river_points.depth", "depth must be >= 0");
        }
        parsed.push_back(pt);
    }
    out = std::move(parsed);
    return WaterError::success();
}

} // namespace

// ------------------------------------------------------------------ Enum utils

const char* waterBodyKindToString(WaterBodyKind kind) {
    switch (kind) {
        case WaterBodyKind::Ocean: return "ocean";
        case WaterBodyKind::Lake: return "lake";
        case WaterBodyKind::River: return "river";
        case WaterBodyKind::Volume: return "volume";
    }
    return "ocean";
}

bool parseWaterBodyKind(const std::string& text, WaterBodyKind& out) {
    if (text == "ocean") { out = WaterBodyKind::Ocean; return true; }
    if (text == "lake" || text == "pond" || text == "pool") { out = WaterBodyKind::Lake; return true; }
    if (text == "river" || text == "stream") { out = WaterBodyKind::River; return true; }
    if (text == "volume") { out = WaterBodyKind::Volume; return true; }
    return false;
}

const char* waterVolumeModeToString(WaterVolumeMode mode) {
    switch (mode) {
        case WaterVolumeMode::None: return "none";
        case WaterVolumeMode::Volume: return "volume";
        case WaterVolumeMode::FlyThrough: return "fly_through";
        case WaterVolumeMode::Tunnel: return "tunnel";
        case WaterVolumeMode::Portal: return "portal";
        case WaterVolumeMode::Clip: return "clip";
    }
    return "none";
}

bool parseWaterVolumeMode(const std::string& text, WaterVolumeMode& out) {
    if (text == "none") { out = WaterVolumeMode::None; return true; }
    if (text == "volume") { out = WaterVolumeMode::Volume; return true; }
    if (text == "fly_through") { out = WaterVolumeMode::FlyThrough; return true; }
    if (text == "tunnel") { out = WaterVolumeMode::Tunnel; return true; }
    if (text == "portal") { out = WaterVolumeMode::Portal; return true; }
    if (text == "clip") { out = WaterVolumeMode::Clip; return true; }
    return false;
}

const char* waterPresetToString(WaterPreset preset) {
    switch (preset) {
        case WaterPreset::Custom: return "custom";
        case WaterPreset::CalmOcean: return "calm_ocean";
        case WaterPreset::StormyOcean: return "stormy_ocean";
        case WaterPreset::TropicalOcean: return "tropical_ocean";
        case WaterPreset::Lake: return "lake";
        case WaterPreset::Pond: return "pond";
        case WaterPreset::River: return "river";
        case WaterPreset::Pool: return "pool";
    }
    return "custom";
}

bool parseWaterPreset(const std::string& text, WaterPreset& out) {
    if (text == "custom") { out = WaterPreset::Custom; return true; }
    if (text == "calm_ocean") { out = WaterPreset::CalmOcean; return true; }
    if (text == "stormy_ocean") { out = WaterPreset::StormyOcean; return true; }
    if (text == "tropical_ocean") { out = WaterPreset::TropicalOcean; return true; }
    if (text == "lake") { out = WaterPreset::Lake; return true; }
    if (text == "pond") { out = WaterPreset::Pond; return true; }
    if (text == "river") { out = WaterPreset::River; return true; }
    if (text == "pool") { out = WaterPreset::Pool; return true; }
    return false;
}

const char* waterTimeModeToString(WaterTimeMode mode) {
    switch (mode) {
        case WaterTimeMode::Realtime: return "realtime";
        case WaterTimeMode::Timeline: return "timeline";
        case WaterTimeMode::Static: return "static";
    }
    return "realtime";
}

bool parseWaterTimeMode(const std::string& text, WaterTimeMode& out) {
    if (text == "realtime") { out = WaterTimeMode::Realtime; return true; }
    if (text == "timeline") { out = WaterTimeMode::Timeline; return true; }
    if (text == "static") { out = WaterTimeMode::Static; return true; }
    return false;
}

const char* waterQualityTierToString(WaterQualityTier tier) {
    switch (tier) {
        case WaterQualityTier::CinematicRT: return "cinematic_rt";
        case WaterQualityTier::GameRaster: return "game_raster";
        case WaterQualityTier::Mobile: return "mobile";
    }
    return "game_raster";
}

bool parseWaterQualityTier(const std::string& text, WaterQualityTier& out) {
    if (text == "cinematic_rt") { out = WaterQualityTier::CinematicRT; return true; }
    if (text == "game_raster") { out = WaterQualityTier::GameRaster; return true; }
    if (text == "mobile") { out = WaterQualityTier::Mobile; return true; }
    return false;
}

const char* waterChannelToString(WaterChannel channel) {
    switch (channel) {
        case WaterChannel::Level: return "level";
        case WaterChannel::AnimatedWaves: return "animated_waves";
        case WaterChannel::DynamicWaves: return "dynamic_waves";
        case WaterChannel::Depth: return "depth";
        case WaterChannel::Flow: return "flow";
        case WaterChannel::Foam: return "foam";
        case WaterChannel::Absorption: return "absorption";
        case WaterChannel::Scattering: return "scattering";
        case WaterChannel::Albedo: return "albedo";
        case WaterChannel::Clip: return "clip";
        case WaterChannel::Shadow: return "shadow";
        case WaterChannel::Count: return "count";
    }
    return "unknown";
}

// ★ Presets are PHYSICAL since file version 5: heightScale 1 and timeScale 1,
//   the sea state comes from wind, fetch and depth alone. Calibrated with a
//   numpy replica of the GPU spectrum at 15 m depth (128^2, three cascades):
//   calm 4.5 m/s / 60 km -> Hm0 0.79 m, Tp 4.0 s; storm 22 m/s / 120 km ->
//   Hm0 3.5 m, Tp 8.6 s, 2-6 % whitecap cover; tropical 0.54 m; lake 0.11 m;
//   pond 13 mm; river 26 mm; pool ~0. A preset that "looks too calm" is the
//   physics for that wind: raise wind or fetch, not heightScale.
void applyWaterPreset(WaterPreset preset, WaterBody& body) {
    body.preset = preset;
    switch (preset) {
        case WaterPreset::CalmOcean:
            body.waves.windSpeedMps = 4.5f;
            body.waves.fetchKm = 60.0f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 0.9f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.45f, 0.12f, 0.05f);
            body.material.absorptionDensity = 0.35f;
            body.material.scatteringRgb = Vec3(0.03f, 0.15f, 0.22f);
            body.material.roughness = 0.02f;
            body.material.clarity = 0.78f;
            body.foam.amount = 0.08f;
            body.foam.shoreIntensity = 0.65f;
            break;

        case WaterPreset::StormyOcean:
            body.waves.windSpeedMps = 22.0f;
            body.waves.fetchKm = 120.0f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 1.4f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.55f, 0.25f, 0.18f);
            body.material.absorptionDensity = 0.65f;
            body.material.scatteringRgb = Vec3(0.05f, 0.10f, 0.13f);
            body.material.roughness = 0.06f;
            body.material.clarity = 0.35f;
            body.foam.amount = 0.48f;
            body.foam.shoreIntensity = 0.95f;
            break;

        case WaterPreset::TropicalOcean:
            body.waves.windSpeedMps = 5.0f;
            body.waves.fetchKm = 25.0f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 0.8f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.32f, 0.06f, 0.03f);
            body.material.absorptionDensity = 0.18f;
            body.material.scatteringRgb = Vec3(0.06f, 0.32f, 0.36f);
            body.material.roughness = 0.012f;
            body.material.clarity = 0.94f;
            body.foam.amount = 0.05f;
            body.foam.shoreIntensity = 0.55f;
            break;

        case WaterPreset::Lake:
            body.waves.windSpeedMps = 4.0f;
            body.waves.fetchKm = 2.0f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 0.7f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.38f, 0.16f, 0.09f);
            body.material.absorptionDensity = 0.42f;
            body.material.scatteringRgb = Vec3(0.05f, 0.16f, 0.18f);
            body.material.roughness = 0.015f;
            body.material.clarity = 0.68f;
            body.foam.amount = 0.02f;
            body.foam.shoreIntensity = 0.35f;
            break;

        case WaterPreset::Pond:
            body.waves.windSpeedMps = 2.0f;
            body.waves.fetchKm = 0.2f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 0.5f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.42f, 0.26f, 0.18f);
            body.material.absorptionDensity = 0.65f;
            body.material.scatteringRgb = Vec3(0.06f, 0.12f, 0.07f);
            body.material.roughness = 0.025f;
            body.material.clarity = 0.42f;
            body.foam.amount = 0.0f;
            body.foam.shoreIntensity = 0.18f;
            break;

        case WaterPreset::River:
            body.waves.windSpeedMps = 3.0f;
            body.waves.fetchKm = 0.3f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 0.5f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.40f, 0.20f, 0.12f);
            body.material.absorptionDensity = 0.48f;
            body.material.scatteringRgb = Vec3(0.06f, 0.17f, 0.14f);
            body.material.roughness = 0.028f;
            body.material.clarity = 0.58f;
            body.foam.amount = 0.16f;
            body.foam.shoreIntensity = 0.55f;
            break;

        case WaterPreset::Pool:
            body.waves.windSpeedMps = 1.0f;
            body.waves.fetchKm = 0.03f;
            body.waves.heightScale = 1.0f;
            body.waves.choppiness = 0.3f;
            body.waves.timeScale = 1.0f;
            body.material.absorptionRgb = Vec3(0.28f, 0.05f, 0.02f);
            body.material.absorptionDensity = 0.15f;
            body.material.scatteringRgb = Vec3(0.08f, 0.34f, 0.44f);
            body.material.roughness = 0.008f;
            body.material.clarity = 0.96f;
            body.foam.amount = 0.0f;
            body.foam.shoreIntensity = 0.1f;
            break;

        case WaterPreset::Custom:
            break;
    }
}

// ------------------------------------------------------------------ WaterWorld

WaterWorld& WaterWorld::global() {
    static WaterWorld instance;
    return instance;
}

void WaterWorld::clear() {
    bodies_.clear();
    nextId_ = 1;
    timeSeconds_ = 0.0;
    timeMode_ = WaterTimeMode::Realtime;
    bumpLayoutVersion();
}

void WaterWorld::setTimeMode(WaterTimeMode mode) {
    timeMode_ = mode;
}

void WaterWorld::setTimeSeconds(double seconds) {
    if (std::isfinite(seconds)) {
        timeSeconds_ = seconds;
    }
}

void WaterWorld::advanceRealtime(double deltaSeconds) {
    // Only Realtime follows wall/game time. Timeline is owned by the timeline
    // frame (syncTimeline) and Static never moves on its own; before W0 the
    // viewport advanced Timeline like Realtime, so scrubbing did nothing.
    if (timeMode_ != WaterTimeMode::Realtime) {
        return;
    }
    if (std::isfinite(deltaSeconds) && deltaSeconds > 0.0) {
        timeSeconds_ += deltaSeconds;
    }
}

void WaterWorld::syncTimeline(double timelineSeconds) {
    if (timeMode_ != WaterTimeMode::Timeline) {
        return;
    }
    if (std::isfinite(timelineSeconds)) {
        timeSeconds_ = timelineSeconds;
    }
}

WaterError WaterWorld::setCascadeConfig(const WaterCascadeConfig& config) {
    if (config.sliceCount < 1 || config.sliceCount > 12) {
        return WaterError::fail("invalid_parameter", "slice_count",
                                "slice_count must be between 1 and 12");
    }
    if (config.baseScaleMeters <= 0.1f || !std::isfinite(config.baseScaleMeters)) {
        return WaterError::fail("invalid_parameter", "base_scale_meters",
                                "base_scale_meters must be > 0.1");
    }
    if (config.resolution < 32 || config.resolution > 1024 ||
        (config.resolution & (config.resolution - 1)) != 0) {
        return WaterError::fail("invalid_parameter", "resolution",
                                "resolution must be a power of two between 32 and 1024");
    }
    cascadeConfig_ = config;
    bumpLayoutVersion();
    return WaterError::success();
}

void WaterWorld::bumpLayoutVersion() {
    ++layoutVersion_;
}

void WaterWorld::recomputeRiverBounds(WaterBody& body) {
    if (body.kind != WaterBodyKind::River || body.riverPoints.empty()) {
        return;
    }
    Vec3 bmin(std::numeric_limits<float>::max());
    Vec3 bmax(std::numeric_limits<float>::lowest());
    for (const auto& pt : body.riverPoints) {
        const float halfW = pt.width * 0.5f;
        const float d = (std::max)(pt.depth, 0.5f);
        bmin.x = (std::min)(bmin.x, pt.position.x - halfW);
        bmin.y = (std::min)(bmin.y, pt.position.y - d);
        bmin.z = (std::min)(bmin.z, pt.position.z - halfW);
        bmax.x = (std::max)(bmax.x, pt.position.x + halfW);
        bmax.y = (std::max)(bmax.y, pt.position.y + 1.0f);
        bmax.z = (std::max)(bmax.z, pt.position.z + halfW);
    }
    // The curve swings outside the box of its control points on a bend.
    const RiverCurve curve = buildRiverCurve(body);
    if (curve.valid()) {
        bmin.x = (std::min)(bmin.x, curve.minX); bmin.z = (std::min)(bmin.z, curve.minZ);
        bmax.x = (std::max)(bmax.x, curve.maxX); bmax.z = (std::max)(bmax.z, curve.maxZ);
    }
    body.boundsMin = bmin;
    body.boundsMax = bmax;
}

WaterError WaterWorld::validateBody(const WaterBody& body) {
    if (body.name.empty()) {
        return WaterError::fail("invalid_parameter", "name", "name must not be empty");
    }
    if (!std::isfinite(body.elevation)) {
        return WaterError::fail("invalid_parameter", "elevation", "elevation must be finite");
    }
    if (body.defaultDepth < 0.0f || !std::isfinite(body.defaultDepth)) {
        return WaterError::fail("invalid_parameter", "default_depth", "default_depth must be >= 0");
    }
    if (!isFiniteVec3(body.boundsMin) || !isFiniteVec3(body.boundsMax)) {
        return WaterError::fail("invalid_parameter", "bounds", "bounds must be finite");
    }
    if (!body.isInfinite &&
        (body.boundsMin.x >= body.boundsMax.x ||
         body.boundsMin.y >= body.boundsMax.y ||
         body.boundsMin.z >= body.boundsMax.z)) {
        return WaterError::fail("invalid_parameter", "bounds", "bounds_min must be < bounds_max");
    }
    if (body.kind == WaterBodyKind::River && body.riverPoints.size() < 2) {
        return WaterError::fail("invalid_parameter", "river_points",
                                "river requires at least 2 control points");
    }
    if (!(body.waterfallSpray >= 0.0f && body.waterfallSpray <= 2.0f)) {
        return WaterError::fail("invalid_parameter", "waterfall_spray", "waterfall_spray must be in [0, 2]");
    }
    if (!(body.riverSoundGain >= 0.0f && body.riverSoundGain <= 4.0f)) {
        return WaterError::fail("invalid_parameter", "river_sound_gain", "river_sound_gain must be in [0, 4]");
    }
    if (!std::isfinite(body.material.turbidity) ||
        body.material.turbidity < 0.0f || body.material.turbidity > 1.0f) {
        return WaterError::fail("invalid_parameter", "material.turbidity",
                                "turbidity must be in [0, 1]");
    }
    if (body.material.ior < 1.0f || body.material.ior > 2.5f) {
        return WaterError::fail("invalid_parameter", "material.ior", "ior must be in [1.0, 2.5]");
    }
    if (body.waves.windSpeedMps < 0.0f) {
        return WaterError::fail("invalid_parameter", "waves.wind_speed_mps",
                                "wind_speed_mps must be >= 0");
    }
    if (body.waves.heightScale < 0.0f || body.waves.heightScale > 8.0f) {
        return WaterError::fail("invalid_parameter", "waves.height_scale",
                                "height_scale must be in [0, 8] (1.0 = physical)");
    }
    if (body.waves.fetchKm <= 0.0f) {
        return WaterError::fail("invalid_parameter", "waves.fetch_km", "fetch_km must be > 0");
    }
    if (!(body.waves.timeScale >= 0.0f && body.waves.timeScale <= 8.0f)) {
        return WaterError::fail("invalid_parameter", "waves.time_scale",
                                "time_scale must be in [0, 8] (1.0 = real time)");
    }
    if (!(body.waves.swellHm0Meters >= 0.0f && body.waves.swellHm0Meters <= 20.0f)) {
        return WaterError::fail("invalid_parameter", "waves.swell_hm0_m",
                                "swell_hm0_m must be in [0, 20] m (0 = no swell)");
    }
    if (!(body.waves.swellPeriodSeconds >= 4.0f && body.waves.swellPeriodSeconds <= 25.0f)) {
        return WaterError::fail("invalid_parameter", "waves.swell_period_s",
                                "swell_period_s must be in [4, 25] s");
    }
    if (!std::isfinite(body.waves.swellDirectionRad)) {
        return WaterError::fail("invalid_parameter", "waves.swell_direction_rad",
                                "swell_direction_rad must be finite");
    }
    return WaterError::success();
}

WaterError WaterWorld::createBody(const WaterBody& spec, uint64_t& outId) {
    WaterBody body = spec;
    if (body.kind == WaterBodyKind::River) {
        recomputeRiverBounds(body);
    }
    const WaterError valid = validateBody(body);
    if (!valid.ok) {
        return valid;
    }
    body.id = nextId_++;
    body.revision = 1;
    outId = body.id;
    bodies_.push_back(std::move(body));
    bumpLayoutVersion();
    return WaterError::success();
}

bool WaterWorld::inheritAtmosphereWind(float dirX, float dirZ, float speedMps) {
    if (!std::isfinite(dirX) || !std::isfinite(dirZ) || !std::isfinite(speedMps)) {
        return false;
    }
    const bool hasDir = dirX * dirX + dirZ * dirZ > 1e-8f;
    // Quantised so a keyframed or gusting wind does not rebuild the spectrum
    // every frame; the same quanta decide when a body is "out of date".
    const float speed = std::round((std::max)(speedMps, 0.0f) * 4.0f) / 4.0f;
    const float kDegree = 0.017453292f;
    bool changed = false;
    for (WaterBody& b : bodies_) {
        if (!b.waves.inheritAtmosphere ||
            (b.kind != WaterBodyKind::Ocean && b.kind != WaterBodyKind::Lake)) {
            continue;
        }
        float dir = b.waves.windDirectionRad;
        if (hasDir) {
            dir = std::round(std::atan2(dirZ, dirX) / kDegree) * kDegree;
        }
        const float dDir = std::remainder(dir - b.waves.windDirectionRad, 6.2831853f);
        if (std::fabs(speed - b.waves.windSpeedMps) < 0.125f && std::fabs(dDir) < 0.5f * kDegree) {
            continue;
        }
        b.waves.windSpeedMps = speed;
        b.waves.windDirectionRad = dir;
        ++b.revision;
        changed = true;
    }
    if (changed) {
        bumpLayoutVersion();
    }
    return changed;
}

WaterError WaterWorld::updateBody(uint64_t id, const json& patch) {
    WaterBody* body = findBody(id);
    if (!body) {
        return WaterError::fail("not_found", "id", "water body not found");
    }
    WaterBody candidate = *body;
    const WaterError err = applyBodyPatch(candidate, patch);
    if (!err.ok) {
        return err;
    }
    if (candidate.kind == WaterBodyKind::River && patch.contains("river_points")) {
        recomputeRiverBounds(candidate);
    }
    const WaterError valid = validateBody(candidate);
    if (!valid.ok) {
        return valid;
    }
    candidate.revision = body->revision + 1;
    *body = std::move(candidate);
    bumpLayoutVersion();
    return WaterError::success();
}

WaterError WaterWorld::removeBody(uint64_t id) {
    const auto it = std::find_if(bodies_.begin(), bodies_.end(),
                                 [id](const WaterBody& b) { return b.id == id; });
    if (it == bodies_.end()) {
        return WaterError::fail("not_found", "id", "water body not found");
    }
    bodies_.erase(it);
    bumpLayoutVersion();
    return WaterError::success();
}

WaterError WaterWorld::setBodyPreset(uint64_t id, WaterPreset preset) {
    WaterBody* body = findBody(id);
    if (!body) {
        return WaterError::fail("not_found", "id", "water body not found");
    }
    applyWaterPreset(preset, *body);
    ++body->revision;
    bumpLayoutVersion();
    return WaterError::success();
}

WaterBody* WaterWorld::findBody(uint64_t id) {
    for (auto& b : bodies_) {
        if (b.id == id) {
            return &b;
        }
    }
    return nullptr;
}

const WaterBody* WaterWorld::findBody(uint64_t id) const {
    for (const auto& b : bodies_) {
        if (b.id == id) {
            return &b;
        }
    }
    return nullptr;
}

WaterBody* WaterWorld::findBodyByName(const std::string& name) {
    for (auto& b : bodies_) {
        if (b.name == name) {
            return &b;
        }
    }
    return nullptr;
}

const WaterBody* WaterWorld::findBodyByName(const std::string& name) const {
    for (const auto& b : bodies_) {
        if (b.name == name) {
            return &b;
        }
    }
    return nullptr;
}

json WaterWorld::bodyToJson(const WaterBody& body) {
    json pts = json::array();
    for (const auto& p : body.riverPoints) {
        pts.push_back(riverPointToJson(p));
    }
    return {
        {"id", body.id},
        {"name", body.name},
        {"kind", waterBodyKindToString(body.kind)},
        {"volume_mode", waterVolumeModeToString(body.volumeMode)},
        {"preset", waterPresetToString(body.preset)},
        {"enabled", body.enabled},
        {"is_infinite", body.isInfinite},
        {"bounds_min", vec3ToJson(body.boundsMin)},
        {"bounds_max", vec3ToJson(body.boundsMax)},
        {"elevation", body.elevation},
        {"default_depth", body.defaultDepth},
        {"input_priority", body.inputPriority},
        {"river_points", std::move(pts)},
        {"river_closed", body.riverClosed},
        {"waterfall_threshold_slope", body.waterfallThresholdSlope},
        {"waterfall_spray", body.waterfallSpray},
        {"river_sound_gain", body.riverSoundGain},
        {"waves", wavesToJson(body.waves)},
        {"material", materialToJson(body.material)},
        {"foam", foamToJson(body.foam)},
        {"underwater", underwaterToJson(body.underwater)},
        {"legacy_source_id", body.legacySourceId},
        {"revision", body.revision}
    };
}

WaterError WaterWorld::applyBodyPatch(WaterBody& body, const json& patch) {
    if (!patch.is_object()) {
        return WaterError::fail("invalid_parameter", "patch", "expected JSON object");
    }
    if (patch.contains("name")) {
        if (!patch["name"].is_string()) {
            return WaterError::fail("invalid_parameter", "name", "expected string");
        }
        body.name = patch["name"].get<std::string>();
    }
    if (patch.contains("kind")) {
        if (!patch["kind"].is_string() ||
            !parseWaterBodyKind(patch["kind"].get<std::string>(), body.kind)) {
            return WaterError::fail("invalid_parameter", "kind",
                                    "expected ocean, lake, river, or volume");
        }
    }
    if (patch.contains("volume_mode")) {
        if (!patch["volume_mode"].is_string() ||
            !parseWaterVolumeMode(patch["volume_mode"].get<std::string>(), body.volumeMode)) {
            return WaterError::fail("invalid_parameter", "volume_mode", "invalid volume_mode");
        }
    }
    if (patch.contains("preset")) {
        WaterPreset preset = body.preset;
        if (!patch["preset"].is_string() ||
            !parseWaterPreset(patch["preset"].get<std::string>(), preset)) {
            return WaterError::fail("invalid_parameter", "preset", "invalid preset");
        }
        applyWaterPreset(preset, body);
    }
    if (!readBool(patch, "enabled", body.enabled) ||
        !readBool(patch, "is_infinite", body.isInfinite) ||
        !readVec3(patch, "bounds_min", body.boundsMin) ||
        !readVec3(patch, "bounds_max", body.boundsMax) ||
        !readFloat(patch, "elevation", body.elevation) ||
        !readFloat(patch, "default_depth", body.defaultDepth) ||
        !readInt(patch, "input_priority", body.inputPriority) ||
        !readBool(patch, "river_closed", body.riverClosed) ||
        !readFloat(patch, "waterfall_threshold_slope", body.waterfallThresholdSlope) ||
        !readFloat(patch, "waterfall_spray", body.waterfallSpray) ||
        !readFloat(patch, "river_sound_gain", body.riverSoundGain) ||
        !readInt(patch, "legacy_source_id", body.legacySourceId)) {
        return WaterError::fail("invalid_parameter", "body", "invalid body field");
    }
    if (patch.contains("river_points")) {
        const WaterError e = parseRiverPoints(patch["river_points"], body.riverPoints);
        if (!e.ok) return e;
    }
    if (patch.contains("waves")) {
        const WaterError e = applyWavesPatch(patch["waves"], body.waves);
        if (!e.ok) return e;
    }
    if (patch.contains("material")) {
        const WaterError e = applyMaterialPatch(patch["material"], body.material);
        if (!e.ok) return e;
    }
    if (patch.contains("foam")) {
        const WaterError e = applyFoamPatch(patch["foam"], body.foam);
        if (!e.ok) return e;
    }
    if (patch.contains("underwater")) {
        const WaterError e = applyUnderwaterPatch(patch["underwater"], body.underwater);
        if (!e.ok) return e;
    }
    return WaterError::success();
}

WaterError WaterWorld::bodyFromJson(const json& j, WaterBody& out) {
    out = WaterBody{};
    const WaterError err = applyBodyPatch(out, j);
    if (!err.ok) {
        return err;
    }
    if (j.contains("id") && j["id"].is_number_unsigned()) {
        out.id = j["id"].get<uint64_t>();
    }
    if (j.contains("revision") && j["revision"].is_number_unsigned()) {
        out.revision = j["revision"].get<uint64_t>();
    }
    return WaterError::success();
}

json WaterWorld::serializeJson() const {
    json items = json::array();
    for (const auto& body : bodies_) {
        items.push_back(bodyToJson(body));
    }
    return {
        {"version", kWaterFileVersion},
        {"time_mode", waterTimeModeToString(timeMode_)},
        {"time_seconds", timeSeconds_},
        {"layout_version", layoutVersion_},
        {"cascade", {
            {"slice_count", cascadeConfig_.sliceCount},
            {"base_scale_meters", cascadeConfig_.baseScaleMeters},
            {"resolution", cascadeConfig_.resolution},
            {"quality_tier", waterQualityTierToString(cascadeConfig_.qualityTier)}
        }},
        {"bodies", std::move(items)}
    };
}

WaterError WaterWorld::deserializeJson(const json& root) {
    if (!root.is_object()) {
        return WaterError::fail("invalid_parameter", "root", "expected JSON object");
    }
    std::vector<WaterBody> loaded;
    uint64_t maxId = 0;

    if (root.contains("bodies")) {
        if (!root["bodies"].is_array()) {
            return WaterError::fail("invalid_parameter", "bodies", "expected array");
        }
        const int fileVersion = root.value("version", 4);
        for (const auto& rawItem : root["bodies"]) {
            json item = rawItem;
            if (fileVersion < 5) {
                convertPreVersion5Body(item);
            }
            // Version 6 removed waves.frequency_scale (never reached the GPU,
            // so dropping it changes nothing a scene showed).
            if (fileVersion < 6 && item.contains("waves") && item["waves"].is_object()) {
                item["waves"].erase("frequency_scale");
            }
            WaterBody body;
            const WaterError err = bodyFromJson(item, body);
            if (!err.ok) {
                return err;
            }
            if (body.kind == WaterBodyKind::River) {
                recomputeRiverBounds(body);
            }
            const WaterError valid = validateBody(body);
            if (!valid.ok) {
                return valid;
            }
            if (body.id == 0) {
                body.id = maxId + 1;
            }
            maxId = (std::max)(maxId, body.id);
            loaded.push_back(std::move(body));
        }
    }

    if (root.contains("time_mode") && root["time_mode"].is_string()) {
        WaterTimeMode mode = timeMode_;
        if (parseWaterTimeMode(root["time_mode"].get<std::string>(), mode)) {
            timeMode_ = mode;
        }
    }
    if (root.contains("time_seconds") && root["time_seconds"].is_number()) {
        const double t = root["time_seconds"].get<double>();
        if (std::isfinite(t)) {
            timeSeconds_ = t;
        }
    }
    if (root.contains("cascade") && root["cascade"].is_object()) {
        const auto& c = root["cascade"];
        WaterCascadeConfig cfg = cascadeConfig_;
        readInt(c, "slice_count", cfg.sliceCount);
        readFloat(c, "base_scale_meters", cfg.baseScaleMeters);
        readInt(c, "resolution", cfg.resolution);
        if (c.contains("quality_tier") && c["quality_tier"].is_string()) {
            parseWaterQualityTier(c["quality_tier"].get<std::string>(), cfg.qualityTier);
        }
        (void)setCascadeConfig(cfg);
    }

    bodies_ = std::move(loaded);
    nextId_ = maxId + 1;
    bumpLayoutVersion();
    return WaterError::success();
}

size_t WaterWorld::importLegacyWaterJson(const json& legacyWaterArray) {
    if (!legacyWaterArray.is_array()) {
        return 0;
    }
    size_t imported = 0;
    for (const auto& item : legacyWaterArray) {
        if (!item.is_object()) {
            continue;
        }
        const int legacyId = item.value("id", -1);
        const bool alreadyExists = std::any_of(
            bodies_.begin(), bodies_.end(),
            [legacyId](const WaterBody& b) {
                return legacyId >= 0 && b.legacySourceId == legacyId &&
                       b.kind != WaterBodyKind::River;
            });
        if (alreadyExists) {
            continue;
        }
        WaterBody body;
        body.name = item.value("name", std::string("LegacyWater"));
        body.legacySourceId = legacyId;
        const int legacyType = item.value("type", 0);
        if (legacyType == 3) {
            body.kind = WaterBodyKind::Lake;
            applyWaterPreset(WaterPreset::Lake, body);
        } else if (legacyType == 1) {
            continue; // Rivers are imported via importLegacyRiversJson.
        } else {
            body.kind = WaterBodyKind::Ocean;
            applyWaterPreset(WaterPreset::CalmOcean, body);
        }
        if (item.contains("params") && item["params"].is_object()) {
            const auto& p = item["params"];
            readFloat(p, "fft_wind_speed", body.waves.windSpeedMps);
            readFloat(p, "fft_wind_direction", body.waves.windDirectionRad);
            readBool(p, "inherit_atmosphere", body.waves.inheritAtmosphere);
            readFloat(p, "depth_max", body.material.depthMax);
            readFloat(p, "clarity", body.material.clarity);
            readFloat(p, "roughness", body.material.roughness);
            readFloat(p, "ior", body.material.ior);
            readFloat(p, "foam_level", body.foam.amount);
            readFloat(p, "shore_foam_distance", body.foam.shoreDistance);
            readFloat(p, "shore_foam_intensity", body.foam.shoreIntensity);
        }
        uint64_t newId = 0;
        if (createBody(body, newId).ok) {
            ++imported;
        }
    }
    return imported;
}

size_t WaterWorld::importLegacyRiversJson(const json& legacyRiversObject) {
    if (!legacyRiversObject.is_object() || !legacyRiversObject.contains("items") ||
        !legacyRiversObject["items"].is_array()) {
        return 0;
    }
    size_t imported = 0;
    for (const auto& item : legacyRiversObject["items"]) {
        if (!item.is_object()) {
            continue;
        }
        const int legacyId = item.value("id", -1);
        const bool alreadyExists = std::any_of(
            bodies_.begin(), bodies_.end(),
            [legacyId](const WaterBody& b) {
                return legacyId >= 0 && b.legacySourceId == legacyId &&
                       b.kind == WaterBodyKind::River;
            });
        if (alreadyExists) {
            continue;
        }
        WaterBody body;
        body.name = item.value("name", std::string("LegacyRiver"));
        body.kind = WaterBodyKind::River;
        body.legacySourceId = legacyId;
        body.riverClosed = item.value("isClosed", false);
        applyWaterPreset(WaterPreset::River, body);
        if (item.contains("controlPoints") && item["controlPoints"].is_array()) {
            for (const auto& pj : item["controlPoints"]) {
                if (!pj.is_object()) continue;
                WaterRiverPoint pt;
                readVec3(pj, "position", pt.position);
                readVec3(pj, "tangentIn", pt.tangentIn);
                readVec3(pj, "tangentOut", pt.tangentOut);
                pt.width = (std::max)(pj.value("width", 4.0f), 0.1f);
                pt.depth = (std::max)(pj.value("depth", 1.0f), 0.0f);
                pt.discharge = pj.value("discharge", 0.0f);
                pt.flowSpeed = pj.value("flowSpeed", 1.5f);
                pt.froude = pj.value("froude", 0.2f);
                pt.foamPotential = pj.value("foamPotential", 0.0f);
                pt.autoTangent = pj.value("autoTangent", true);
                body.riverPoints.push_back(pt);
            }
        }
        if (body.riverPoints.size() >= 2) {
            uint64_t newId = 0;
            if (createBody(body, newId).ok) {
                ++imported;
            }
        }
    }
    return imported;
}

} // namespace Water
