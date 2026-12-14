#pragma once
/*
* RtApiWorld.h - rtapi facade, world/environment, atmosphere, climate, aerial perspective, thermal ambient and post-processing.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// World / environment (Faz 5.1c). Narrow surface: background color plus the
// Nishita sky's sun. Elevation/azimuth setters recompute the sun direction.
// Clouds/fog/weather are intentionally out of scope for now. Not undoable;
// each setter marks the world dirty, resets accumulation, and requests a render.
// ---------------------------------------------------------------------------
struct WorldState {
    std::string mode;                  // "solid" | "hdri" | "nishita"
    Vec3 background_color;             // only visible in "solid" mode
    float sun_elevation = 15.0f;       // degrees
    float sun_azimuth = 0.0f;          // degrees
    float sun_intensity = 1.0f;
    float atmosphere_intensity = 10.0f;
    float sun_size = 0.545f;           // degrees
};

Result getWorld(WorldState& out);
// Sky model: "solid" (background_color), "hdri" (environment map), "nishita"
// (procedural Raytrophi spectral sky). background_color only shows in "solid".
Result setWorldMode(const std::string& mode);
Result setWorldBackgroundColor(const Vec3& color);
Result setWorldSunElevation(float degrees);
Result setWorldSunAzimuth(float degrees);
Result setWorldSunIntensity(float intensity);
Result setWorldAtmosphereIntensity(float intensity);
Result setWorldSunSize(float degrees);
// ---------------------------------------------------------------------------
// Physical atmosphere (Nishita) — the parameters the SkyView/transmittance LUT
// is BAKED FROM. Until now only sun angle + the two intensities were
// scriptable, so the whole "Physical Sky" block (air/dust/ozone, humidity,
// temperature, scale heights, planet geometry) could be exercised ONLY by
// dragging a slider. That is exactly the class of surface this repo treats as
// untestable — and it is where the interactive LUT rebuild cost lives, so a
// regression there had no automatable probe.
//
// ★ Every field optional (partial update, same shape as updateFluidDomain):
//   a nullptr leaves the value untouched. Any field that differs from the
//   current value dirties the atmosphere LUT — that is the cost this surface
//   exists to measure.
// ---------------------------------------------------------------------------
struct WorldAtmosphereInfo {
    float air_density = 1.0f;             // Rayleigh multiplier
    float dust_density = 1.0f;            // Mie/aerosol multiplier
    float ozone_density = 1.0f;
    float ozone_absorption_scale = 1.0f;  // "blue hour" strength
    // humidity/temperature moved to WorldClimateInfo (they are climate, the
    // sky only reads them).
    float altitude = 0.0f;                // camera height, metres
    float mie_anisotropy = 0.8f;          // g
    float planet_radius = 6360000.0f;     // metres
    float atmosphere_height = 60000.0f;   // metres
    Vec3  rayleigh_scattering;            // per-channel coefficients
    Vec3  mie_scattering;
    float rayleigh_density = 8000.0f;     // Rayleigh SCALE HEIGHT, metres
    float mie_density = 1200.0f;          // Mie SCALE HEIGHT, metres
};

struct WorldAtmosphereUpdate {
    const float* air_density = nullptr;
    const float* dust_density = nullptr;
    const float* ozone_density = nullptr;
    const float* ozone_absorption_scale = nullptr;
    const float* altitude = nullptr;
    const float* mie_anisotropy = nullptr;
    const float* planet_radius = nullptr;
    const float* atmosphere_height = nullptr;
    const Vec3*  rayleigh_scattering = nullptr;
    const Vec3*  mie_scattering = nullptr;
    const float* rayleigh_density = nullptr;
    const float* mie_density = nullptr;
};

Result getWorldAtmosphere(WorldAtmosphereInfo& out);
Result updateWorldAtmosphere(const WorldAtmosphereUpdate& update);
// ---------------------------------------------------------------------------
// Climate (docs/dev/ATMOSPHERE_SYSTEM.md §2-3). The world's single owner of
// ambient temperature, humidity, pressure and wind; renderers read a packet
// mirrored from it, and physics will read it through sampleWorldClimate.
//
// ★ Units are in the names. Temperature is KELVIN here (the old sky field was
//   Celsius); the rename is deliberate so an old caller fails loudly.
// ★ Invalid input is REJECTED, never clamped: a clamped value is a panel that
//   shows one number while the renderer uses another.
// ---------------------------------------------------------------------------
struct WorldClimateInfo {
    float surface_temperature_k = 288.15f;
    float lapse_rate_k_per_m = 0.0065f;       // ISA 0.0065; negative = inversion
    float surface_relative_humidity = 0.1f;   // 0..1
    float surface_pressure_pa = 101325.0f;
    Vec3  wind_direction;                     // horizontal unit vector (toward)
    float wind_speed_mps = 0.0f;
    float instability = 0.0f;              // 0 stable .. 1 violently unstable
    // Read back from the RENDER PACKET, not from the climate: proves the value
    // reached the sky LUT input (hygroscopic Mie scale; 1.0 = dry aerosol).
    float applied_mie_humidity_scale = 1.0f;
    float applied_temperature_c = 15.0f;
};

struct WorldClimateUpdate {
    const float* surface_temperature_k = nullptr;
    const float* lapse_rate_k_per_m = nullptr;
    const float* surface_relative_humidity = nullptr;
    const float* surface_pressure_pa = nullptr;
    const Vec3*  wind_direction = nullptr;    // any horizontal vector; normalized
    const float* wind_speed_mps = nullptr;
    const float* instability = nullptr;
};

struct ClimateSampleInfo {
    float altitude_m = 0.0f;                  // scene Y + sky altitude offset
    float temperature_k = 288.15f;
    float relative_humidity = 0.1f;
    float pressure_pa = 101325.0f;
    float air_density_kg_m3 = 1.225f;
    Vec3  wind_mps;
};

Result getWorldClimate(WorldClimateInfo& out);
Result updateWorldClimate(const WorldClimateUpdate& update);
// scene_pos in scene metres. Pure read; does not dirty anything.
Result sampleWorldClimate(const Vec3& scene_pos, ClimateSampleInfo& out);
// ---------------------------------------------------------------------------
// Aerial perspective + height fog (docs/dev/ATMOSPHERE_SYSTEM.md Faz 1b).
// One medium integrated into the aerial froxel by both Vulkan backends. The air
// part has no knobs of its own -- its amount is the atmosphere's (air/dust
// density, climate humidity); only the on/off toggle lives here. The fog is a
// height layer: sigma(y) = fog_density * exp(-fog_falloff * max(y - fog_height, 0)).
// ---------------------------------------------------------------------------
struct WorldAerialInfo {
    bool  aerial_perspective = true;   // air scattering toward the camera
    bool  fog_enabled = false;
    float fog_density = 0.0001f;       // extinction 1/m at and below fog_height
    float fog_height = 500.0f;         // scene Y, metres
    float fog_falloff = 0.003f;        // 1/m above fog_height
    float fog_distance = 10000.0f;     // metres from the camera
    Vec3  fog_albedo;                  // 0..1 per channel
    float fog_anisotropy = 0.6f;       // Henyey-Greenstein g, -0.95..0.95
};

struct WorldAerialUpdate {
    const bool*  aerial_perspective = nullptr;
    const bool*  fog_enabled = nullptr;
    const float* fog_density = nullptr;
    const float* fog_height = nullptr;
    const float* fog_falloff = nullptr;
    const float* fog_distance = nullptr;
    const Vec3*  fog_albedo = nullptr;
    const float* fog_anisotropy = nullptr;
};

Result getWorldAerial(WorldAerialInfo& out);
// Rejects out-of-range values (no clamping): a clamped value is a script that
// "worked" and set something else.
Result updateWorldAerial(const WorldAerialUpdate& update);

// Per Vulkan device (render = Vulkan RT, viewport = RayFusion): is the froxel
// there, is this device reading it, how many times was it rebuilt. The
// dispatch counter is the proof the froxel follows the camera and the medium
// -- and ONLY them: a counter that climbs while nothing moves is a rebuild
// every frame.
struct AtmosphereStatsRow {
    std::string role;                  // "render" | "viewport"
    bool     is_vulkan = false;
    bool     lut_ready = false;        // this device's transmittance/sky-view LUTs
    bool     froxel_available = false; // pipeline + atlas exist
    bool     froxel_active = false;    // last frame read the froxel
    uint64_t froxel_dispatches = 0;
};
struct AtmosphereStatsInfo {
    std::vector<AtmosphereStatsRow> backends;
};
AtmosphereStatsInfo atmosphereStats();
// ---------------------------------------------------------------------------
// World thermal ambient (docs/dev/SIMULATION_NODE_OBJECT_MODEL.md section 7
// item 1). Distinct from WorldState above: that one is the render sky, this
// is the ambient condition every uncoupled substance relaxes toward. Mirrors
// WorldThermalState (MaterialStateField.h) field for field so a script sees
// exactly what the solver reads -- this is the first scripting surface it has
// ever had.
// ---------------------------------------------------------------------------
struct WorldThermalInfo {
    float ambient_kelvin = 293.0f;            // the LOCAL value (used when not inheriting)
    // Faz 2. inherit_atmosphere: the ambient follows world.set_climate. The
    // solvers read effective_ambient_kelvin; `ambient_source` names where it
    // came from ("atmosphere" | "local") so a script never has to re-derive it.
    bool  inherit_atmosphere = false;
    float effective_ambient_kelvin = 293.0f;
    std::string ambient_source = "local";
    // Calibration zero: normalized 0 == this many Kelvin. Separate from the
    // ambient so a keyed climate cannot re-interpret stored temperatures.
    float reference_kelvin = 293.0f;
    float drying_scale = 1.0f;                // (1 - RH) when inheriting, else 1
    float kelvin_per_unit = 350.0f;
    float convection_coefficient = 1.0f;
    float oxygen_availability = 1.0f;
};
Result getWorldThermal(WorldThermalInfo& out);
// Every field optional: nullptr leaves it unchanged. Same partial-update
// shape as updateFluidDomain, so a caller (or a World node's opt-in fields)
// can touch one field without first reading the other three.
Result setWorldThermal(const float* ambient_kelvin = nullptr,
                       const float* kelvin_per_unit = nullptr,
                       const float* convection_coefficient = nullptr,
                       const float* oxygen_availability = nullptr,
                       const bool* inherit_atmosphere = nullptr,
                       const float* reference_kelvin = nullptr);
// ---------------------------------------------------------------------------
// Post-processing (Faz 5.1d). Exposure, tonemapping, color adjustment,
// vignette, and stylize settings. CRITICAL RULE: Post-processing changes
// MUST NEVER call resetAccumulation (accumulation is preserved).
// ---------------------------------------------------------------------------
struct PostState {
    float exposure = 1.0f;
    float gamma = 2.2f;
    float saturation = 1.0f;
    float color_temperature = 6500.0f;
    std::string tone_mapping = "agx";  // "agx" | "aces" | "uncharted" | "filmic" | "none"
    bool vignette_enabled = true;
    float vignette_strength = 0.0f;
    bool stylize_enabled = false;
    float stylize_strength = 0.75f;
};

Result getPost(PostState& out);
Result setPostExposure(float exposure);
Result setPostGamma(float gamma);
Result setPostSaturation(float saturation);
Result setPostColorTemperature(float temp_k);
Result setPostToneMapping(const std::string& type);
Result setPostVignetteEnabled(bool enabled);
Result setPostVignetteStrength(float strength);
Result setPostStylizeEnabled(bool enabled);
Result setPostStylizeStrength(float strength);

} // namespace rtapi
