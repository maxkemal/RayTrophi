#pragma once
// Material preview shading cost profile (measurement only).
//
// Each bit removes one block of material_preview_frag.frag so its GPU time can
// be read as a main_pass delta in viewport.frame_timings. Two masks:
//   shaderOff - new blocks gated by spec constant 13 (RT_SPEC_PROFILE_OFF),
//               bit values mirror the shader's MP_PROF_* constants.
//   specOff   - forces existing scene-feature spec constants off
//               (VulkanViewportBackend::kMpSpec* bits: terrain, weather, ...).
// Both default to 0 = production shader. While a bit is set the image is
// knowingly wrong; the value is process-wide and NOT saved with the project.
// A change rebuilds the material pipeline on the next frame
// (VulkanViewportBackend::serviceMaterialPreviewFeatureSpec).

#include <cstdint>

namespace MaterialPreviewProfile {

constexpr uint32_t kNormalMap = 1u << 0;
constexpr uint32_t kTextures  = 1u << 1;
constexpr uint32_t kLightLoop = 1u << 2;
constexpr uint32_t kShadows   = 1u << 3;
constexpr uint32_t kAmbient   = 1u << 4;
constexpr uint32_t kShaderAll = kNormalMap | kTextures | kLightLoop | kShadows | kAmbient;

// Mirrors of VulkanViewportBackend::kMpSpec* (static_assert-ed in
// MaterialPreviewCoverage.cpp) so the API layer needs no Vulkan header.
constexpr uint32_t kSpecTerrain     = 1u << 0;
constexpr uint32_t kSpecGraph       = 1u << 1;
constexpr uint32_t kSpecWeather     = 1u << 2;
constexpr uint32_t kSpecExtLobes    = 1u << 4;
constexpr uint32_t kSpecRayFusionGi = 1u << 7;
constexpr uint32_t kSpecOptTex      = 1u << 8;
constexpr uint32_t kSpecClearcoat   = 1u << 9;

struct Block { const char* name; bool spec; uint32_t bit; };
// IPC/Python block names, in the order a measurement usually walks them.
inline constexpr Block kBlocks[] = {
    {"light_loop",   false, kLightLoop},
    {"shadows",      false, kShadows},
    {"ambient",      false, kAmbient},
    {"normal_map",   false, kNormalMap},
    {"textures",     false, kTextures},
    {"terrain",      true,  kSpecTerrain},
    {"weather",      true,  kSpecWeather},
    {"ext_lobes",    true,  kSpecExtLobes},
    {"opt_tex",      true,  kSpecOptTex},
    {"clearcoat",    true,  kSpecClearcoat},
    {"graph",        true,  kSpecGraph},
    {"rayfusion_gi", true,  kSpecRayFusionGi},
};

void set(uint32_t shaderOff, uint32_t specOff);
uint32_t shaderOff();
uint32_t specOff();
// Last profile a material pipeline was actually built with (shaderOff in the
// low 32 bits, specOff in the high 32). Starts at 0 = the production shader
// every pipeline is born with when no profile was requested.
uint64_t appliedKey();
void markApplied(uint64_t key);
inline uint64_t currentKey() {
    return (static_cast<uint64_t>(specOff()) << 32) | shaderOff();
}

} // namespace MaterialPreviewProfile
