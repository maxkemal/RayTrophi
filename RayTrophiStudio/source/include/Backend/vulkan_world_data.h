/*
 * File: vulkan_world_data.h
 * Description: Extended Vulkan World Data structure - mirrors CPU WorldData for full Nishita Sky Model
 * 
 * This header provides an enhanced GPU-compatible world data structure that supports:
 * - Complete Nishita Atmosphere Sky Model
 * - Atmosphere LUT (Look-Up Table) references
 * - Fog and God Rays
 * - Anisotropic material properties
 * 
 * Size: ~256 bytes (suitable for SSBO)
 */

#pragma once
#include <cstdint>
#include "Backend/NightSkyGPU.h"

namespace VulkanRT {

/**
 * @struct VkWorldDataExtended
 * @brief GPU-friendly world data structure supporting full Nishita Sky Model
 * 
 * This structure mirrors the CPU WorldData class and provides all necessary
 * parameters for advanced atmospheric rendering on Vulkan backend.
 * 
 * Memory layout optimized for cache-friendly access (aligned to 16-byte boundary).
 */
struct VkWorldDataExtended {
    // ═══════════════════════════════════════════════════════════════════════════════
    // CORE MODE & SUN TINT (32 bytes) - Cache Line 0
    // ═══════════════════════════════════════════════════════════════════════════════
    float sunDir[3];        // Sun direction vector (normalized)
    int   mode;             // WorldMode: 0=Color, 1=HDRI, 2=Nishita
    
    float sunColor[3];      // Sun tint color (RGB)
    float sunIntensity;     // Sun brightness multiplier
    
    // ═══════════════════════════════════════════════════════════════════════════════
    // NISHITA SUN PARAMETERS (48 bytes) - Cache Line 1-2
    // ═══════════════════════════════════════════════════════════════════════════════
    float sunSize;          // Sun disc angular size (degrees, default ~0.545)
    float mieAnisotropy;    // Mie scattering g-factor (0.0-0.99, default 0.8)
    float rayleighDensity;  // Rayleigh scale height (meters)
    float mieDensity;       // Mie scale height (meters)
    
    float humidity;         // 0.0 (Dry) to 1.0 (Humid)
    float temperature;      // Celsius (-50 to +50)
    float ozoneAbsorptionScale; // Blue hour intensity (0.0-10.0)
    float atmosphereIntensity; // Atmospheric scattering brightness (independent of sun)
    
    // ═══════════════════════════════════════════════════════════════════════════════
    // ATMOSPHERE DENSITY PARAMETERS (32 bytes) - Cache Line 2-3
    // ═══════════════════════════════════════════════════════════════════════════════
    float airDensity;       // Rayleigh scattering multiplier (0.0-1.0+)
    float dustDensity;      // Mie/aerosol multiplier (0.0-1.0+)
    float ozoneDensity;     // Ozone density multiplier (affects saturation)
    float altitude;         // Camera altitude above sea level (meters)
    
    float planetRadius;     // Earth radius (meters, ~6371000)
    float atmosphereHeight; // Atmosphere thickness (meters, ~100000)
    int   multiScatterEnabled;  // 1 = apply analytic 2nd/3rd-order scatter (matches CPU AtmosphereAdvanced::multi_scatter_enabled)
    float multiScatterFactor;   // Strength multiplier for multi-scatter (matches AtmosphereAdvanced::multi_scatter_factor)
    
    
    // ═══════════════════════════════════════════════════════════════════════════════
    // FOG PARAMETERS (40 bytes) - Cache Line 7
    // ═══════════════════════════════════════════════════════════════════════════════
    int   fogEnabled;       // 1 = enable fog
    float fogDensity;       // Base density (0.0-0.1)
    float fogHeight;        // Falloff height (meters)
    float fogFalloff;       // Exponential falloff (0.001-0.01)
    
    float fogDistance;      // Max fog distance (meters)
    float fogAnisotropy;    // Height fog Henyey-Greenstein g (NishitaSkyParams::fog_anisotropy)
    float fogAlbedo[3];     // Height fog single-scattering albedo (RGB)
    float _pad4;            // 1 = night block below is valid (shaders of an older exe read 0)
    
    // ═══════════════════════════════════════════════════════════════════════════════
    // VOLUMETRIC GOD RAYS (16 bytes)
    // ═══════════════════════════════════════════════════════════════════════════════
    int   godRaysEnabled;   // 1 = enable god rays
    float godRaysIntensity; // Brightness (0.0-2.0)
    float godRaysDensity;   // Density/thickness
    int   godRaysSamples;   // Quality steps (8-32)
    
    // ═══════════════════════════════════════════════════════════════════════════════
    // AERIAL FROXEL (16 bytes) -- raygen reads the froxel atlas in binding 8 slot 3
    // ═══════════════════════════════════════════════════════════════════════════════
    int   aerialFroxelReady;  // 1 = binding 8 slot 3 holds a froxel built for this frame's air/fog state
    // Gas march LOD, packed (docs/dev/RT_GAS_SECONDARY_MARCH.md §8; layout in
    // Backend::packVolumeMarchLod). Was _aerialPad0, an unused float, so every
    // shader copy keeps its offset. 0 = legacy full-quality march everywhere.
    uint32_t volumeMarchLod;
    // Device address of the RT volume light cache (docs/dev/VOLUME_LIGHT_CACHE.md),
    // split in two words: 0 = no cache. Were _aerialPad1/_aerialPad2 (unused
    // floats), so every shader copy keeps its layout; only the readers rename.
    uint32_t volumeLightCacheLo;
    uint32_t volumeLightCacheHi;

    // Surface-weather payload. Retired overlay padding now carries climate;
    // offsets/types stay fixed in every shader copy of this block.
    int   weatherEnabled;
    int   weatherType;
    float weatherIntensity;
    float weatherDensity;
    float weatherWindDirection[3];
    float weatherWindSpeed;
    float weatherPrecipitationScale;
    float _weatherPad0;       // climate sea-level temperature C
    float weatherSurfaceWetness;
    float weatherSurfaceAccumulation;
    float weatherSurfaceSettling;
    float weatherSurfaceHeight;
    int   _weatherPad1;       // climate lapse K/m, float bits (ABI preserved)
    int   weatherSurfaceResponseEnabled;
    
    // ═══════════════════════════════════════════════════════════════════════════════
    // ENVIRONMENT & LUT REFERENCES (32 bytes) - Cache Line 8
    // ═══════════════════════════════════════════════════════════════════════════════
    int   envTexSlot;       // Environment texture descriptor slot
    float envIntensity;     // Environment map intensity
    float envRotation;      // Rotation in radians
    int   _pad5;            // repurposed: nishitaLutReady (1 = Vulkan binding 8 LUT samplers valid)
    int   envOverlayEnabled;
    int   envOverlayBlendMode;
    float envOverlayIntensity;
    float envOverlayRotation; // Rotation in radians
    
    // LUT availability flags (0 or 1 for each, or actual descriptor handles in real impl)
    // Note: Using uint64_t for GPU texture object handles (matches CUDA)
    uint64_t transmittanceLUT;          // Transmittance LUT handle/flag
    uint64_t skyviewLUT;                // Sky view LUT handle/flag
    uint64_t multiScatterLUT;           // Multi-scatter LUT handle/flag
    uint64_t aerialPerspectiveLUT;     // Aerial perspective LUT handle/flag

    // NIGHT (80 bytes). Read by rt_sky.glsl only; the shorter shader copies of
    // this block end above.
    Backend::NightSkyGPU night;

    // DUST / GOD RAYS EXTRA (16 bytes). Read by raygen.rgen only.
    float dustHeightM;      // scene y: uniform below, exponential falloff above
    float dustFalloff;      // 1/m above dustHeightM
    float dustAnisotropy;   // Henyey-Greenstein g (-0.95..0.95)
    float shadowDistanceM;  // sun shadow cascade range (m), caps RT god ray march
};

// Compile-time validation
// static_assert(sizeof(VkWorldDataExtended) >= 256, "VkWorldDataExtended must be at least 256 bytes");
// Note: SSBO alignment is handled by Vulkan driver; size will be padded automatically if needed
static_assert(offsetof(VkWorldDataExtended, dustHeightM) ==
                  offsetof(VkWorldDataExtended, night) + sizeof(Backend::NightSkyGPU),
              "dustHeightM must immediately follow night");
static_assert(sizeof(VkWorldDataExtended) ==
                  offsetof(VkWorldDataExtended, dustHeightM) + 16,
              "dust/god-rays tail block must be exactly 16 bytes");

} // namespace VulkanRT
