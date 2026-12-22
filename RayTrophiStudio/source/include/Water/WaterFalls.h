#pragma once

// W6b: what a waterfall adds to the river ribbon.
//
// The ribbon itself is the main sheet (it follows the ballistic line of
// RiverCurve). This file builds the torn outer curtain and the spray cards as
// one static mesh per river, the plunge that keeps the pool moving (sources
// for the dynamic wave field) and the list of places that make noise. All of
// it is read from RiverCurve::falls. CPU, no Vulkan, scene-free.
//
// ★ Nothing here is simulated: the curtain and every spray card are functions
//   of water time in the shader (water_fall.vert/.frag). A river without a
//   fall costs nothing.

#include "Water/WaterRiverCurve.h"

#include <cstdint>
#include <vector>

namespace Water {

class WaterWorld;
struct WaterWakeSource;

// 64 bytes, water_fall.vert. `kind` 0 = curtain, 1 = haze card, 2 = splash card.
struct alignas(16) WaterFallVertex {
    float posKind[4] = {};    // curtain: sheet point | card: launch point; w = kind
    float a[4] = {};          // curtain: unit fall direction, seconds since the lip
                              // card: launch velocity (m/s), life (s)
    float b[4] = {};          // curtain: outward unit normal, metres fallen
                              // card: corner x, corner y (-1..1), size (m), phase 0..1
    float c[4] = {};          // curtain: metres across, half width (m), unit discharge, strength
                              // card: pool height (m), spread across (m), across angle (rad), strength
};
static_assert(sizeof(WaterFallVertex) == 64, "water_fall.vert vertex layout");

struct WaterFallMeshData {
    std::vector<WaterFallVertex> vertices;
    // Curtain triangles first, then the cards, 6 indices each, shuffled over
    // the falls of the river: drawing a prefix thins them all evenly.
    std::vector<uint32_t> indices;
    uint32_t curtainIndices = 0;
    uint32_t sprayCards = 0;
};
WaterFallMeshData buildFallMesh(const RiverCurve& curve);

// Share of the cards a quality tier draws (Mobile / Game / Cinematic).
float fallSprayShare(WaterQualityTier tier);

// Appends the plunge sources of every fall near the camera at `waterTime`.
void appendPlungeSources(const WaterWorld& world, double waterTime, float cameraX, float cameraZ,
                         float reach, std::vector<WaterWakeSource>& out);

// One place where running water is heard. Loud falls, and per river the
// nearest stretch of rapid.
struct WaterSoundSource {
    uint64_t key = 0;            // stable between frames
    Vec3 position = Vec3(0.0f);
    float gain = 0.0f;           // 0..1 at minDistance
    float pitch = 1.0f;          // a big fall is deeper
    float minDistance = 2.0f;
    float maxDistance = 100.0f;
    bool fall = false;
};
inline constexpr size_t kWaterMaxSoundSources = 4;
// The loudest sources at the listener, at most kWaterMaxSoundSources.
std::vector<WaterSoundSource> collectWaterSounds(const WaterWorld& world, const Vec3& listener);

} // namespace Water
