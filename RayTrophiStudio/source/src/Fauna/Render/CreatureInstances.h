#pragma once

#include "Vec3.h"

#include <cstdint>
#include <span>

// What one creature looks like this frame, before anybody culls or draws it. The raster pass
// (InsectRender.cpp) and the ray traced scene (VulkanBackend_FaunaRt.cpp) read the same list.
// Main thread only.
namespace Fauna::Render {

inline constexpr uint32_t kMaxBeastLooks = 32;

struct GpuBeast { // mirrors the inputs of shaders/fauna_shape.glsl
    float place[4], gait[4], up[4], mood[4];
};
static_assert(sizeof(GpuBeast) == 64);

struct GpuBeastLook {
    float coat[4], belly[4], legs[4], parts[4], more[4];
};
static_assert(sizeof(GpuBeastLook) == 80);

enum class CreatureKind : uint8_t { Animal, Bird, Fish, Insect };

struct CreatureInstance {
    GpuBeast body;
    Vec3 at;
    uint64_t id = 0;      // the same creature has the same id in every frame
    float size_m = 0.0f;  // what its detail level is chosen by
    float reach_m = 0.0f; // nothing of it is farther from `at`
    CreatureKind kind = CreatureKind::Animal;
    uint32_t modelPose = UINT32_MAX; // index into the current pose span, only for authored assets
};

// Detail levels: rings and sides of each tube.
struct CreatureDetail {
    uint32_t rings, sides;
};
inline constexpr uint32_t kCreatureLevels = 3;
inline constexpr CreatureDetail kCreatureDetails[kCreatureLevels] = {{7, 12}, {5, 7}, {3, 5}};
constexpr uint32_t creatureTubes(CreatureKind kind) { return kind == CreatureKind::Animal ? 28u : 6u; }
constexpr uint32_t creatureVertices(CreatureKind kind, uint32_t level) {
    return kCreatureDetails[level].rings * kCreatureDetails[level].sides * 6u * creatureTubes(kind);
}
// By the size in pixels.
uint32_t creatureLevel(CreatureKind kind, float pixels);

// Every living animal, bird and fish. Eases the postures; valid until the next call.
std::span<const CreatureInstance> creatureInstances();
// The looks GpuBeast::up[3] of an animal indexes. Returns how many of `out` were filled.
uint32_t creatureLooks(GpuBeastLook (&out)[kMaxBeastLooks]);
// Changes when a creature moved. Poses change only with the world clock, so equal means a still
// picture, unless a posture is still easing. 0 = no creature. Costs a hash over the poses.
uint64_t creatureMark();
bool creaturesEasing();

} // namespace Fauna::Render
