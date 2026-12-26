#pragma once
#include "Fauna/InsectWorld.h"
#include "json.hpp"

class World;
namespace Vegetation { class ScatterAttractors; }

namespace Fauna {
// Main thread only. Consume before the next tick, project load or settings change.
// Both spans are empty when disabled. Pose::species indexes looks.
struct DrawFrame {
    std::span<const Pose> poses;
    std::span<const Look> looks;
    std::span<const SpeciesInfo> species;
};
DrawFrame drawFrame() noexcept;

struct HostInput {
    Vec3 viewer{0,0,0};
    const World* world = nullptr;
    Vegetation::ScatterAttractors* scatter = nullptr;
    bool flowering = true;
    double dayOrigin = 0, yearOrigin = 0;
    std::span<const Attractor> lights;
    uint64_t lightRevision = 0;
    bool lightsKnown = false;
    std::span<const Threat> threats;
    float moonLight = -1.0f; // see InsectInput::moon_light
    SpawnFilter spawnFilter;
};
bool faunaEnabled() noexcept;
void tickFauna(double dt, const HostInput& input);
void saveFauna(nlohmann::json& project);
bool loadFauna(const nlohmann::json& project, std::string& error);
} // namespace Fauna
