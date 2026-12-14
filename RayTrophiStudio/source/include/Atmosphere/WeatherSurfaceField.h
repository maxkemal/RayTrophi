#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include "json.hpp"

class World;
class HittableList;

namespace atmosphere::surface {

// Four header words followed by three aligned world grids. Each cell is
// RGBA8 (film, water, snow, dust) and a float ground height in metres.
struct Packet {
    static constexpr unsigned cells = 64 * 64 + 40 * 40 + 32 * 32;
    static constexpr unsigned patch = 4 + cells * 2;
    // Terrain material, world-to-UV rows and grid origin, then 4 nibbles per cell.
    static constexpr unsigned tracks = patch + 12;
    static constexpr unsigned trail = tracks + 64 * 64 / 2;
    // 32 x 32 pairs of byte indices, then 96 three-word contacts.
    std::array<std::uint32_t, trail + 512 + 96 * 3> words{};
};
static_assert(sizeof(Packet) < 65536, "One Vulkan inline buffer update");

// Game thread owns the simulation. Render devices consume immutable snapshots.
struct ContactWeather {
    bool covered = false;
    float wetness = 0.f;
    float water_mm = 0.f;
    float snow_depth_m = 0.f;
    float relief = 0.f;
};

ContactWeather sampleContact(float x, float y, float z);
void reset();
void step(const World& world, float x, float z, float dt, bool automatic, bool reduced,
          const HittableList& scene);
void footsteps(float x, float y, float z);
std::shared_ptr<const Packet> snapshot();
nlohmann::json status();
nlohmann::json command(const std::string& operation, const nlohmann::json& config);

} // namespace atmosphere::surface
