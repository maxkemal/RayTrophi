#pragma once

#include "Fauna/FaunaTypes.h"
#include "LiveWorld/Environment.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Engine-independent fish school core (Living World package F1).
// Stays strictly inside the water volume, above the bed, deterministic at 30/120 FPS.
namespace Fauna {

enum class FishState : uint8_t { School = 0, Flee, Rest, Count };

struct FishLook {
    Vec3 body_color{0.45f, 0.50f, 0.42f};
    Vec3 belly_color{0.78f, 0.80f, 0.76f};
    Vec3 fin_color{0.35f, 0.32f, 0.28f};
    float length_m = 0.28f;
    float height_m = 0.08f;
    float width_m = 0.04f;
};

struct ModelSpec;
struct FishSpeciesInfo {
    std::string id;
    std::string name;
    bool enabled = true;
    FishLook look;
    std::shared_ptr<const ModelSpec> modelSpec;
};

struct FishSettings {
    bool enabled = false;
    uint64_t seed = 1;
    float density = 1.0f;
    uint32_t max_fish = 2000;
};

struct WaterSample {
    bool in_water = false;
    float surface_y = 0.0f;
    float bed_y = 0.0f;
    Vec3 current_mps{0.0f, 0.0f, 0.0f};
};

// Virtual point-query interface for real lakes/rivers/oceans (Living World F2).
class WaterQuery {
  public:
    virtual ~WaterQuery() = default;
    virtual WaterSample sample(float x, float z) const = 0;
};

struct WaterVolume {
    Vec3 center{0.0f, 0.0f, 0.0f};
    Vec3 half_extent{25.0f, 4.0f, 25.0f};
    float surface_y = 2.0f;
    float bed_y = -2.0f;
    Vec3 current_mps{0.0f, 0.0f, 0.0f};
};

struct FishInput {
    LiveWorld::ClockSample clock;
    WaterVolume volume;
    std::span<const WaterVolume> volumes; // optional multi-volume override
    const WaterQuery* water = nullptr;    // optional real-water point query
    std::span<const Threat> threats;
    // The volumes followed the viewer: schools still in water stay, the others find a new
    // place, away from `viewer` where there is room.
    bool relocate = false;
    Vec3 viewer{0.0f, 0.0f, 0.0f};
    SpawnFilter spawnFilter;
};

struct FishPose {
    LiveWorld::EntityKey key;
    uint64_t school = 0;
    Vec3 at{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;
    float pitch = 0.0f;
    float tail_phase = 0.0f;
    float speed_mps = 0.0f;
    uint16_t species = 0;
    FishState state = FishState::School;
};

struct FishStats {
    uint32_t total = 0;
    uint32_t schooling = 0;
    uint32_t fleeing = 0;
    uint32_t resting = 0;
    uint32_t steps = 0;
};

class FishWorld {
  public:
    virtual ~FishWorld() = default;

    virtual bool setSpecies(const std::string& json_text, std::string& error) = 0;
    virtual std::vector<FishSpeciesInfo> species() const = 0;
    virtual void configure(const FishSettings& settings) = 0;
    virtual FishSettings settings() const = 0;

    virtual void advance(const FishInput& input) = 0;
    virtual std::span<const FishPose> poses() const = 0;
    virtual FishStats stats() const = 0;

    // Persistence (Living World F2, B1c pattern).
    virtual std::string settingsJson() const { return "{}"; }
    virtual bool applySettingsJson(const std::string& json_text, std::string& error) {
        (void)json_text;
        error = "not implemented";
        return false;
    }
    virtual std::vector<uint8_t> saveState() const { return {}; }
    virtual bool loadState(std::span<const uint8_t> state) {
        (void)state;
        return false;
    }
};

std::unique_ptr<FishWorld> makeFishWorld();

} // namespace Fauna
