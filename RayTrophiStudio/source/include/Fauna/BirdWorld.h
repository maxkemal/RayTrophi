#pragma once

#include "Fauna/FaunaTypes.h"
#include "LiveWorld/Environment.h"
#include "LiveWorld/Habitat.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Engine-independent bird flock core (Living World 5th queue, package B1).
// Mirrors the Record/Light split of AnimalWorld.h; Habitat is read-only.
namespace Fauna {

enum class BirdState : uint8_t {
    Perched = 0,
    Takeoff,
    FlockFlight,
    Glide,
    Landing,
    GroundFeed,
    Count
};

struct BirdLook {
    Vec3 body_color{0.25f, 0.20f, 0.16f};
    Vec3 wing_color{0.20f, 0.16f, 0.12f};
    Vec3 belly_color{0.55f, 0.48f, 0.40f};
    float body_length_m = 0.16f;
    float wingspan_m = 0.24f;
    float wing_width_m = 0.06f;
    float tail_length_m = 0.07f;
    float beak_length_m = 0.02f;
};

struct ModelSpec;
struct BirdSpeciesInfo {
    std::string id;
    std::string name;
    bool enabled = true;
    bool solitary = false;
    bool gliders = false;
    BirdLook look;
    std::shared_ptr<const ModelSpec> modelSpec;
};

struct BirdSettings {
    bool enabled = false;
    uint64_t seed = 1;
    float density = 1.0f;
    float active_radius_m = 250.0f;
    uint32_t max_birds = 2000;
};

struct BirdPerch {
    LiveWorld::EntityKey key;
    Vec3 at{0.0f, 5.0f, 0.0f};
    bool active = true;
    float radius_m = 0.0f;
    float thickness_m = 0.1f;
    float slope_deg = 0.0f;
    bool branch = true;
    float base_y = -1e6f;
};

struct BirdPrey {
    LiveWorld::EntityKey key;
    Vec3 at;
};

struct BirdInput {
    LiveWorld::ClockSample clock;
    Viewer viewer;
    const LiveWorld::Environment* environment = nullptr;
    const LiveWorld::Habitat* habitat = nullptr;
    std::span<const BirdPerch> perches;
    uint64_t perch_revision = 0; // rises when a perch was added, removed or moved (`active` may change freely)
    std::span<const Threat> threats;
    float moon_light = -1.0f; // < 0 unknown (no effect), 0 no moon, 1 full moon overhead
    SpawnFilter spawnFilter;
    std::span<const BirdPrey> prey;
    void (*strike)(const BirdPrey&, double seconds) = nullptr;
};

enum class BirdAction : uint8_t {
    Default, Alert, Escape, Rest, Touchdown, Preen, Ruffle, Dive, Strike, Mob, Thermal, Hover
};

struct BirdPose {
    LiveWorld::EntityKey key;
    uint64_t flock = 0;
    Vec3 at{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;
    float pitch = 0.0f;
    float roll = 0.0f;
    float wing_phase = 0.0f; // radians, zero at upper reversal
    float flap_power = 0.0f; // 0 glide, 1 full stroke
    float wing_fold = 1.0f;  // 0 extended, 1 against body
    float tail_fan = 0.0f;
    float legs_down = 1.0f;
    float head_yaw = 0.0f;   // body-relative radians
    float head_pitch = 0.0f;
    float speed_mps = 0.0f;
    uint16_t species = 0;
    BirdState state = BirdState::Perched;
    BirdAction action = BirdAction::Default;
};

struct BirdStats {
    uint32_t total = 0;
    uint32_t perched = 0;
    uint32_t flying = 0;
    uint32_t gliding = 0;
    uint32_t steps = 0;
};

class BirdWorld {
  public:
    virtual ~BirdWorld() = default;

    virtual bool setSpecies(const std::string& json_text, std::string& error) = 0;
    virtual std::vector<BirdSpeciesInfo> species() const = 0;
    virtual void configure(const BirdSettings& settings) = 0;
    virtual BirdSettings settings() const = 0;

    virtual void advance(const BirdInput& input) = 0;
    virtual std::span<const BirdPose> poses() const = 0;
    virtual BirdStats stats() const = 0;

    // Persistence (Living World B1c). On false nothing changed and `error` names the field.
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

std::unique_ptr<BirdWorld> makeBirdWorld();

} // namespace Fauna
