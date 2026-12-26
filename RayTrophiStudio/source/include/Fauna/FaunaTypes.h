#pragma once

#include "LiveWorld/EntityKey.h"
#include "LiveWorld/Environment.h"
#include "Vec3.h"

#include <cstdint>
#include <span>
#include <string>

// Shared words of the fauna system. Contract of docs/dev/LIVING_WORLD_WORK_PACKAGES.md;
// owner: Claude. Metres, seconds, radians, Y up.
namespace Fauna {

enum class AttractorKind : uint8_t { Flower = 0, Light, Shore, Shrub, Canopy, Carrion, Count };

constexpr uint32_t kindBit(AttractorKind kind) { return 1u << static_cast<uint32_t>(kind); }

// A place that draws living things. Plants, lights, water or a script publish the same list;
// a new publisher needs no change in the behaviour code.
struct Attractor {
    LiveWorld::EntityKey key;      // reservations follow the key, not the index
    Vec3 at{0.0f, 0.0f, 0.0f};     // where feet touch
    Vec3 up{0.0f, 1.0f, 0.0f};     // unit
    float radius = 0.05f;          // landing area
    float strength = 1.0f;         // 0..1
    uint16_t capacity = 1;         // 0 = draws, but nobody lands
    AttractorKind kind = AttractorKind::Flower;
    bool active = true;            // false when closed (season, night, picked)
};

struct Threat {
    Vec3 at{0.0f, 0.0f, 0.0f};
    Vec3 velocity{0.0f, 0.0f, 0.0f};
    float radius = 0.4f; // body; the flight distance of the species is added to it
    bool audible = false;
};

// Optional per-species habitat spawn filter. Null `allows` means everywhere is allowed.
struct SpawnFilter {
    bool (*allows)(const char* speciesId, float x, float z, void* user) = nullptr;
    void* user = nullptr;
    uint64_t revision = 0;
};

// Centre of the living ring: a player, a film camera or an observer. It is not a threat.
struct Viewer {
    Vec3 at{0.0f, 0.0f, 0.0f};
    float ring_m = 25.0f;
    uint32_t max_individuals = 200;
};

enum class InsectActivity : uint8_t { Flight, Idle, Rest, Feeding, Startled };

struct Pose {
    LiveWorld::EntityKey key;
    Vec3 at{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f, pitch = 0.0f, roll = 0.0f; // yaw 0 faces +Z
    float scale = 1.0f;       // 0..1 fade while entering or leaving, times the individual size
    float wing_phase = 0.0f;  // [0, 2pi)
    float wing_stroke = 0.0f; // half angle; 0 = wings still
    float wing_rest = 0.0f;   // angle the stroke swings around
    float glow = 0.0f;        // 0..1
    uint16_t species = 0;     // index into InsectWorld::species()
    InsectActivity activity = InsectActivity::Flight;
    Vec3 surfaceUp{0, 1, 0};
};

enum class EventKind : uint8_t { Landed = 0, TookOff, Startled, Hid };

struct Event {
    LiveWorld::EntityKey key;
    Vec3 at{0.0f, 0.0f, 0.0f};
    double seconds = 0.0;
    uint16_t species = 0;
    EventKind kind = EventKind::Landed;
};

// Colour and shape of a species, read from its file by the core so that nobody parses the file
// twice. Lengths are those of an individual with Pose::scale 1.
struct Look {
    Vec3 body_color{0.1f, 0.1f, 0.1f}; // linear RGB, also below
    Vec3 wing_color{0.8f, 0.8f, 0.8f};
    Vec3 wing_edge_color{0.1f, 0.1f, 0.1f};
    Vec3 glow_color{0.0f, 0.0f, 0.0f}; // times Pose::glow; black = never glows
    float body_length_m = 0.02f, body_width_m = 0.004f;
    float wing_length_m = 0.03f, wing_width_m = 0.02f; // one wing, root to tip
    uint8_t wing_pairs = 1;                            // 0..2
};

// Why a species is absent (total == 0). The smallest factor names the reason; on a tie the
// first in this order. Present whenever total > 0.
enum class Reason : uint8_t {
    Present = 0, Disabled, Hour, Season, Temperature, Rain, Wind, Attractor, Water, Density, Budget
};

struct Suitability {
    uint16_t species = 0;
    float total = 0.0f; // 0..1
    float hour = 1.0f, season = 1.0f, temperature = 1.0f, rain = 1.0f, wind = 1.0f;
    float attractor = 1.0f, water = 1.0f;
    uint32_t unknown_channels = 0;   // LiveWorld::Channel bits; their factor stayed 1
    uint32_t unknown_attractors = 0; // kindBit() of wanted kinds nobody publishes; factor stayed 1
    Reason reason = Reason::Present;
};

} // namespace Fauna
