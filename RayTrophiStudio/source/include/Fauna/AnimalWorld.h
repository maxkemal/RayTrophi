#pragma once

#include "Fauna/FaunaTypes.h"
#include "LiveWorld/ChangeLedger.h"
#include "LiveWorld/Habitat.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// The animal core as the engine sees it. The interface is Claude's; the implementation lives in
// src/Fauna/Animals (package H2, Antigravity). It knows no game, no scene and no renderer.
//
// An animal is a record that changes its shape with distance. The key, the place and the needs
// stay the same through every change:
//   Record  no picture; moves by coarse steps along its plan
//   Light   instanced drawing with baked animation
//   Full    a skinned character with collision
//
// Rules the implementation must keep:
//  - Light and Full step at floor(seconds * 10), records at floor(seconds / 5). Never summed
//    frame times: 30 and 120 calls per second give the same animals.
//  - The number of records costs almost nothing per call: only the due share of them is touched.
//  - A record is caught up on waking from its last step to now, in bounded work, and the place
//    does not jump: the Light animal starts exactly where the record is.
//  - Changing shape has a margin (15 % of the distance), so nobody flips at the border.
//  - advance() allocates nothing once warm, and never throws. No global state.
//  - The core changes nothing outside. What was eaten is reported in intakes(); the host applies it.
namespace Fauna {

enum class AnimalForm : uint8_t { Record = 0, Light, Full };

enum class AnimalAct : uint8_t { Rest = 0, Graze, Drink, Walk, Trot, Alert, Flee, Sleep, Count };

struct AnimalSettings {
    bool enabled = true;
    uint64_t seed = 1;
    float density = 1.0f;
    float light_m = 120.0f, full_m = 35.0f; // from the viewer
    uint32_t max_light = 60, max_full = 8;  // over it the farther ones keep the lower form
    Vec3 region_centre{0.0f, 0.0f, 0.0f};
    bool population = false;
    uint8_t tracks = 0; // 0 off, 1 snow, 2 mud, 3 sand
    bool sounds = false;
    bool attack_player = false; // explicit opt-in; predators never target the player by default
    float region_m = 1000.0f; // half side of the populated square
};

enum class Cue : uint8_t { None, Food, Sound, Threat };
enum class DecisionReason : uint8_t {
    Routine, Food, Heard, Seen, Memory, Occluded, OutOfRange, Escape, Climb
};

struct AnimalStimulus {
    Cue kind = Cue::None;
    Vec3 at{0.0f};
    float intensity = 1.0f;
    double start_s = 0.0;
    double duration_s = 1.0;
};

struct AnimalDecision {
    Cue stimulus = Cue::None;
    DecisionReason reason = DecisionReason::Routine;
    bool blocked_by_los = false;
    float memory_age_s = -1.0f;
};

struct SightBox {
    Vec3 low, high;
};

namespace Behaviors {
struct TrunkTarget;
}

struct AnimalInput {
    LiveWorld::ClockSample clock;
    Viewer viewer; // only `at` is used
    const LiveWorld::Environment* environment = nullptr;
    const LiveWorld::Habitat* habitat = nullptr; // null: every reading is unknown, factor 1
    std::span<const Threat> threats;
    LiveWorld::ChangeLedger* huntLedger = nullptr;
    const LiveWorld::ChangeLedger* ledger = nullptr; // Removed: neither born nor kept
    float moon_light = -1.0f; // < 0 unknown (no effect), 0 no moon, 1 full moon overhead
    SpawnFilter spawnFilter;
    std::span<const AnimalStimulus> stimuli;
    std::span<const SightBox> obstacles;
    bool (*occluded)(const Vec3& from, const Vec3& to, const void* scene) = nullptr;
    const void* sight_scene = nullptr;
    std::span<const Behaviors::TrunkTarget> trunks;
    bool trunks_sorted_x = false;
    Vec3 player_at{0.0f};
    bool player_present = false;
    float bite_seconds = 0.0f;
    // Zero damage queries health. A missing provider disables contact attacks.
    float (*combat)(bool player, float hp, float damage) = nullptr;
};

struct AnimalPose {
    LiveWorld::EntityKey key;
    uint64_t herd = 0;
    Vec3 at{0.0f, 0.0f, 0.0f}; // between the feet, on the ground
    Vec3 up{0.0f, 1.0f, 0.0f}; // ground normal, smoothed
    float yaw = 0.0f;          // 0 faces +Z
    float scale = 1.0f;
    float speed_mps = 0.0f;    // real ground speed; the drawing picks the gait from it
    float stride = 0.0f;       // [0, 1) phase of the gait; grows with the walked distance
    float stride_m = 0.0f;     // ground covered by one stride at this speed; 0 = not told
    float act_seconds = 0.0f;  // since the act began
    uint16_t species = 0;      // index into AnimalWorld::species()
    AnimalAct act = AnimalAct::Rest;
    AnimalForm form = AnimalForm::Record;
    uint16_t coatTint = 0;
    bool female = false;
    bool varied = false;
    AnimalDecision decision;
    bool climbing = false;
};

struct AnimalNeeds { // 0 none .. 1 most
    float hunger = 0.0f, thirst = 0.0f, tiredness = 0.0f, fear = 0.0f;
};

struct Intake {
    LiveWorld::EntityKey who;
    Vec3 at{0.0f, 0.0f, 0.0f};
    LiveWorld::Resource what = LiveWorld::Resource::Pasture;
    float kg = 0.0f;
};

// Shape and colour of the plain body the engine draws when there is no model. Lengths belong to
// an animal of scale 1. Read from the "look" block of the species file.
struct AnimalLook {
    Vec3 coat{0.28f, 0.17f, 0.09f}; // linear RGB
    Vec3 belly{0.45f, 0.36f, 0.26f};
    Vec3 legs{0.16f, 0.10f, 0.06f};
    float chest_m = 0.45f;  // depth of the trunk at the shoulder
    float neck_m = 0.45f, head_m = 0.30f, ear_m = 0.15f, tail_m = 0.12f;
    float antler_m = 0.0f;  // 0 = none
    bool bounds = false;    // hind legs together (hare), else walk, trot and gallop
};

struct ModelSpec;
struct AnimalSpeciesInfo {
    std::string id, name;
    bool enabled = true;
    std::string model; // file of the character; empty = the drawing uses a plain body
    float shoulder_m = 0.8f, length_m = 1.2f, mass_kg = 40.0f;
    AnimalLook look;
    bool predator = false;
    std::shared_ptr<const ModelSpec> modelSpec;
};

struct AnimalStats {
    uint32_t records = 0, light = 0, full = 0; // records counts every animal, in any form
    uint32_t steps = 0, record_steps = 0;      // in the last advance()
    uint64_t rebuilds = 0;
};

class AnimalWorld {
  public:
    virtual ~AnimalWorld() = default;

    // Same meaning as in InsectWorld: on false nothing changed and `error` names the field.
    virtual bool setSpecies(const std::string& json_text, std::string& error) = 0;
    virtual bool enableSpecies(const std::string& id, bool enabled) = 0; // false: unknown id
    virtual std::vector<AnimalSpeciesInfo> species() const = 0;

    virtual void configure(const AnimalSettings& settings) = 0;
    virtual AnimalSettings settings() const = 0;

    virtual void advance(const AnimalInput& input) = 0;
    virtual bool birdStrike(const LiveWorld::EntityKey& key, float damage,
                            LiveWorld::ChangeLedger& ledger, double now) = 0;
    virtual void disturb(const Vec3& at, float radius) = 0;

    // Light and Full only, blended between the last two steps. Valid until the next non-const call.
    virtual std::span<const AnimalPose> poses() const = 0;
    virtual std::span<const Intake> intakes() const = 0; // of the last advance()
    virtual AnimalStats stats() const = 0;
    // Owned working buffers and object, excluding shared assets and allocator overhead.
    virtual size_t memoryBytes() const = 0;

    // Any animal, in any form. False: no such animal.
    virtual bool inspect(const LiveWorld::EntityKey& key, AnimalPose& pose,
                         AnimalNeeds& needs) const = 0;
    // Keys within the radius, nearest first, in any form.
    virtual void around(const Vec3& at, float radius,
                        std::vector<LiveWorld::EntityKey>& out) const = 0;

    // Full state of the population, for the save file and for scrubbing. The format starts with a
    // version number; restore() of a broken or unknown state returns false and changes nothing.
    virtual std::vector<uint8_t> snapshot() const = 0;
    virtual bool restore(std::span<const uint8_t> state) = 0;
};

std::unique_ptr<AnimalWorld> makeAnimalWorld();

} // namespace Fauna
