#pragma once

#include "Fauna/FaunaTypes.h"
#include "LiveWorld/ChangeLedger.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// The insect core as the engine sees it. The interface is Claude's; the implementation lives in
// src/Fauna/Insects (Antigravity, packages B1-B3). Behaviour: docs/dev/LIVING_WORLD_INSECTS.md.
//
// Rules the implementation must keep:
//  - Behaviour runs in fixed steps whose index comes from the clock itself, floor(seconds * 10),
//    never from summed frame times. 30 and 120 calls per second then give the same result, as
//    long as the rest of the input is the same at each step.
//  - advance() allocates nothing once the ring is full, and never throws.
//  - No global state: two objects with the same input are equal.
//  - Rebuilding makes the ring a function of seed, clock, viewer, surroundings and ledger alone:
//    individuals appear at full size, events() is empty, waiting disturb() calls are dropped.
//    It happens when the clock jumped or went back, when more than kMaxStepsPerAdvance steps are
//    due, and at the first advance() after a species, `enabled`, seed or density changed.
namespace Fauna {

inline constexpr double kStepsPerSecond = 10.0;
inline constexpr uint32_t kMaxStepsPerAdvance = 20; // beyond it the ring is rebuilt from the seed

struct InsectSettings {
    bool enabled = true;
    uint64_t seed = 1;
    float density = 1.0f; // multiplies every species
};

struct InsectInput {
    LiveWorld::ClockSample clock;
    Viewer viewer;
    const LiveWorld::Environment* environment = nullptr; // null: every reading is unknown
    std::span<const Attractor> attractors;
    // Kinds somebody publishes here, kindBit() each. A missing kind is unknown (factor 1); a known
    // kind without an active entry nearby is absent (factor from the species file, may be 0).
    uint32_t known_attractors = 0;
    // The publisher raises it when ANY field of any entry or known_attractors changed, not only
    // the count. The same number means the list is not read again.
    uint64_t attractor_revision = 0;
    std::span<const Threat> threats;
    // Read only; null = nothing was changed. An individual whose key is Removed is neither born nor
    // kept, from the next step on. Its nextTransition() tells when one may return.
    const LiveWorld::ChangeLedger* ledger = nullptr;
    float moon_light = -1.0f; // < 0 unknown (no effect), 0 no moon, 1 full moon overhead
    SpawnFilter spawnFilter;
};

struct ModelSpec;
struct SpeciesInfo {
    std::string id;   // persistent; sourceId(id) is the source of its keys
    std::string name; // for people
    bool enabled = true;
    Look look;
    std::shared_ptr<const ModelSpec> modelSpec;
};

struct InsectStats {
    uint32_t individuals = 0, flying = 0, perched = 0, hidden = 0;
    uint32_t steps = 0;     // in the last advance()
    uint32_t decisions = 0; // in the last advance()
    uint64_t rebuilds = 0;  // ring rebuilt from the seed since creation
};

class InsectWorld {
  public:
    virtual ~InsectWorld() = default;

    // Adds or replaces the species with the same id. On false nothing changed and `error`
    // names the field ("activity.hour: expected an array"). A replaced species keeps its index.
    virtual bool setSpecies(const std::string& json_text, std::string& error) = 0;
    virtual bool enableSpecies(const std::string& id, bool enabled) = 0; // false: unknown id
    virtual std::vector<SpeciesInfo> species() const = 0; // order is Pose::species

    virtual void configure(const InsectSettings& settings) = 0;
    virtual InsectSettings settings() const = 0;

    // Brings the ring to clock.seconds. When no step is due the behaviour does not change: only
    // poses() moves between the last two steps, and events() is empty.
    // Time that goes backwards is treated as clock.jumped.
    virtual void advance(const InsectInput& input) = 0;
    // Startles everything inside; takes effect with the next step.
    virtual void disturb(const Vec3& at, float radius) = 0;

    // Valid until the next non-const call. Poses are blended between the last two steps, so
    // they are one step (0.1 s) behind the clock. Hidden individuals are left out.
    virtual std::span<const Pose> poses() const = 0;
    virtual std::span<const Event> events() const = 0; // of the last advance()
    virtual InsectStats stats() const = 0;

    // One entry per species, also for the absent ones. Reads `input`, changes nothing.
    virtual std::vector<Suitability> suitabilityAt(const Vec3& at,
                                                   const InsectInput& input) const = 0;

    // Full behaviour state for film scrubbing: restore() and advancing gives exactly what an
    // uninterrupted run gives. It holds the last two steps (poses() blends them), the step index,
    // every timer and reservation, and waiting disturb() calls; not the input, which the next
    // advance() reads anew whatever its revisions say. The caller passes clock.jumped = false
    // after restore(); "goes backwards" is measured from the restored step.
    // In memory only, not a file format. False, and nothing changed: made by other species.
    virtual std::vector<uint8_t> snapshot() const = 0;
    virtual bool restore(std::span<const uint8_t> state) = 0;
};

std::unique_ptr<InsectWorld> makeInsectWorld();

} // namespace Fauna
