#pragma once

#include "Fauna/InsectWorld.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// Parsed representation and strict JSON loader for insect species data files
// (assets/fauna/insects/<name>.json). Part of Living World package B1; owner: Antigravity.
//
// No game-engine or platform headers are included here. Every JSON field is type-checked before
// reading so malformed data can never crash the engine or throw an uncaught exception.
namespace Fauna::Insects {

inline constexpr uint32_t kSpeciesSchemaVersion = 1;

struct RangeF {
    float min = 0.0f;
    float max = 0.0f;
};

struct RangeI {
    int32_t min = 1;
    int32_t max = 1;
};

// Rising from `a` to `b`, flat at 1 between `b` and `c`, falling from `c` to `d`.
// Requires a <= b <= c <= d.
struct Trapezoid {
    float a = 0.0f;
    float b = 0.0f;
    float c = 0.0f;
    float d = 0.0f;

    float evaluate(float x) const;
};

struct FlightParams {
    RangeF speed_mps{0.5f, 1.0f};
    RangeF height_m{0.3f, 1.5f};
    RangeF wing_hz{5.0f, 10.0f};
    float wing_stroke_rad = 1.0f;
    float wing_rest_rad = 0.0f;
    RangeF perch_wing_hz{0.1f, 0.3f};
    float perch_wing_stroke_rad = 0.5f;
    float perch_wing_rest_rad = 0.4f;
    float jitter_amp_m = 0.2f;
    float jitter_hz = 1.5f;
    float hover_probability = 0.0f;
    RangeF perch_seconds{4.0f, 20.0f};
};

struct ActivityParams {
    std::vector<Trapezoid> hour;
    std::vector<Trapezoid> season;
    Trapezoid temperature_k{283.15f, 291.15f, 308.15f, 315.15f};
    float rain_max_mm_per_h = 0.5f;
    float wind_max_mps = 5.0f;
};

struct AttractionParams {
    uint32_t kind_mask = 0; // Fauna::kindBit() for each wanted kind
    std::array<float, static_cast<size_t>(AttractorKind::Count)> weights{};
    float absent_factor = 1.0f; // multiplier when a wanted kind is known but absent nearby
    float max_distance_m = 16.0f;
    float revisit_penalty = 0.5f;
};

struct WaterParams {
    bool required = false;
    float max_distance_m = 0.0f;
};

struct EscapeParams {
    float distance_m = 1.0f;
    float speed_multiplier = 2.0f;
    RangeF cooldown_seconds{2.0f, 5.0f};
    RangeF hide_recovery_seconds{10.0f, 30.0f};
};

struct BehaviorFlags {
    bool wander = true;
    bool perch = true;
    bool swarm = false;
    bool seek_light = false;
    bool flee = true;
    bool hide = true;
};

struct InsectSpecies {
    uint32_t schema_version = kSpeciesSchemaVersion;
    std::string id;
    std::string name;
    uint64_t source_id = 0; // LiveWorld::sourceId(id)
    bool enabled = true;
    float density = 1.0f;
    RangeI group_size{1, 1};

    FlightParams flight;
    ActivityParams activity;
    AttractionParams attraction;
    WaterParams water;
    EscapeParams escape;
    BehaviorFlags behaviors;

    Look look;
    float glow_pulse_hz = 0.0f;
    RangeF scale_range{0.85f, 1.15f};

    std::shared_ptr<const ModelSpec> modelSpec;
    SpeciesInfo toInfo() const;
};

// Parses a species JSON string into `out`.
// On false: `out` is left unchanged and `error` names the offending field.
// Never throws.
bool parseInsectSpecies(const std::string& json_text, InsectSpecies& out, std::string& error);

// Loads a species JSON file from disk and parses it into `out`.
// On false: `out` is left unchanged and `error` describes the file or field problem.
// Never throws.
bool loadInsectSpeciesFile(const std::string& path, InsectSpecies& out, std::string& error);

// Evaluates the maximum response across a list of trapezoid windows in [0, 1].
float evaluateWindows(const std::vector<Trapezoid>& windows, float x);

} // namespace Fauna::Insects
