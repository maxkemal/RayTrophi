#pragma once

#include "Fauna/AnimalWorld.h"
#include "../ModelSpec.h"

#include <cstdint>
#include <string>
#include <vector>

// Parsed representation and strict type-checked JSON loader for animal species files
// (assets/fauna/animals/<name>.json). Part of Living World package H2/H3; owner: Antigravity.
namespace Fauna::Animals {

inline constexpr uint32_t kAnimalSchemaVersion = 1;

struct AnimalSpecies {
    uint32_t schema_version = kAnimalSchemaVersion;
    std::string id;
    std::string name;
    uint64_t source_id = 0;
    bool enabled = true;
    std::string model;
    ModelSpec model_spec;

    float shoulder_m = 0.8f;
    float length_m = 1.2f;
    float mass_kg = 40.0f;
    float density_per_km2 = 10.0f;
    int32_t herd_min = 1;
    int32_t herd_max = 6;

    float walk_mps = 1.2f;
    float trot_mps = 4.0f;
    float flee_mps = 9.0f;
    float max_turn_rad_per_s = 2.0f;
    float stride_length_m = 1.0f;
    float flee_distance_m = 20.0f;
    float max_slope_deg = 45.0f;
    float daily_intake_kg = 2.0f;

    float hunger_rate_per_s = 1.0f / 14400.0f;
    float thirst_rate_per_s = 1.0f / 14400.0f;
    float tire_rate_per_s = 1.0f / 28800.0f;
    LiveWorld::Resource food_kind = LiveWorld::Resource::Pasture;
    bool diurnal = true;
    bool predator = false;
    bool attack_player = false; // strictly off by default
    std::vector<std::string> targets;
    float reach_m = 0.0f;
    float damage = 0.0f;
    float cooldown_s = 0.0f;
    float detect_m = 0.0f;
    AnimalLook look;

    AnimalSpeciesInfo toInfo() const;
};

// On false: `out` is untouched and `error` names the offending field. Never throws.
bool parseAnimalSpecies(const std::string& json_text, AnimalSpecies& out, std::string& error);
bool loadAnimalSpeciesFile(const std::string& path, AnimalSpecies& out, std::string& error);

} // namespace Fauna::Animals
