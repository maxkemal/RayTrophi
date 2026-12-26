#pragma once
#include "Fauna/AnimalWorld.h"
#include "json.hpp"

#include <span>
#include <string>

// The animal core's settings, species files and save section. No scene access; main thread only.
namespace Fauna {
nlohmann::json populationReport();
bool animalsEnabled() noexcept;
nlohmann::json animalSettingsJson();
// Atomic: on false nothing changed and `error` names the field.
bool setAnimals(const nlohmann::json& patch, std::string& error);
void resetAnimalHost() noexcept;

// Writes project["fauna"]["animals"]; call after saveFauna().
void saveAnimals(nlohmann::json& project);
// A missing section means defaults (off). `project` has the shape saveAnimals() wrote.
bool loadAnimals(const nlohmann::json& project, std::string& error);

// Null while disabled.
AnimalWorld* animalWorld() noexcept;
std::span<const AnimalSpeciesInfo> animalSpeciesList() noexcept;
AnimalSettings animalSettings() noexcept;

// One simulation tick. The host fills region and restores a loaded population first.
bool advanceAnimals(AnimalInput input, const Vec3& region_centre, float region_m,
                    const Vec3& forward);

struct AnimalTiming {
    double last_us = 0.0, max_us = 0.0;
    float day_fraction = 0.0f;
    uint64_t steps = 0, recordSteps = 0;
    unsigned budgetStage = 0;
    bool advanced = false;
};
AnimalTiming animalTiming() noexcept;
} // namespace Fauna
