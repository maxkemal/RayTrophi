#pragma once

#include "LiveWorld/ChangeLedger.h"

#include <cstdint>
#include <span>
#include <vector>

// Engine-independent regional wildlife population model (Living World package N1).
// Region cells are 250 m x 250 m. Stepping is daily and deterministic from the clock alone.
namespace Fauna::Population {

inline constexpr float kRegionCellMeters = 250.0f;

enum class Role : uint8_t { Herbivore = 0, Predator = 1 };

struct SpeciesDef {
    uint64_t source_id = 0;
    Role role = Role::Herbivore;
    float base_carrying_per_kg_grass = 0.02f;
    float growth_rate = 0.025f;      // per day logistic r
    float predation_rate = 0.002f;   // per predator per day
    float predator_convert = 0.35f;  // prey eaten -> predator growth
    float predator_mortality = 0.02f;
};

struct RegionInput {
    int32_t cell_x = 0;
    int32_t cell_z = 0;
    float grass_kg = 1000.0f;
    bool has_water = true;
};

struct CellState {
    float count = 0.0f;
    float target = 0.0f;
    float delta = 0.0f;
};

class PopulationModel {
  public:
    void reset(uint64_t seed, const std::vector<SpeciesDef>& species,
               const std::vector<RegionInput>& regions);

    // Advances the model by `days` whole days (1x30 == 30x1).
    void stepDays(int32_t days, const std::vector<RegionInput>& regions,
                  const LiveWorld::ChangeLedger* ledger = nullptr,
                  double now_seconds = 0.0);

    const CellState& state(size_t region_idx, size_t species_idx) const;
    size_t regionCount() const { return region_count_; }
    size_t speciesCount() const { return species_.size(); }

    // Binary snapshot/restore for save files (magic + versioned; invalid data leaves state untouched).
    std::vector<uint8_t> saveState() const;
    bool loadState(std::span<const uint8_t> data);

  private:
    void stepOneDay(const std::vector<RegionInput>& regions,
                    const LiveWorld::ChangeLedger* ledger,
                    double now_seconds);

    uint64_t seed_ = 1;
    std::vector<SpeciesDef> species_;
    size_t region_count_ = 0;
    std::vector<CellState> cells_;      // region_idx * species_count + species_idx
    std::vector<float> next_counts_;    // scratch, zero alloc during step
};

} // namespace Fauna::Population
