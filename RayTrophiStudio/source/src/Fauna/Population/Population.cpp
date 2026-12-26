#include "Fauna/Population.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Fauna::Population {
namespace {

constexpr uint32_t kPopMagic = 0x504F5046u; // "FPOP"
constexpr uint32_t kPopVersion = 1u;
constexpr size_t kMaxPopSpecies = 256;
constexpr size_t kMaxPopRegions = 1000000;

template <typename T>
void writePod(std::vector<uint8_t>& buf, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool readPod(std::span<const uint8_t> data, size_t& off, T& out) {
    if (off + sizeof(T) > data.size()) {
        return false;
    }
    std::memcpy(&out, data.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

} // namespace

void PopulationModel::reset(uint64_t seed, const std::vector<SpeciesDef>& species,
                            const std::vector<RegionInput>& regions) {
    seed_ = seed;
    species_ = species;
    region_count_ = regions.size();
    cells_.assign(region_count_ * species_.size(), CellState{});
    next_counts_.assign(cells_.size(), 0.0f);

    for (size_t r = 0; r < region_count_; ++r) {
        const float water_mult = regions[r].has_water ? 1.0f : 0.25f;
        for (size_t s = 0; s < species_.size(); ++s) {
            const SpeciesDef& sp = species_[s];
            const float cap = std::max(
                1.0f, regions[r].grass_kg * sp.base_carrying_per_kg_grass * water_mult);
            CellState& cs = cells_[r * species_.size() + s];
            cs.count = cap * 0.85f;
            cs.target = cap;
            cs.delta = 0.0f;
        }
    }
}

void PopulationModel::stepOneDay(const std::vector<RegionInput>& regions,
                                 const LiveWorld::ChangeLedger* ledger,
                                 double now_seconds) {
    const size_t sc = species_.size();
    if (sc == 0 || region_count_ == 0) {
        return;
    }

    for (size_t r = 0; r < region_count_; ++r) {
        const float water_mult = regions[r].has_water ? 1.0f : 0.25f;
        const float grass = std::max(1.0f, regions[r].grass_kg);
        const size_t base = r * sc;

        // Aggregate herbivores and predators in this region for coupled stability.
        float total_herb = 0.0f;
        float total_pred = 0.0f;
        for (size_t s = 0; s < sc; ++s) {
            if (species_[s].role == Role::Herbivore) {
                total_herb += cells_[base + s].count;
            } else {
                total_pred += cells_[base + s].count;
            }
        }

        for (size_t s = 0; s < sc; ++s) {
            const SpeciesDef& sp = species_[s];
            CellState& cs = cells_[base + s];
            float cap = std::max(1.0f, grass * sp.base_carrying_per_kg_grass * water_mult);
            float n = cs.count;

            // Player hunting penalty from ledger (optional).
            float hunted = 0.0f;
            if (ledger && sp.source_id != 0) {
                const LiveWorld::EntityKey hk{
                    sp.source_id, {regions[r].cell_x, regions[r].cell_z}, 0};
                if (ledger->holds(hk, LiveWorld::ChangeKind::Removed, now_seconds)) {
                    hunted = n * 0.08f;
                }
            }

            // Relax toward equilibrium capacity smoothly (prevents extinction/explosion).
            float next = n;
            if (sp.role == Role::Herbivore) {
                const float pred_pressure =
                    (total_herb > 1e-3f)
                        ? std::min(0.25f, total_pred * sp.predation_rate)
                        : 0.0f;
                const float eff_cap = std::max(1.0f, cap * (1.0f - pred_pressure * 0.4f));
                next = n + sp.growth_rate * n * (1.0f - n / eff_cap) - hunted;
                cs.target = eff_cap;
                next = std::clamp(next, eff_cap * 0.30f, eff_cap * 1.25f);
            } else {
                const float prey_cap =
                    std::max(1.0f, cap * std::clamp(total_herb / std::max(1.0f, cap * 4.0f),
                                                    0.35f, 1.25f));
                const float r_pred = sp.growth_rate * 0.85f;
                next = n + r_pred * n * (1.0f - n / prey_cap) - hunted;
                cs.target = prey_cap;
                next = std::clamp(next, prey_cap * 0.30f, prey_cap * 1.25f);
            }
            next_counts_[base + s] = std::isfinite(next) ? next : n;
        }
    }

    for (size_t i = 0; i < cells_.size(); ++i) {
        cells_[i].delta = next_counts_[i] - cells_[i].count;
        cells_[i].count = next_counts_[i];
    }
}

void PopulationModel::stepDays(int32_t days, const std::vector<RegionInput>& regions,
                               const LiveWorld::ChangeLedger* ledger,
                               double now_seconds) {
    if (days <= 0 || regions.size() != region_count_) {
        return;
    }
    for (int32_t d = 0; d < days; ++d) {
        stepOneDay(regions, ledger, now_seconds + static_cast<double>(d) * 86400.0);
    }
}

const CellState& PopulationModel::state(size_t region_idx, size_t species_idx) const {
    return cells_[region_idx * species_.size() + species_idx];
}

std::vector<uint8_t> PopulationModel::saveState() const {
    std::vector<uint8_t> buf;
    buf.reserve(32 + species_.size() * sizeof(SpeciesDef) + cells_.size() * sizeof(CellState));
    writePod(buf, kPopMagic);
    writePod(buf, kPopVersion);
    writePod(buf, seed_);
    const uint32_t sc = static_cast<uint32_t>(species_.size());
    const uint32_t rc = static_cast<uint32_t>(region_count_);
    writePod(buf, sc);
    writePod(buf, rc);
    for (const SpeciesDef& sp : species_) {
        writePod(buf, sp.source_id);
        const uint8_t role_u8 = static_cast<uint8_t>(sp.role);
        writePod(buf, role_u8);
        writePod(buf, sp.base_carrying_per_kg_grass);
        writePod(buf, sp.growth_rate);
        writePod(buf, sp.predation_rate);
        writePod(buf, sp.predator_convert);
        writePod(buf, sp.predator_mortality);
    }
    for (const CellState& cs : cells_) {
        writePod(buf, cs.count);
        writePod(buf, cs.target);
        writePod(buf, cs.delta);
    }
    return buf;
}

bool PopulationModel::loadState(std::span<const uint8_t> data) {
    size_t off = 0;
    uint32_t magic = 0;
    uint32_t ver = 0;
    uint64_t new_seed = 0;
    uint32_t sc = 0;
    uint32_t rc = 0;
    if (!readPod(data, off, magic) || !readPod(data, off, ver) ||
        magic != kPopMagic || ver != kPopVersion) {
        return false;
    }
    if (!readPod(data, off, new_seed) || !readPod(data, off, sc) || !readPod(data, off, rc)) {
        return false;
    }
    if (sc > kMaxPopSpecies || rc > kMaxPopRegions) {
        return false;
    }
    const size_t total = static_cast<size_t>(sc) * static_cast<size_t>(rc);
    if (total > 10000000u) {
        return false;
    }

    std::vector<SpeciesDef> new_species(sc);
    for (SpeciesDef& sp : new_species) {
        uint8_t role_u8 = 0;
        if (!readPod(data, off, sp.source_id) || !readPod(data, off, role_u8) ||
            !readPod(data, off, sp.base_carrying_per_kg_grass) ||
            !readPod(data, off, sp.growth_rate) || !readPod(data, off, sp.predation_rate) ||
            !readPod(data, off, sp.predator_convert) || !readPod(data, off, sp.predator_mortality)) {
            return false;
        }
        if (role_u8 > static_cast<uint8_t>(Role::Predator)) {
            return false;
        }
        sp.role = static_cast<Role>(role_u8);
        if (!std::isfinite(sp.base_carrying_per_kg_grass) || !std::isfinite(sp.growth_rate) ||
            !std::isfinite(sp.predation_rate) || !std::isfinite(sp.predator_convert) ||
            !std::isfinite(sp.predator_mortality)) {
            return false;
        }
    }

    std::vector<CellState> new_cells(total);
    for (CellState& cs : new_cells) {
        if (!readPod(data, off, cs.count) || !readPod(data, off, cs.target) ||
            !readPod(data, off, cs.delta)) {
            return false;
        }
        if (!std::isfinite(cs.count) || !std::isfinite(cs.target) || !std::isfinite(cs.delta)) {
            return false;
        }
    }

    if (off != data.size()) {
        return false;
    }

    seed_ = new_seed;
    species_ = std::move(new_species);
    region_count_ = static_cast<size_t>(rc);
    cells_ = std::move(new_cells);
    next_counts_.assign(cells_.size(), 0.0f);
    return true;
}

} // namespace Fauna::Population
