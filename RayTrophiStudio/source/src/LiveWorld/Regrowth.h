#pragma once
#include "LiveWorld/ChangeLedger.h"
#include "LiveWorld/Environment.h"
#include <array>

namespace LiveWorld {
enum class PlantKind { Grass, Shrub, Tree };
enum class Harvest { Grazed, Cut, Manual };
struct GrowthRule {
    double days;
    double start, end; // zero-based days in [0,365], end exclusive; may cross New Year
};
struct Regrowth {
    bool enabled=false;
    std::array<GrowthRule,3> rules{{{14,75,305},{45,90,285},{365,100,275}}};
    // Record once at harvest. Existing manual deletion must win over later contacts.
    bool record(ChangeLedger&,EntityKey,PlantKind,Harvest,const ClockSample&) const;
    double fraction(const Change&,PlantKind,const ClockSample&) const;
    // No per-frame population scan. Call after a ledger edit or time jump.
    static double deadline(const GrowthRule&,const ClockSample&);
};
inline Regrowth& plantGrowth() {
    static Regrowth rules;
    return rules;
}
} // namespace LiveWorld
