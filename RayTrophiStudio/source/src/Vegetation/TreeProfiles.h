#pragma once

#include <optional>
#include <stdexcept>
#include <string_view>

namespace Vegetation {

// Species identity is independent of growth form. Only profiles verified against
// reference fixtures belong here. Matching bark and leaf shapes alone is insufficient.
enum class GrowthForm { Spreading, Conifer, Weeping };

struct CrownForm {
    double stem;
    double widths[5];
    double arch;
    std::optional<double> forkStart;
    double forkLift;
    bool spire = false;
    int tiers = 0;
    double lowerDrop = 0.0;

    double reach(double u) const {
        const double t = u * 4.0;
        const int i = t >= 4.0 ? 3 : static_cast<int>(t);
        return widths[i] + (t - i) * (widths[i + 1] - widths[i]);
    }
};

struct PineShootProfile {
    double needle, length, scale, aspect, width, weep, rise;
    int pairs, tuft;

    constexpr bool bent() const {
        return needle >= 0.07;
    }
};

// Derived from the donor preset, independent of edits to height and droop.
constexpr PineShootProfile pineShoot(double needle, double length, double leafSize,
                                     double width, double weep, double rise,
                                     int pairs = 8, int tuft = 2) {
    return {needle, length, length / leafSize, needle < 0.07 ? 0.74 : 0.94,
            width, weep, rise, pairs, tuft};
}

struct TreeProfile {
    const char* species;
    GrowthForm form;
    const char* shape;
    const char* bark;
    int shootsPerFork;
    double leader;
    double trunkTaper;
    double crownLower;
    double crownUpper;
    double tip;
    double bladeWidth;
    PineShootProfile pine{};
    const CrownForm* crown = nullptr;
    bool aleppoPlates = false;
};

inline constexpr CrownForm aleppoCrown{
    0.77, {0.86, 0.74, 1.0, 0.76, 0.35}, -0.16, 0.74, 0.78
};

#ifdef RT_VEG_CANDIDATES
#include "PttPineCandidates.inl"
#endif

inline constexpr TreeProfile treeProfiles[] = {
    {"English Oak", GrowthForm::Spreading, "oak", "furrowed",
     9, 0.82, 0.89, 1.21, 1.05, -0.08, 0.35},
    {"Scots Pine", GrowthForm::Conifer, "pine", "plate",
     6, 0.97, 0.76, 1.0, 1.0, 0.0, 0.38,
     pineShoot(0.052, 15.0 * 0.22 * 0.151, 0.22, 0.38, 0.0, 0.45)},
#ifdef RT_VEG_CANDIDATES
    {"Aleppo Pine", GrowthForm::Conifer, "pine", "plate",
     6, 0.97, 0.76, 1.0, 1.0, 0.0, 0.434,
     pineShoot(0.087, 15.0 * 0.29 * 0.151, 0.29, 0.434, (0.35 - 0.27) * 2.4, 0.56),
     &aleppoCrown, true},
    chinese_pine, slash_pine, japanese_red_pine, japanese_white_pine, limber_pine, virginia_pine,
#endif
    {"Weeping Willow", GrowthForm::Weeping, "lance", "reticulate",
     5, 0.97, 0.76, 1.08, 1.05, -0.1, 0.1}
};

inline const TreeProfile* findTreeProfile(std::string_view name) {
    for (const auto& profile : treeProfiles) {
        if (name == profile.species) {
            return &profile;
        }
    }
    return nullptr;
}

inline const TreeProfile& treeProfile(std::string_view name) {
    if (const auto* profile = findTreeProfile(name)) {
        return *profile;
    }
    throw std::invalid_argument("Unregistered vegetation profile");
}

inline const char* growthFormName(GrowthForm form) {
    switch (form) {
    case GrowthForm::Spreading: return "spreading";
    case GrowthForm::Conifer: return "conifer";
    case GrowthForm::Weeping: return "weeping";
    }
    return "unknown";
}

} // namespace Vegetation
