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
    bool buttress = false;

    double reach(double u) const {
        const double t = u * 4.0;
        const int i = t >= 4.0 ? 3 : static_cast<int>(t);
        return widths[i] + (t - i) * (widths[i + 1] - widths[i]);
    }
};

struct SpruceShootProfile {
    double minMm, maxMm, length, sweep, depth, aspect, scale, rise;
    int pairs, tuft;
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

enum class BladeKind { Scalloped, Pointed, DeepSinus, Lance, Chestnut,
                       Ovate, Obovate, Oblong, Ellipse, Elm, Cordate, Fiddle, Beech, Compound,
                       Triangular, SilverBirch, RiverBirch, PaperBirch,
                       Lobed, Diamond, OvalPointed, Strap, Waist, Banksia };

struct CompoundProfile {
    int pairs, pinnae;
    bool terminal, spray, butterfly;
    double first, last, rise, stagger, curve, tooth;
    double slender, terminalWidth, stalk, tipGap;
};

struct BroadleafProfile {
    BladeKind kind;
    double depth, lobes, ribs, teeth, bend, petiole, sweep;
    double acuminate = 0;
    bool pointedHeart = false;
    const CompoundProfile* compound = nullptr;
    bool arcuate = false;
};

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
    const BroadleafProfile* blade = nullptr;
    double forkScale = 1.0;
    const SpruceShootProfile* spruce = nullptr;

    constexpr bool spire() const {
        return crown && crown->spire;
    }
};

inline constexpr CrownForm aleppoCrown{
    0.77, {0.86, 0.74, 1.0, 0.76, 0.35}, -0.16, 0.74, 0.78
};

#include "PttPineCandidates.inl"
#include "PttBroadleafProfiles.inl"

inline constexpr TreeProfile treeProfiles[] = {
    {"English Oak", GrowthForm::Spreading, "oak", "furrowed",
     9, 0.82, 0.89, 1.21, 1.05, -0.08, 0.35},
    {"Scots Pine", GrowthForm::Conifer, "pine", "plate",
     6, 0.97, 0.76, 1.0, 1.0, 0.0, 0.38,
     pineShoot(0.052, 15.0 * 0.22 * 0.151, 0.22, 0.38, 0.0, 0.45)},
    {"Weeping Willow", GrowthForm::Weeping, "lance", "reticulate",
     5, 0.97, 0.76, 1.08, 1.05, -0.1, 0.1},
    {"Aleppo Pine", GrowthForm::Conifer, "pine", "plate",
     6, 0.97, 0.76, 1.0, 1.0, 0.0, 0.434,
     pineShoot(0.087, 15.0 * 0.29 * 0.151, 0.29, 0.434, (0.35 - 0.27) * 2.4, 0.56),
     &aleppoCrown, true},
    chinese_pine, slash_pine, japanese_red_pine, japanese_white_pine, limber_pine, virginia_pine,
    black_oak, mongolian_oak, southern_red_oak, turkey_oak, humboldt_willow, sweet_chestnut,
    white_willow, pin_oak,
    gray_pine, two_needle_pinyon, american_basswood, siberian_elm,
    chestnut_oak, kermes_oak, portuguese_oak, southern_live_oak,
    japanese_beech, american_beech, sawtooth_oak, fiddle_leaf_fig,
    balsam_poplar, white_poplar, european_aspen, wych_elm, english_holly, red_alder,
    american_hornbeam, sacred_fig,
    carob, neem, african_blackwood, chinese_pistache,
    mopane, sweet_thorn, indian_rosewood, wild_plum,
    sitka_spruce, white_spruce, blue_spruce, norway_spruce,
    honey_locust, magonia_pubescens, crabwood, tamarind, schinopsis_brasiliensis, mockernut_hickory,
    west_himalayan_spruce, red_spruce, engelmann_spruce, serbian_spruce, oriental_spruce,
    myracrodruon_urundeuva, tonka_bean_tree, african_mahogany, bigleaf_mahogany, andean_cedar,
    longan, spanish_cedar, south_american_cedar, loxopterygium_huasango,
    silver_birch, paper_birch, downy_birch, river_birch, gray_birch, ermans_birch,
    heart_leaved_paper_birch,
    breadfruit, grey_alder, japanese_blue_oak, japanese_hornbeam, karaka,
    oriental_hackberry, south_american_sapote, white_alder, white_beam,
    white_stinkwood,
    camphor_tree, chinese_tallow_tree, fremont_cottonwood, grey_willow, japanese_elm,
    japanese_linden, large_leaved_lime, lombardy, sal, silver_lime, water_tupelo,
    giant_yellow_fig, wild_fig, cariniana_legalis,
    cashew, durian, mexican_white_oak, ombu, roble_beech, sandpaper_tree,
    chir_pine, rocky_mountain_bristlecone_pine,
    american_elm, andean_podocarp, andean_walnut, baru_tree,
    basket_willow, black_walnut, black_willow, blackwood,
    blue_oak, brazilian_rosewood, crack_willow, gambel_oak,
    garry_oak, kiaat, konara_oak, msasa,
    overcup_oak, scarlet_oak, sessile_oak, shumard_oak,
    slippery_elm, sugar_apple, willow_oak, mountain_pine,
    arjun_tree, black_ash, boxelder, chilean_laurel,
    narrow_leaved_ash, sausage_tree,
#include "PttBark30.inl"
#include "PttTrees44.inl"
#include "PttTrees48.inl"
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
