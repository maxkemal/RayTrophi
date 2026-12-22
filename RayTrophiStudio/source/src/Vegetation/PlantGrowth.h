#pragma once
// Adapted from ProcThreeTree 3f0e5cf src/growth.js and growth-settings.js (MIT).
// Copyright (c) 2026 SamG-Coder and contributors. See assets/licenses/procthreetree.
#include "Vegetation/PttRandom.h"
#include "Vegetation/VegetationBuild.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace Vegetation::Growth {

struct Traits {
    std::string_view species;
    double maturity, demand, saturation, shade;
};

struct Season {
    double rain, demand, activity;
};

struct Soil {
    double capacity, drainage, nutrients;
};

struct Terrain {
    double capture, exposure, shelter;
};

inline Soil soilFor(std::string_view soil) {
    if (soil == "sand") {
        return {52, 0.75, 0.6};
    }
    if (soil == "clay") {
        return {170, 0.1, 0.83};
    }
    if (soil == "peat") {
        return {205, 0.06, 0.69};
    }
    if (soil == "rocky") {
        return {36, 0.81, 0.45};
    }
    return {135, 0.32, 1};
}

inline Terrain terrainFor(std::string_view terrain) {
    if (terrain == "slope") {
        return {0.76, 1.2, 0.055};
    }
    if (terrain == "ridge") {
        return {0.58, 1.65, 0.095};
    }
    if (terrain == "valley") {
        return {1.32, 0.47, -0.025};
    }
    return {1, 1, 0};
}

inline std::string tint(std::string colour, const char* target, double factor) {
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 1; i < 7; i += 2) {
        const int a = std::stoi(colour.substr(i, 2), nullptr, 16);
        const int b = std::stoi(std::string(target + i, 2), nullptr, 16);
        const int channel = int(std::round(a + (b - a) * factor));
        colour[i] = hex[channel / 16];
        colour[i + 1] = hex[channel % 16];
    }
    return colour;
}

// Use the catalogued adult height for maturity even when the artist edits the
// target height. Never feed the estimated dimensions back through recipe limits.
inline GrowthReport evaluate(Recipe& p) {
    if (!p.growthAge) {
        return {};
    }
    static constexpr Traits profiles[] = {
#include "PlantGrowthTraits.inl"
    };
    const auto found = std::find_if(std::begin(profiles), std::end(profiles),
                                    [&](const Traits& t) { return t.species == p.species; });
    if (found == std::end(profiles)) {
        throw std::invalid_argument("Missing growth profile for " + p.species);
    }
    const auto& species = *found;
    static constexpr Season seasons[] = {
        {1.15, 0.88, 0.36}, {0.72, 1.32, 0.42}, {0.98, 0.94, 0.18}, {1.15, 0.48, 0.04}
    };
    const auto sat = [](double value) { return std::clamp(value, 0.0, 1.0); };
    const auto soil = soilFor(p.growthSoil);
    const auto land = terrainFor(p.growthTerrain);
    Ptt::Random climate(Ptt::toUint32(p.seed) ^ 0x394fd1u);
    const double wind = sat(p.growthWind / 100 * land.exposure);
    const double sun = p.growthSunlight / 100;
    const double light = std::pow(sun, species.shade);
    const double nutrients = std::sqrt(p.growthFertility / 100 * soil.nutrients);
    double moisture = 0.5, roots = 0.14, reserves = 0.42, mass = 0, leader = 0;
    double damage = 0, drought = 0, saturation = 0, vigour = 0, increment = 0;
    std::vector<double> history;
    history.reserve(size_t(p.growthAge));
    const auto height = [&] { return p.height * (0.035 + 1.065 * (1 - std::exp(-2.7 * leader))); };
    for (int year = 1; year <= p.growthAge; ++year) {
        const double previous = height();
        const double rain = p.growthWater * land.capture * (0.76 + climate() * 0.48);
        const double capacity = soil.capacity * (0.34 + 0.66 * roots);
        double production = 0, dry = 0, wet = 0;
        for (const auto& season : seasons) {
            const double supply = rain * season.rain * 13;
            const double demand = 13 * species.demand * season.demand *
                                  (0.58 + 0.5 * sun + 0.18 * wind);
            const double available = moisture * capacity + supply * (1 - 0.28 * soil.drainage);
            const double shortage = sat(1 - available / demand);
            moisture = sat((available - demand) / capacity) * (1 - soil.drainage);
            const double flood = sat((moisture - species.saturation) / 0.2);
            dry += shortage * season.activity;
            wet += flood * season.activity;
            production += season.activity * light * (0.25 + 0.75 * nutrients) *
                          (1 - shortage) * (1 - 0.85 * flood) * (1 - 0.18 * wind);
        }
        drought += (dry - drought) * 0.36;
        saturation += (wet - saturation) * 0.36;
        roots += (1 - roots) * (0.035 + 0.33 * production);
        damage = sat(damage * 0.94 + 0.06 * (dry + wet + wind * wind * 0.48));
        reserves += (production - reserves) * 0.34;
        vigour = (0.33 * production + 0.67 * reserves) * (1 - 0.45 * damage);
        const double gain = 1.02 * vigour / species.maturity;
        leader += gain * (1 - 0.36 * wind) * (1 + 0.19 * (1 - sun));
        mass += gain * (0.54 + 0.46 * roots) * (0.8 + 0.2 * sun);
        increment = height() - previous;
        history.push_back(height());
    }
    const double mature = 1 - std::exp(-2.3 * mass);
    const double old = sat((p.growthAge / species.maturity - 1.6) / 3.5);
    const double stress = sat(0.44 * damage + 0.48 * drought + 0.53 * saturation +
                              0.36 * (1 - nutrients));
    const double angle = p.growthSunAngle * Ptt::kPi / 180;
    const double shade = 1 - sun;
    const double reach = (0.015 + 0.16 * shade) * (0.3 + 0.7 * mature);
    const double barkAge = sat(0.72 * mature + 0.4 * old + 0.18 * stress);
    p.height = height();
    p.radius *= 0.024 + 1.12 * std::pow(mature, 1.18) + 0.17 * std::log1p(mass);
    p.lean += std::cos(angle) * reach + land.shelter + 0.14 * wind;
    p.leanZ = std::sin(angle) * reach;
    p.development = mature;
    p.dieback = sat(0.32 * old + 0.54 * stress - 0.18) * mature;
    p.exposure = wind;
    p.start = std::clamp(p.start * (0.67 + 0.33 * mature) + shade * 0.15 + old * 0.08, 0.04, 0.75);
    p.spread *= (0.62 + 0.43 * mature) * (1 - 0.29 * shade - 0.23 * stress);
    p.lift = sat(p.lift + 0.19 * (1 - mature) + 0.09 * shade - 0.12 * old);
    p.twist *= 0.63 + 0.37 * mature + 0.2 * wind;
    p.bend *= 0.51 + 0.49 * mature + 0.21 * old;
    p.flare *= 0.4 + 0.6 * mature + 0.42 * wind + 0.32 * old;
    p.density *= vigour < 0.01 ? 0 : (0.35 + 0.65 * std::sqrt(vigour)) *
                 (0.68 + 0.32 * mature) * (1 - 0.4 * old - 0.45 * stress);
    p.leafSize *= 1.34 - 0.34 * mature + 0.18 * shade - 0.23 * drought;
    p.droop = sat(p.droop + 0.24 * drought + 0.09 * old);
    p.leaf = tint(tint(p.leaf, "#204428", shade * 0.38), "#b08a43", stress * 0.78);
    p.tips = tint(p.tips, "#b98943", stress * 0.59);
    p.spots = sat(p.spots * (0.56 + mature * 0.44) + 0.34 * stress + 0.13 * old);
    p.variation = sat(p.variation + 0.2 * stress);
    p.bark = tint(p.bark, "#aca27b", 0.25 * (1 - mature) + 0.15 * drought);
    p.ridges *= 0.21 + 1.02 * barkAge;
    p.roughness = sat(p.roughness * (0.81 + 0.23 * barkAge));
    p.weathering = sat(p.weathering * (0.15 + 1.34 * barkAge));
    p.scars = sat(p.scars * (0.12 + 1.05 * barkAge) + 0.15 * wind);
    p.lichen = sat(p.lichen * mature * (0.36 + 1.2 * moisture + 0.53 * shade + old));
    const char* stage = vigour < 0.01 ? "Dormant" : mature < 0.28 ? "Sapling"
                      : mature < 0.76 ? "Young" : old < 0.35 ? "Mature" : "Veteran";
    return {stage, p.height, p.radius, vigour, increment, stress, std::move(history)};
}

} // namespace Vegetation::Growth
