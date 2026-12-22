#pragma once

// Small, deterministic seasonal phenology model for generated plants.
//
// Use exact TreeGen calendar matches first. The remaining trees use
// approximate northern-hemisphere cohorts, not measured local calendars.

#include <algorithm>
#include <cmath>
#include <string_view>

namespace Vegetation::Season {

struct Profile {
    int emerge = 100;
    int leafoutFull = 140;
    int fallStart = 260;
    int fallPeak = 290;
    int senesce = 325;
    bool evergreen = false;
    const char* fallColour = "#c45b24";
};

struct State {
    bool active = false;
    int day = 0;
    bool evergreen = false;
    bool resting = false;
    double heightFrac = 1.0;
    double leafFrac = 1.0;
    double fall = 0.0;
    double flush = 0.0;
    const char* stage = "vegetative";
    const char* fallColour = "#c45b24";
};

inline double ramp(int x, int a, int b) {
    return std::clamp((static_cast<double>(x) - a) /
                          static_cast<double>((std::max)(1, b - a)),
                      0.0, 1.0);
}

inline bool contains(std::string_view species, std::string_view needle) {
    return species.find(needle) != std::string_view::npos;
}

inline Profile profileFor(std::string_view species) {
#include "PlantSeasonCalendar.inl"
    Profile p;

    const bool conifer = contains(species, "Pine") || contains(species, "Spruce") ||
                         contains(species, "Cedar") || contains(species, "Pinyon");
    const bool retained = conifer || species == "English Holly" || species == "Sacred Fig" ||
                          species == "Fiddle-leaf Fig" || species == "Breadfruit" ||
                          species == "Carob" || species == "Neem" || species == "Karaka" ||
                          species == "Southern Live Oak" || species == "Kermes Oak" ||
                          species == "Japanese Blue Oak" || species == "Camphor Tree";
    if (retained) {
        p.emerge = 1;
        p.leafoutFull = 1;
        p.fallStart = 365;
        p.fallPeak = 365;
        p.senesce = 366;
        p.evergreen = true;
        p.fallColour = "#879c5b";
        return p;
    }

    const bool early = contains(species, "Willow") || contains(species, "Birch") ||
                       contains(species, "Poplar") || contains(species, "Alder") ||
                       contains(species, "Lombardy");
    if (early) {
        p.emerge = 84;
        p.leafoutFull = 128;
        p.fallStart = 235;
        p.fallPeak = 270;
        p.senesce = 305;
        p.fallColour = "#d19a2a";
        return p;
    }

    if (contains(species, "Oak") || contains(species, "Beech") ||
        contains(species, "Chestnut") || contains(species, "Hickory")) {
        p.emerge = 104;
        p.leafoutFull = 145;
        p.fallStart = 265;
        p.fallPeak = 300;
        p.senesce = 330;
        p.fallColour = "#b85a20";
    }
    return p;
}

inline State evaluate(std::string_view species, double authoredDay) {
    State s;
    if (!(authoredDay > 0.0)) {
        return s;
    }
    const int day = std::clamp(static_cast<int>(std::lround(authoredDay)), 1, 365);
    const Profile p = profileFor(species);
    s.active = true;
    s.day = day;
    s.evergreen = p.evergreen;
    s.fallColour = p.fallColour;

    const bool before = day < p.emerge;
    s.resting = !p.evergreen && (before || day >= p.senesce);
    s.leafFrac = p.evergreen ? 1.0 : s.resting ? 0.0 : ramp(day, p.emerge, p.leafoutFull);
    if (!p.evergreen) {
        s.leafFrac *= 1.0 - std::pow(ramp(day, p.fallPeak, p.senesce), 3.0);
    }
    s.fall = p.evergreen ? 0.0 : ramp(day, p.fallStart, p.fallPeak);
    s.flush = p.evergreen ? 1.0 : s.resting ? 0.0 : ramp(day, p.emerge, p.leafoutFull);
    if (p.evergreen) {
        s.stage = "evergreen";
    } else if (s.resting) {
        s.stage = "winter";
    } else if (day < p.leafoutFull) {
        s.stage = "emerging";
    } else if (day >= p.fallStart) {
        s.stage = "fall";
    }
    return s;
}

} // namespace Vegetation::Season
