#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <vector>

namespace BiomePopulation {
using Json = nlohmann::json;
struct Cell {
    float x, y, z, slope, temperature, moisture;
    bool blocked, wet;
    float shore = 1e20f;
};

inline unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float unit(unsigned n) {
    return float(mix(n) >> 8) / 16777216.f;
}

inline void require(bool ok, const std::string& message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

struct Species {
    std::string name, layer;
    float cold, warm, dry, moist, steep, low, high, distance, density;
    Json parameters;
    std::vector<int> sites;
    Json stats;
};

inline int integer(const Json& config, const char* key, int fallback, int lo, int hi) {
    auto value = config.value(key, Json(fallback));
    require(value.is_number_integer() && value >= lo && value <= hi,
            std::string("Check integer range for ") + key);
    return value.get<int>();
}

inline std::vector<Species> parse(const Json& profiles) {
    require(profiles.is_array() && profiles.size() <= 32 && !profiles.empty(),
            "Provide 1 to 32 species profiles.");
    std::set<std::string> seen;
    std::vector<Species> result;
    for (const auto& p : profiles) {
        Species s{};
        s.name = p.at("species").get<std::string>();
        s.layer = p.at("layer").get<std::string>();
        require(!s.name.empty() && seen.insert(s.name).second, "Empty or duplicate species.");
        require(s.layer == "tree" || s.layer == "shade" || s.layer == "dwarf" ||
                s.layer == "shrub", "Unknown layer for " + s.name);
        s.cold = p.at("temperature").at(0);
        s.warm = p.at("temperature").at(1);
        s.dry = p.at("moisture").at(0);
        s.moist = p.at("moisture").at(1);
        s.steep = p.at("slope_max");
        s.low = p.value("min_y", -1e6f);
        s.high = p.value("max_y", 1e6f);
        s.distance = p.value("shore_m", 1e19f);
        s.density = p.at("probability");
        s.parameters = p.value("parameters", Json::object());
        require(s.cold <= s.warm && s.dry >= 0 && s.dry <= s.moist && s.moist <= 1 &&
                s.steep >= 0 && s.steep <= 90 && s.low <= s.high && s.distance >= 0 &&
                s.density >= 0 && s.density <= 1 && s.parameters.is_object(),
                "Invalid ranges for " + s.name);
        result.push_back(std::move(s));
    }
    return result;
}

// Fixed traversal, jittered sites. Distances are in world metres on a square lattice.
inline void shoreline(std::vector<Cell>& cells, int n, float step) {
    for (int dir : {1, -1}) {
        for (int i = dir > 0 ? 0 : n*n-1; i >= 0 && i < n*n; i += dir) {
            auto& c = cells[i];
            if (c.wet) {
                c.shore = 0;
            }
            for (int dx : {-1, 0, 1}) {
                if (i%n + dx < 0 || i%n + dx >= n) {
                    continue;
                }
                int j = i - dir*n + dx;
                if (j >= 0 && j < n*n) {
                    c.shore = std::min(c.shore, cells[j].shore + step * (dx ? 1.414214f : 1));
                }
            }
            if (i%n - dir >= 0 && i%n - dir < n) {
                c.shore = std::min(c.shore, cells[i-dir].shore + step);
            }
        }
    }
}

inline void plan(std::vector<Species>& species, const std::vector<Cell>& cells, int n,
                 float step, float treeline, unsigned seed, int limit) {
    std::vector<int> order(cells.size());
    std::iota(order.begin(), order.end(), 0);
    for (unsigned i = unsigned(order.size()); i > 1; --i) {
        std::swap(order[i-1], order[mix(seed+i)%i]);
    }
    std::vector<bool> occupied(cells.size()), shade(cells.size());
    int used = 0;
    for (bool canopy : {true, false}) {
        for (auto& s : species) {
            if ((s.layer == "tree") != canopy) {
                continue;
            }
            std::map<std::string, int> reasons;
            int suitable = 0;
            float low = 1e30f, high = -1e30f, gentle = 90, steep = 0;
            unsigned salt = seed;
            for (unsigned char ch : s.name) {
                salt = mix(salt ^ ch);
            }
            for (int i : order) {
                const auto& c = cells[i];
                const char* why = nullptr;
                if (c.blocked || c.wet) {
                    why = "excluded";
                } else if (c.y > treeline && s.layer != "dwarf") {
                    why = "treeline";
                } else if (c.y < s.low || c.y > s.high) {
                    why = "height";
                } else if (c.slope > s.steep) {
                    why = "slope";
                } else if (c.temperature < s.cold || c.temperature > s.warm) {
                    why = "temperature";
                } else if (c.moisture < s.dry || c.moisture > s.moist) {
                    why = "moisture";
                } else if (c.shore > s.distance && s.distance < 1e19f) {
                    why = "shore";
                } else if (s.layer == "shade" && !shade[i]) {
                    why = "no_canopy";
                }
                if (why) {
                    ++reasons[why];
                    continue;
                }
                ++suitable;
                low = std::min(low, c.y);
                high = std::max(high, c.y);
                gentle = std::min(gentle, c.slope);
                steep = std::max(steep, c.slope);
                if (occupied[i] || used >= limit || unit(salt+i) >= s.density) {
                    ++reasons[occupied[i] ? "occupied" : used >= limit ? "limit" : "density"];
                    continue;
                }
                s.sites.push_back(i);
                occupied[i] = true;
                ++used;
                if (canopy) {
                    for (int z = std::max(0, i/n-1); z <= std::min(n-1, i/n+1); ++z) {
                        for (int x = std::max(0, i%n-1); x <= std::min(n-1, i%n+1); ++x) {
                            shade[z*n+x] = true;
                        }
                    }
                }
            }
            s.stats = {{"species", s.name}, {"suitable_m2", suitable * step * step},
                       {"count", s.sites.size()}, {"rejected", reasons},
                       {"selected_by", s.layer}, {"height_m", nullptr}, {"slope_deg", nullptr}};
            if (suitable) {
                s.stats["height_m"] = {low, high};
                s.stats["slope_deg"] = {gentle, steep};
            }
        }
    }
}

inline bool shouldCreate(const Species& s, bool exists) {
    return !exists && !s.sites.empty();
}
} // namespace BiomePopulation
