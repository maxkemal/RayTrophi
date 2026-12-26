// Standalone C++20, pass assets/vegetation/biome_profiles.json as argv[1].
#include "../../RayTrophiStudio/source/src/Vegetation/BiomePopulation.h"
#include <cassert>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    using namespace BiomePopulation;
    assert(argc == 2);
    Json profiles;
    std::ifstream(argv[1]) >> profiles;
    auto run = [&](Cell site, int limit, bool water = false) {
        std::vector<Cell> cells(1024, site);
        if (water) {
            for (int i = 0; i < 32; ++i) {
                cells[i].wet = true;
                cells[i+32].blocked = true;
            }
        }
        shoreline(cells, 32, 4);
        auto species = parse(profiles);
        plan(species, cells, 32, 4, 100, 42, limit);
        int count = 0;
        for (const auto& s : species) {
            count += int(s.sites.size());
            for (int i : s.sites) {
                assert(!cells[i].blocked && !cells[i].wet);
                if (s.distance < 1e19f) {
                    assert(cells[i].shore <= s.distance);
                }
            }
        }
        assert(count <= limit);
        return species;
    };
    Cell warm{0, 10, 0, 8, 23, .8f, false, false};
    auto a = run(warm, 1024, true);
    auto b = run(warm, 1024, true);
    assert(!a[0].sites.empty() && !a[1].sites.empty() && !a[3].sites.empty());
    assert(a[2].sites.empty() && a[4].sites.empty());
    assert(run(warm, 1024)[0].sites.empty());
    assert(run(warm, 5)[1].sites.size() == 5);
    std::set<std::string> groups{"manual"};
    for (int pass : {0, 1}) {
        int created = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            auto& plant = a[i];
            assert(plant.sites == b[i].sites);
            if (shouldCreate(plant, groups.count(plant.name))) {
                groups.insert(plant.name);
                ++created;
            }
        }
        assert(created == (pass ? 0 : 3));
    }
    Cell cold{0, 10, 0, 5, -4, .22f, false, false};
    auto c = run(cold, 1024);
    assert(!c[2].sites.empty() && c[1].sites.empty());
    cold.y = 101;
    auto high = run(cold, 1024);
    assert(high[2].sites.empty() && !high[4].sites.empty());
    cold.slope = 65;
    for (auto& s : run(cold, 1024)) {
        assert(s.sites.empty());
    }
    std::cout << "PASS warm, dry/cold, slope, treeline, shade, shore, masks, limit, repeat\n";
}
