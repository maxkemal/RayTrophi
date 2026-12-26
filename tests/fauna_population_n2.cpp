#include "Fauna/Population.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace Fauna::Population;

int main(int argc, char** argv) {
    const std::string csv_path = argc > 1 ? argv[1] : "";
    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path, std::ios::binary);
        csv << "region,seed,year,species_idx,count,target\n";
    }

    struct RegionType {
        const char* name;
        float grass_kg;
        bool has_water;
    };
    const RegionType regions_def[4] = {
        {"forest", 1200.0f, true},
        {"meadow", 1800.0f, true},
        {"mountain", 700.0f, true},
        {"wetland", 1500.0f, true},
    };
    const uint64_t seeds[5] = {1, 7, 42, 99, 2026};
    const std::vector<SpeciesDef> species = {
        {101, Role::Herbivore, 0.04f, 0.04f, 0.002f, 0.35f, 0.02f}, // roe/red deer
        {102, Role::Herbivore, 0.05f, 0.045f, 0.002f, 0.35f, 0.02f}, // hare/squirrel
        {103, Role::Herbivore, 0.03f, 0.035f, 0.002f, 0.35f, 0.02f}, // mountain goat
        {201, Role::Predator, 0.008f, 0.03f, 0.002f, 0.35f, 0.02f}, // wolf/bear
    };

    int checks = 0;
    for (const auto& rt : regions_def) {
        const std::vector<RegionInput> regs = {{0, 0, rt.grass_kg, rt.has_water}};
        for (uint64_t seed : seeds) {
            PopulationModel m;
            m.reset(seed, species, regs);
            for (int year = 1; year <= 20; ++year) {
                m.stepDays(365, regs);
                for (size_t s = 0; s < species.size(); ++s) {
                    const CellState& cs = m.state(0, s);
                    ++checks;
                    if (cs.count <= 0.0f || cs.count > cs.target * 1.30f + 1e-3f) {
                        std::cerr << "FAIL N2 " << rt.name << " seed=" << seed
                                  << " year=" << year << " sp=" << s
                                  << " count=" << cs.count << " target=" << cs.target << "\n";
                        return 1;
                    }
                    if (csv.is_open()) {
                        csv << rt.name << ',' << seed << ',' << year << ',' << s << ','
                            << cs.count << ',' << cs.target << '\n';
                    }
                }
            }
        }
    }
    std::cout << "PASS N2 balance (4 regions x 5 seeds x 20 years, checks=" << checks << ")\n";
    return 0;
}
