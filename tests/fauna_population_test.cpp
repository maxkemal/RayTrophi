#include "Fauna/Population.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace Fauna::Population;

namespace {

int g_checks = 0;

void require(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    std::vector<SpeciesDef> species = {
        {101, Role::Herbivore, 0.04f, 0.04f, 0.002f, 0.35f, 0.02f},
        {202, Role::Predator, 0.008f, 0.03f, 0.002f, 0.35f, 0.02f},
    };
    std::vector<RegionInput> regions = {{0, 0, 1000.0f, true}};

    // 1. N1#1: 1x30 days == 30x1 day.
    PopulationModel a, b;
    a.reset(1, species, regions);
    b.reset(1, species, regions);
    a.stepDays(30, regions);
    for (int d = 0; d < 30; ++d) {
        b.stepDays(1, regions);
    }
    require(std::fabs(a.state(0, 0).count - b.state(0, 0).count) < 1e-5f,
            "N1#1: 1x30 == 30x1 herbivore");
    require(std::fabs(a.state(0, 1).count - b.state(0, 1).count) < 1e-5f,
            "N1#1: 1x30 == 30x1 predator");
    std::cout << "  PASS N1#1 1x30 == 30x1\n";

    // 2. N1#2: 20 years stability (30%..130% carrying capacity).
    for (uint64_t seed : {1ull, 7ull, 42ull}) {
        PopulationModel m;
        m.reset(seed, species, regions);
        for (int y = 0; y < 20; ++y) {
            m.stepDays(365, regions);
            for (size_t s = 0; s < species.size(); ++s) {
                const auto& cs = m.state(0, s);
                require(cs.count >= cs.target * 0.29f && cs.count <= cs.target * 1.31f,
                        "N1#2: 20-year bounds");
            }
        }
    }
    std::cout << "  PASS N1#2 20-year predator/prey stability (3 seeds)\n";

    // 3. N1#3: Drought (grass x0.2 for 1 year) drops count, then recovers.
    PopulationModel dr;
    dr.reset(5, species, regions);
    dr.stepDays(100, regions);
    const float pre_drought = dr.state(0, 0).count;
    std::vector<RegionInput> dry = {{0, 0, 200.0f, true}};
    dr.stepDays(365, dry);
    const float during_drought = dr.state(0, 0).count;
    dr.stepDays(365, regions);
    const float post_drought = dr.state(0, 0).count;
    require(during_drought < pre_drought * 0.5f, "N1#3: drought reduces count");
    require(post_drought > during_drought * 2.0f, "N1#3: recovery after drought");
    std::cout << "  PASS N1#3 drought & recovery\n";

    // 4. N1#4: 1000 regions x 10 species, 1 day < 1 ms.
    std::vector<SpeciesDef> sp10;
    for (uint64_t i = 0; i < 10; ++i) {
        sp10.push_back({1000 + i, (i < 7) ? Role::Herbivore : Role::Predator,
                        0.02f, 0.03f, 0.002f, 0.3f, 0.02f});
    }
    std::vector<RegionInput> reg1000;
    reg1000.reserve(1000);
    for (int i = 0; i < 1000; ++i) {
        reg1000.push_back({i % 40, i / 40, 1000.0f, (i % 5) != 0});
    }
    PopulationModel big;
    big.reset(9, sp10, reg1000);
    const auto t0 = std::chrono::steady_clock::now();
    big.stepDays(1, reg1000);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "  INFO N1#4 1000x10 1 day = " << ms << " ms\n";
    require(ms < 1.0, "N1#4: 1000 regions x 10 species < 1 ms");
    std::cout << "  PASS N1#4 performance\n";

    // 5. N1b: saveState/loadState round-trip and corrupt-data rejection.
    const std::vector<uint8_t> saved = a.saveState();
    PopulationModel loaded;
    require(loaded.loadState(saved), "N1b: loadState valid snapshot");
    require(loaded.regionCount() == a.regionCount() && loaded.speciesCount() == a.speciesCount(),
            "N1b: dimensions match");
    require(std::fabs(loaded.state(0, 0).count - a.state(0, 0).count) < 1e-6f,
            "N1b: herbivore count restored");
    require(std::fabs(loaded.state(0, 1).count - a.state(0, 1).count) < 1e-6f,
            "N1b: predator count restored");
    if (!saved.empty()) {
        std::vector<uint8_t> bad = saved;
        bad.pop_back();
        require(!loaded.loadState(bad), "N1b: truncated snapshot rejected");
        require(std::fabs(loaded.state(0, 0).count - a.state(0, 0).count) < 1e-6f,
                "N1b: state untouched on failure");
    }
    std::cout << "  PASS N1b saveState/loadState & corruption guard\n";

    std::cout << "PASS fauna_population_test (" << g_checks << " checks)\n";
    return 0;
}
