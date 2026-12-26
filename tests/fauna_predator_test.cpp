#include "PredatorHunt.h"

#include "AnimalSpecies.h"
#include "LiveWorld/ChangeLedger.h"

#include <cstdlib>
#include <iostream>
#include <string>

using namespace Fauna::Animals;

namespace {

int g_checks = 0;
void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/animals";
    AnimalSpecies wolf, fox, boar;
    std::string err;
    require(loadAnimalSpeciesFile(dir + "/wolf.json", wolf, err), "load wolf: " + err);
    require(loadAnimalSpeciesFile(dir + "/fox.json", fox, err), "load fox: " + err);
    require(loadAnimalSpeciesFile(dir + "/boar.json", boar, err), "load boar: " + err);
    require(wolf.look.tail_m > 0.3f && fox.look.coat.x > 0.5f && boar.mass_kg > 80.0f,
            "P5 species look loaded");

    HuntSettings hs;
    require(!hs.attack_player, "P5#3 attack_player defaults to false");

    // P5#1: 1000 chases x 5 seeds -> capture rate strictly in 10%..35%.
    const uint64_t seeds[] = {1, 7, 42, 99, 2026};
    for (uint64_t seed : seeds) {
        int kills = 0;
        LiveWorld::ChangeLedger ledger;
        for (uint32_t i = 0; i < 1000; ++i) {
            const LiveWorld::EntityKey pk{wolf.source_id, {static_cast<int32_t>(i % 16), 0}, i + 1};
            if (simulateChase(seed, i, wolf.flee_mps, 11.5f, pk, &ledger, 10.0, hs)) {
                ++kills;
                require(ledger.holds(pk, LiveWorld::ChangeKind::Removed, 10.0),
                        "P5#2 kill recorded in ChangeLedger");
            }
        }
        const float rate = static_cast<float>(kills) / 10.0f;
        std::cout << "  INFO P5#1 seed=" << seed << " kill_rate=" << rate << "%\n";
        require(rate >= 10.0f && rate <= 35.0f, "P5#1 kill rate must be in 10%..35%");
    }

    std::cout << "PASS fauna_predator_test (" << g_checks << " checks)\n";
    return 0;
}
