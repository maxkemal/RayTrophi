#include "Fauna/AnimalWorld.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main() {
    std::ifstream file("RayTrophiStudio/assets/fauna/animals/hare.json");
    const std::string json(std::istreambuf_iterator<char>{file}, {});
    auto world = Fauna::makeAnimalWorld();
    std::string error;
    if (!world->setSpecies(json, error) || !world->enableSpecies("animal.hare", true)) {
        std::cerr << error;
        return 1;
    }
    Fauna::AnimalSettings settings;
    settings.seed = 101;
    settings.density = 8.f;
    settings.region_m = 120.f;
    world->configure(settings);
    LiveWorld::FixedEnvironment environment;
    environment.values.ground_y = LiveWorld::Reading::of(0.f);
    Fauna::AnimalInput input;
    input.environment = &environment;
    world->advance(input);
    if (world->poses().empty()) return 2;
    const auto key = world->poses().front().key;
    LiveWorld::ChangeLedger ledger;
    const auto removed = LiveWorld::ChangeKind::Removed;
    if (!world->birdStrike(key, 55.f, ledger, 1.) || ledger.holds(key, removed, 1.)) return 3;
    const auto bytes = world->snapshot();
    if (!world->restore(bytes)) return 4;
    if (!world->birdStrike(key, 55.f, ledger, 2.) || !ledger.holds(key, removed, 2.)) return 5;
    if (world->birdStrike(key, 55.f, ledger, 3.)) return 6;
    std::cout << "PASS bird damage, restore, removal and dead target rejection\n";
}
