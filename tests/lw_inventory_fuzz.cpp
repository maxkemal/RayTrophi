#include "Game/Inventory.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using Json = nlohmann::json;

namespace {

uint64_t nextRng(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

void require(bool ok, const char* msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    Game::InventoryCatalog catalog;
    std::string error;
    const Json defs = Json::array({
        {{"id", "item.wood_branch"}, {"max_stack", 10}, {"weight_kg", 0.4}, {"world_source", "WoodBranch"}},
        {{"id", "item.wild_berry"}, {"max_stack", 20}, {"weight_kg", 0.05}, {"world_source", "WildBerry"}},
        {{"id", "item.flint_stone"}, {"max_stack", 5}, {"weight_kg", 0.25}, {"world_source", "FlintStone"}},
    });
    require(catalog.load(defs, error), "catalog load");

    Game::Inventory a;
    Game::Inventory b;
    require(a.configure(64, 500.0, error), "configure a");
    require(b.configure(64, 500.0, error), "configure b");

    const std::vector<std::string> ids = {"item.wood_branch", "item.wild_berry", "item.flint_stone"};
    int added = 0;
    require(a.add(catalog, ids[0], 100, &added, error) && added == 100, "seed wood");
    require(a.add(catalog, ids[1], 150, &added, error) && added == 150, "seed berry");
    require(a.add(catalog, ids[2], 80, &added, error) && added == 80, "seed flint");

    const int expected_total[3] = {100, 150, 80};
    uint64_t rng = 0xC0FFEE123456789ull;
    int ops_ok = 0;

    // 100,000 random atomic transfers between a and b: total item count MUST be conserved!
    for (int i = 0; i < 100000; ++i) {
        const size_t idx = static_cast<size_t>(nextRng(rng) % 3);
        const int amount = static_cast<int>((nextRng(rng) % 12) + 1);
        const bool a_to_b = (nextRng(rng) & 1ull) == 0ull;
        int moved = 0;
        Game::Inventory& src = a_to_b ? a : b;
        Game::Inventory& dst = a_to_b ? b : a;
        if (src.transferTo(catalog, dst, ids[idx], amount, &moved, error)) {
            require(moved == amount, "atomic transfer moved exact amount");
            ++ops_ok;
        } else {
            require(!error.empty(), "failed transfer provides error reason");
        }
    }

    for (size_t i = 0; i < 3; ++i) {
        const int total = a.count(ids[i]) + b.count(ids[i]);
        require(total == expected_total[i], "item count conserved across 100k transfers");
    }

    // Round-trip save/load conservation.
    const Json saved = a.save();
    Game::Inventory restored;
    require(restored.load(catalog, saved, error), "save/load valid");
    for (size_t i = 0; i < 3; ++i) {
        require(restored.count(ids[i]) == a.count(ids[i]), "save/load preserves exact counts");
    }

    std::cout << "PASS E3a inventory 100k transfers conserved (ok=" << ops_ok << ")\n";
    return 0;
}
