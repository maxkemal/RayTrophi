#include "Game/InventoryHost.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using Json = nlohmann::json;

namespace {

struct SpawnedDrop {
    Game::InventoryWorldItem item;
    Json at;
};

void require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    Game::InventoryHost host;
    std::string error;
    const Json definitions = Json::array({
        {{"id", "item.wood_branch"},
         {"max_stack", 20},
         {"weight_kg", 0.4},
         {"world_source", "WoodBranch"}},
    });
    require(host.catalog().load(definitions, error), "load item definitions");
    require(host.inventory().configure(8, 100.0, error), "configure player inventory");

    int added = 0;
    require(host.inventory().add(host.catalog(), "item.wood_branch", 3, &added, error),
            "seed inventory");
    require(added == 3, "seed exact count");

    std::vector<SpawnedDrop> spawned;
    host.setWorldCallbacks(
        [&](Game::InventoryWorldItem &item, const Json &at, std::string &) {
            item.handle = "drop.e4.1";
            spawned.push_back({item, at});
            return true;
        },
        [](const std::string &, std::string &) { return true; });

    const Json at = {12.5, 4.0, -7.25};
    std::string handle;
    require(host.drop("item.wood_branch", 2, at, handle, error), "drop stack");
    require(handle == "drop.e4.1", "drop handle returned");

    const Json saved = host.save();
    require(saved.contains("drops") && saved["drops"].is_array(), "save includes drops array");
    require(saved["drops"].size() == 1, "save includes one drop");
    require(saved["drops"][0]["item"] == "item.wood_branch", "save drop item");
    require(saved["drops"][0]["count"] == 2, "save drop count");
    require(saved["drops"][0]["at"] == at, "save drop position");

    Game::InventoryHost restored;
    require(restored.load(saved, error), "load saved host");
    std::vector<SpawnedDrop> restoredDrops;
    restored.setWorldCallbacks(
        [&](Game::InventoryWorldItem &item, const Json &dropAt, std::string &) {
            item.handle = "drop.e4.restored";
            restoredDrops.push_back({item, dropAt});
            return true;
        },
        [](const std::string &, std::string &) { return true; });

    require(restored.restoreDrops(error), "restore queued drops");
    require(restoredDrops.size() == 1, "restore spawns one drop");
    require(restoredDrops[0].item.item == "WoodBranch", "restore world item source");
    require(restoredDrops[0].item.count == 2, "restore exact stack count");
    require(restoredDrops[0].at == at, "restore exact position");
    require(restored.restoreDrops(error), "restore is idempotent");
    require(restoredDrops.size() == 1, "restore does not spawn twice");

    // A drop whose source left the scene neither blocks the others nor gets lost.
    auto two = saved;
    two["drops"].push_back({{"item", "item.wood_branch"}, {"count", 1}, {"at", {1, 2, 3}}});
    Game::InventoryHost partial;
    require(partial.load(two, error), "load two drops");
    partial.setWorldCallbacks(
        [](Game::InventoryWorldItem &item, const Json &dropAt, std::string &e) {
            if (dropAt[0] == 1) { e = "missing_source"; return false; }
            item.handle = "drop.partial";
            return true;
        },
        [](const std::string &, std::string &) { return true; });
    require(partial.restoreDrops(error) && !partial.pending(), "missing source does not block");
    require(partial.save()["drops"].size() == 2, "missing drop is still saved");

    auto broken = saved;
    broken["drops"][0]["at"] = {1, 2};
    require(!restored.load(broken, error), "reject malformed position");
    require(restored.save() == saved, "failed load unchanged");
    restored.reset();
    require(restored.save()["drops"].empty(), "reset clears queued drops");
    std::cout << "PASS E4 inventory drops save/load/restore once\n";
    return 0;
}
