#pragma once

#include "Api/RtApiResult.h"
#include "Game/Inventory.h"

#include <functional>
#include <map>
#include <string>

namespace Game {

class ModuleRegistry;

struct InventoryWorldItem {
    std::string handle;
    std::string item;
    int count = 1;
    nlohmann::json at;
};

class InventoryHost {
  public:
    using SpawnFn =
        std::function<bool(InventoryWorldItem &, const nlohmann::json &, std::string &)>;
    using DespawnFn = std::function<bool(const std::string &, std::string &)>;
    using RecordChangeFn = std::function<bool(const nlohmann::json &, std::string &)>;

    InventoryCatalog &catalog() {
        return catalog_;
    }
    Inventory &inventory() {
        return inventory_;
    }
    const Inventory &inventory() const {
        return inventory_;
    }
    Inventory *findInventory(const std::string &name);
    Inventory &namedInventory(const std::string &name);
    const std::map<std::string, Inventory> &inventories() const {
        return inventories_;
    }
    void setWorldCallbacks(SpawnFn spawn, DespawnFn despawn, RecordChangeFn record = {});
    bool pickup(const std::string &handle, const std::string &item, int count, std::string &error,
                const nlohmann::json &plant_key = {});
    bool drop(const std::string &item, int count, const nlohmann::json &at, std::string &handle,
              std::string &error);
    nlohmann::json save() const;
    bool load(const nlohmann::json &value, std::string &error);
    bool restoreDrops(std::string &error);
    bool pending() const { return pending_.is_array(); }
    void reset();

  private:
    InventoryCatalog catalog_;
    Inventory inventory_;
    std::map<std::string, Inventory> inventories_;
    std::map<std::string, InventoryWorldItem> drops_;
    nlohmann::json pending_;
    // Drops whose world object is not in this scene: kept and saved, tried again on load.
    nlohmann::json unplaced_ = nlohmann::json::array();
    bool parse(const nlohmann::json &value, std::string &error);
    SpawnFn spawn_;
    DespawnFn despawn_;
    RecordChangeFn record_change_;
};

InventoryHost &inventoryHost();
bool restoreInventoryProgress(const nlohmann::json &world, bool defer, std::string &error);
bool ensureInventoryDefinitions(std::string &error);
void registerInventoryGameModule(Game::ModuleRegistry &registry);

} // namespace Game
