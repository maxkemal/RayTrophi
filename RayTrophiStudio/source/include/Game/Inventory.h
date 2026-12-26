#pragma once

#include "json.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace Game {

struct InventoryItem {
    std::string id;
    int count = 0;
};

struct InventoryItemDefinition {
    std::string id;
    int max_stack = 1;
    double unit_weight = 0.0;
    std::string world_source;
};

class InventoryCatalog {
  public:
    bool load(const nlohmann::json &items, std::string &error);
    void clear();
    const InventoryItemDefinition *find(const std::string &id) const;
    const std::unordered_map<std::string, InventoryItemDefinition> &items() const {
        return items_;
    }

  private:
    std::unordered_map<std::string, InventoryItemDefinition> items_;
};

class Inventory {
  public:
    bool configure(std::size_t capacity_slots, double max_weight, std::string &error);
    bool add(const InventoryCatalog &catalog, const std::string &id, int count,
             int *added, std::string &error);
    bool remove(const InventoryCatalog &catalog, const std::string &id, int count,
                int *removed, std::string &error);
    bool transferTo(const InventoryCatalog &catalog, Inventory &destination,
                    const std::string &id, int count, int *moved, std::string &error);
    int count(const std::string &id) const;
    double weight(const InventoryCatalog &catalog) const;
    std::size_t capacitySlots() const { return capacity_slots_; }
    double maxWeight() const { return max_weight_; }
    const std::vector<InventoryItem> &items() const { return items_; }
    void clear();

    nlohmann::json save() const;
    bool load(const InventoryCatalog &catalog, const nlohmann::json &value,
              std::string &error);

  private:
    std::vector<InventoryItem> items_;
    std::size_t capacity_slots_ = 32;
    double max_weight_ = 0.0;
};

} // namespace Game
