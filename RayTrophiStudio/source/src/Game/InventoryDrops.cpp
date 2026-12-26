#include "Game/InventoryHost.h"
#include <cmath>

namespace Game {
Inventory *InventoryHost::findInventory(const std::string &name) {
    if (name.empty() || name == "player")
        return &inventory_;
    const auto it = inventories_.find(name);
    return it == inventories_.end() ? nullptr : &it->second;
}
Inventory &InventoryHost::namedInventory(const std::string &name) {
    if (name.empty() || name == "player")
        return inventory_;
    auto [it, inserted] = inventories_.try_emplace(name);
    if (inserted) {
        std::string ignored;
        it->second.configure(32, 0.0, ignored);
    }
    return it->second;
}

void InventoryHost::setWorldCallbacks(SpawnFn spawn, DespawnFn despawn, RecordChangeFn record) {
    spawn_ = std::move(spawn);
    despawn_ = std::move(despawn);
    record_change_ = std::move(record);
}
bool InventoryHost::pickup(const std::string &handle, const std::string &item, int amount,
                           std::string &error, const nlohmann::json &plant_key) {
    const auto drop = drops_.find(handle);
    if (drop == drops_.end() ? amount != 1
                             : (drop->second.item != item || drop->second.count != amount)) {
        error = "world_stack_mismatch";
        return false;
    }
    auto next = inventory_;
    int added = 0;
    if (!next.add(catalog_, item, amount, &added, error))
        return false;
    if (!plant_key.is_null()) {
        if (!handle.empty() || !record_change_ ||
            !record_change_({{"key", plant_key}, {"kind", "removed"}}, error))
            return false;
    } else if (!despawn_ || !despawn_(handle, error)) {
        return false;
    }
    drops_.erase(handle);
    inventory_ = std::move(next);
    return true;
}
bool InventoryHost::drop(const std::string &item, int amount, const nlohmann::json &at,
                         std::string &handle, std::string &error) {
    if (!spawn_) {
        error = "world_spawn_unavailable";
        return false;
    }
    int removed = 0;
    if (!inventory_.remove(catalog_, item, amount, &removed, error))
        return false;
    InventoryWorldItem world{{}, catalog_.find(item)->world_source, amount};
    if (!spawn_(world, at, error)) {
        int ignored = 0;
        inventory_.add(catalog_, item, removed, &ignored, error);
        return false;
    }
    handle = world.handle;
    drops_[handle] = {handle, item, removed, at};
    return true;
}
nlohmann::json InventoryHost::save() const {
    nlohmann::json result{{"inventory", inventory_.save()},
                          {"containers", nlohmann::json::object()}};
    for (const auto &entry : inventories_)
        result["containers"][entry.first] = entry.second.save();
    result["definitions"] = nlohmann::json::array();
    for (const auto &[id, def] : catalog_.items()) {
        result["definitions"].push_back({{"id", id},
                                         {"max_stack", def.max_stack},
                                         {"weight_kg", def.unit_weight},
                                         {"world_source", def.world_source}});
    }
    result["drops"] = nlohmann::json::array();
    if (pending()) {
        result["drops"] = pending_;
    } else {
        for (const auto &[handle, row] : drops_)
            result["drops"].push_back({{"item", row.item}, {"count", row.count}, {"at", row.at}});
        for (const auto &row : unplaced_)
            result["drops"].push_back(row);
    }
    return result;
}
bool InventoryHost::load(const nlohmann::json &value, std::string &error) {
    auto next = *this;
    if (!next.parse(value, error)) return false;
    *this = std::move(next);
    return true;
}
bool InventoryHost::parse(const nlohmann::json &value, std::string &error) {
    if (!value.is_object() || !value.contains("inventory")) {
        error = "invalid_inventory_host_document";
        return false;
    }
    if (value.contains("definitions") && !catalog_.load(value["definitions"], error))
        return false;
    if (!inventory_.load(catalog_, value["inventory"], error))
        return false;
    pending_ = value.value("drops", nlohmann::json::array());
    if (!pending_.is_array() || pending_.size() > 100000) {
        error = "invalid_inventory_drops";
        return false;
    }
    for (const auto &row : pending_) {
        if (!row.is_object() || !row.contains("item") || !row.at("item").is_string() ||
            !catalog_.find(row.at("item").get<std::string>()) || !row.contains("count") ||
            !row.at("count").is_number_integer() || row.at("count") < 1 ||
            row.at("count") > 1000000 || !row.contains("at") || !row.at("at").is_array() ||
            row.at("at").size() != 3) {
            error = "invalid_inventory_drop";
            return false;
        }
        for (const auto &axis : row.at("at")) {
            if (!axis.is_number() || !std::isfinite(axis.get<float>())) {
                error = "invalid_drop_position";
                return false;
            }
        }
    }
    inventories_.clear();
    if (value.contains("containers")) {
        if (!value["containers"].is_object()) {
            error = "containers_must_be_object";
            return false;
        }
        std::map<std::string, Inventory> next;
        for (const auto &entry : value["containers"].items()) {
            if (!entry.value().is_object() ||
                !next[entry.key()].load(catalog_, entry.value(), error))
                return false;
        }
        inventories_ = std::move(next);
    }
    return true;
}
bool InventoryHost::restoreDrops(std::string &error) {
    if (!pending()) return true;
    if ((!pending_.empty() && !spawn_) || (!drops_.empty() && !despawn_)) {
        error = "world_callbacks_unavailable";
        return false;
    }
    decltype(drops_) replacements;
    auto unplaced = nlohmann::json::array();
    std::string ignored;
    for (const auto &row : pending_) {
        const auto item = row.at("item").get<std::string>();
        const int count = row.at("count").get<int>();
        InventoryWorldItem spawned{{}, catalog_.find(item)->world_source, count, row.at("at")};
        if (!spawn_(spawned, spawned.at, error)) {
            // One missing source must not lock the whole inventory.
            unplaced.push_back(row);
            continue;
        }
        replacements[spawned.handle] = {spawned.handle, item, count, row.at("at")};
    }
    for (const auto &[handle, drop] : drops_)
        if (!replacements.contains(handle)) despawn_(handle, ignored);
    drops_ = std::move(replacements);
    unplaced_ = std::move(unplaced);
    pending_ = nullptr;
    return true;
}
void InventoryHost::reset() {
    pending_ = nullptr;
    unplaced_ = nlohmann::json::array();
    catalog_.clear();
    inventory_ = {};
    inventories_.clear();
    drops_.clear();
}

} // namespace Game
