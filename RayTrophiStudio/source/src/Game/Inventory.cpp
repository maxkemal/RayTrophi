#include "Game/Inventory.h"

#include <cmath>
#include <limits>

namespace Game {
namespace {
bool positiveInt(const nlohmann::json &v) {
    return v.is_number_integer() && v > 0 && v <= 1000000;
}
}

bool InventoryCatalog::load(const nlohmann::json &items, std::string &error) {
    if (!items.is_array()) { error = "items_must_be_array"; return false; }
    std::unordered_map<std::string, InventoryItemDefinition> next;
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto &value = items[i];
        if (!value.is_object() || !value.contains("id") || !value["id"].is_string() ||
            value["id"].get<std::string>().empty()) {
            error = "items[" + std::to_string(i) + "].id_invalid"; return false;
        }
        InventoryItemDefinition item{value["id"].get<std::string>(), 1, 0.0};
        if (value.contains("max_stack") && !positiveInt(value["max_stack"])) {
            error = "items[" + std::to_string(i) + "].max_stack_invalid"; return false;
        }
        if (value.contains("weight") && (!value["weight"].is_number() ||
            !std::isfinite(value["weight"].get<double>()) || value["weight"].get<double>() < 0.0)) {
            error = "items[" + std::to_string(i) + "].weight_invalid"; return false;
        }
        if (value.contains("max_stack")) item.max_stack = value["max_stack"].get<int>();
        if (value.contains("weight")) item.unit_weight = value["weight"].get<double>();
        if (value.contains("weight_kg")) {
            if (!value["weight_kg"].is_number() || value["weight_kg"] < 0 ||
                !std::isfinite(value["weight_kg"].get<double>())) {
                error = "invalid_weight_kg";
                return false;
            }
            item.unit_weight = value["weight_kg"].get<double>();
        }
        if (value.contains("world_source") && !value["world_source"].is_string()) {
            error = "invalid_world_source";
            return false;
        }
        item.world_source = value.value("world_source", item.id);
        if (!next.emplace(item.id, item).second) { error = "duplicate_item:" + item.id; return false; }
    }
    items_ = std::move(next); return true;
}

void InventoryCatalog::clear() { items_.clear(); }
const InventoryItemDefinition *InventoryCatalog::find(const std::string &id) const {
    const auto it = items_.find(id); return it == items_.end() ? nullptr : &it->second;
}

bool Inventory::configure(std::size_t slots, double max_weight, std::string &error) {
    if (max_weight < 0.0 || !std::isfinite(max_weight)) { error = "invalid_max_weight"; return false; }
    if (items_.size() > slots) { error = "capacity_below_existing_items"; return false; }
    if (slots > 4096) { error = "slot_limit"; return false; }
    capacity_slots_ = slots; max_weight_ = max_weight; return true;
}

double Inventory::weight(const InventoryCatalog &catalog) const {
    double total = 0.0;
    for (const auto &item : items_) if (const auto *def = catalog.find(item.id)) total += def->unit_weight * item.count;
    return total;
}
int Inventory::count(const std::string &id) const {
    int total = 0;
    for (const auto &item : items_) if (item.id == id) total += item.count;
    return total;
}

bool Inventory::add(const InventoryCatalog &catalog, const std::string &id, int amount,
                    int *added, std::string &error) {
    if (added) *added = 0;
    const auto *def = catalog.find(id);
    if (!def || amount <= 0) { error = !def ? "unknown_item:" + id : "count_must_be_positive"; return false; }
    if (max_weight_ > 0.0 && weight(catalog) + def->unit_weight * amount > max_weight_ + 1e-9) {
        error = "weight_capacity"; return false;
    }
    const auto before = items_;
    int remaining = amount;
    for (auto &item : items_) {
        if (item.id != id || item.count >= def->max_stack) continue;
        const int room = def->max_stack - item.count, take = std::min(room, remaining);
        item.count += take; remaining -= take; if (added) *added += take; if (!remaining) return true;
    }
    while (remaining > 0 && items_.size() < capacity_slots_) {
        const int take = std::min(def->max_stack, remaining);
        items_.push_back({id, take}); remaining -= take; if (added) *added += take;
    }
    if (remaining) { items_ = before; if (added) *added = 0; error = "inventory_full"; return false; }
    return true;
}

bool Inventory::remove(const InventoryCatalog &, const std::string &id, int amount,
                       int *removed, std::string &error) {
    if (removed) *removed = 0;
    if (amount <= 0) { error = "count_must_be_positive"; return false; }
    if (count(id) < amount) { error = "insufficient_item:" + id; return false; }
    int left = amount;
    for (auto it = items_.begin(); it != items_.end() && left;) {
        if (it->id != id) { ++it; continue; }
        const int take = std::min(left, it->count); it->count -= take; left -= take;
        if (removed) *removed += take; if (!it->count) it = items_.erase(it); else ++it;
    }
    return true;
}

bool Inventory::transferTo(const InventoryCatalog &catalog, Inventory &destination,
                           const std::string &id, int amount, int *moved, std::string &error) {
    if (moved) *moved = 0;
    if (&destination == this || amount < 1 || count(id) < amount) {
        error = "invalid_transfer";
        return false;
    }
    int accepted = 0;
    if (!destination.add(catalog, id, amount, &accepted, error) || accepted != amount) {
        if (accepted) { int ignored = 0; destination.remove(catalog, id, accepted, &ignored, error); }
        if (error.empty()) error = "destination_full"; return false;
    }
    if (!remove(catalog, id, amount, moved, error)) {
        int ignored = 0; destination.remove(catalog, id, accepted, &ignored, error); return false;
    }
    return true;
}

void Inventory::clear() { items_.clear(); }
nlohmann::json Inventory::save() const {
    nlohmann::json result{{"capacity_slots", capacity_slots_}, {"max_weight", max_weight_}, {"items", nlohmann::json::array()}};
    for (const auto &item : items_) result["items"].push_back({{"id", item.id}, {"count", item.count}});
    return result;
}
bool Inventory::load(const InventoryCatalog &catalog, const nlohmann::json &value, std::string &error) {
    if (!value.is_object() || !value.contains("capacity_slots") || !value.contains("items") ||
        !value["capacity_slots"].is_number_unsigned() || !value["items"].is_array()) {
        error = "invalid_inventory_document"; return false;
    }
    Inventory next; next.capacity_slots_ = value["capacity_slots"].get<std::size_t>();
    if (next.capacity_slots_ > 4096 || (value.contains("max_weight") &&
        (!value["max_weight"].is_number() || value["max_weight"] < 0))) {
        error = "invalid_capacity";
        return false;
    }
    next.max_weight_ = value.value("max_weight", 0.0);
    for (const auto &item : value["items"]) {
        if (!item.is_object() || !item.contains("id") || !item.contains("count") ||
            !item["id"].is_string() || !positiveInt(item["count"])) { error = "invalid_inventory_item"; return false; }
        int added = 0; if (!next.add(catalog, item["id"].get<std::string>(), item["count"].get<int>(), &added, error) || added != item["count"].get<int>()) return false;
    }
    *this = std::move(next); return true;
}
} // namespace Game
