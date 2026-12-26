#include "Api/RtApiInventory.h"
#include "Api/RtApiWorldEntities.h"
#include "Game/InventoryHost.h"

namespace rtapi {
namespace {
using json = nlohmann::json;
Result bad(json &out, const char *e) {
    out = {{"code", e}};
    return Result::fail(e);
}
} // namespace

Result inventoryLoadDefinitions(const json &request, json &out) {
    if (!request.is_object() || !request.contains("items"))
        return bad(out, "items_required");
    std::string error;
    auto next = Game::inventoryHost();
    auto document = next.save();
    document["definitions"] = request["items"];
    if (!next.load(document, error) || !next.restoreDrops(error))
        return Result::fail(error);
    Game::inventoryHost() = std::move(next);
    out = {{"count", Game::inventoryHost().catalog().items().size()}};
    return Result::success();
}
Result inventorySave(json &out) {
    out = Game::inventoryHost().save();
    return Result::success();
}

void bindInventoryWorldCallbacks() {
    Game::inventoryHost().setWorldCallbacks(
        [](Game::InventoryWorldItem &item, const json &at, std::string &error) {
            json request{{"items", json::array({{{"source", item.item}, {"at", at}}})}};
            json out;
            const Result result = worldSpawn(request, out);
            if (!result.ok) {
                error = result.error;
                return false;
            }
            if (out.contains("items") && out["items"].is_array() && !out["items"].empty())
                item.handle = out["items"][0].value("handle", std::string());
            return !item.handle.empty() || (error = "world_spawn_missing_handle", false);
        },
        [](const std::string &handle, std::string &error) {
            json out;
            const Result result = worldDespawn({{"handles", json::array({handle})}}, out);
            if (!result.ok || out.value("removed", 0) != 1) {
                error = result.ok ? "unknown_spawn_handle" : result.error;
                return false;
            }
            return true;
        },
        [](const json &request, std::string &error) {
            json out;
            const Result result = worldTakePlant(request, out);
            if (!result.ok)
                error = result.error;
            return result.ok;
        });
}

Result inventory(const json &request, json &out) {
    if (!request.is_object() || !request.contains("op") || !request["op"].is_string())
        return bad(out, "op_required");
    const std::string op = request["op"].get<std::string>();
    std::string error;
    for (const auto *field : {"container", "item", "from", "to", "handle"}) {
        if (request.contains(field) && (!request.at(field).is_string() ||
                                        request.at(field).get_ref<const std::string &>().empty()))
            return bad(out, "invalid_string");
    }
    if (request.contains("count") && (!request["count"].is_number_integer() ||
                                      request["count"] < 1 || request["count"] > 1000000))
        return bad(out, "invalid_count");
    if (op == "load_definitions")
        return inventoryLoadDefinitions(request, out);
    if (op != "get" && op != "status" && !Game::ensureInventoryDefinitions(error))
        return Result::fail(error);
    if (op != "get" && op != "status" && Game::inventoryHost().pending() &&
        !Game::inventoryHost().restoreDrops(error))
        return Result::fail(error);
    const std::string container = request.value("container", "player");
    Game::Inventory *bag = Game::inventoryHost().findInventory(container);
    if (!bag && (op == "add" || op == "configure"))
        bag = &Game::inventoryHost().namedInventory(container);
    if (op == "configure") {
        if (!request.contains("capacity_slots") || !request["capacity_slots"].is_number_integer() ||
            request["capacity_slots"] < 1 || request["capacity_slots"] > 4096 ||
            (request.contains("max_weight") && !request["max_weight"].is_number()))
            return bad(out, "invalid_capacity");
        const auto weight = request.value("max_weight", 0.0);
        if (weight > 0 && bag->weight(Game::inventoryHost().catalog()) > weight)
            return bad(out, "weight_over_capacity");
        if (!bag->configure(request["capacity_slots"].get<size_t>(), weight, error))
            return Result::fail(error);
        out = bag->save();
        return Result::success();
    }
    if (op == "transfer") {
        const std::string from_name = request.value("from", "player");
        const std::string to_name = request.value("to", "");
        auto *from = Game::inventoryHost().findInventory(from_name);
        auto &to = Game::inventoryHost().namedInventory(to_name);
        if (!from || !request.contains("item") || !request.contains("count"))
            return bad(out, "transfer_fields_required");
        int moved = 0;
        if (!from->transferTo(Game::inventoryHost().catalog(), to, request["item"],
                              request["count"], &moved, error))
            return Result::fail(error);
        out = {{"moved", moved}, {"from", from_name}, {"to", to_name.empty() ? "player" : to_name}};
        return Result::success();
    }
    if (!bag && op != "drop" && op != "pickup")
        return bad(out, "unknown_container");
    if (op == "status" || op == "get") {
        out = bag->save();
        if (op == "status" && container == "player")
            out["drops"] = Game::inventoryHost().save().at("drops");
        return Result::success();
    }
    if (op == "add" || op == "remove") {
        if (!request.contains("item") || !request["item"].is_string() ||
            !request.contains("count") || !request["count"].is_number_integer())
            return bad(out, "item_and_count_required");
        int changed = 0;
        const int count = request["count"].get<int>();
        bool ok = op == "add" ? bag->add(Game::inventoryHost().catalog(), request["item"], count,
                                         &changed, error)
                              : bag->remove(Game::inventoryHost().catalog(), request["item"], count,
                                            &changed, error);
        if (!ok)
            return Result::fail(error);
        out = {{"changed", changed}};
        return Result::success();
    }
    if (op == "pickup") {
        if (request.contains("handle") == request.contains("plant_key") ||
            !request.contains("item"))
            return bad(out, "handle_and_item_required");
        if (container != "player")
            return bad(out, "pickup_uses_player_container");
        if (request.contains("handle")) {
            json active;
            worldSpawned(active);
            const auto *def =
                Game::inventoryHost().catalog().find(request["item"].get<std::string>());
            bool found = false;
            for (const auto &row : active["items"])
                if (def && row["handle"] == request["handle"] && row["source"] == def->world_source)
                    found = true;
            if (!found)
                return bad(out, "spawn_item_mismatch");
        }
        if (!Game::inventoryHost().pickup(request.value("handle", ""), request["item"],
                                          request.value("count", 1), error,
                                          request.value("plant_key", json())))
            return Result::fail(error);
        out = {{"picked_up", true}};
        return Result::success();
    }
    if (op == "drop") {
        std::string handle;
        if (container != "player")
            return bad(out, "drop_uses_player_container");
        if (!Game::inventoryHost().drop(request.value("item", ""), request.value("count", 1),
                                        request.value("at", json::array({0, 0, 0})), handle, error))
            return Result::fail(error);
        out = {{"handle", handle}};
        return Result::success();
    }
    return bad(out, "unknown_inventory_operation");
}
} // namespace rtapi
