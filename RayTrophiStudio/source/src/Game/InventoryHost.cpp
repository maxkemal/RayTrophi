#include "Game/InventoryHost.h"
#include "Api/RtApiInventory.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameDesign.h"
#include <filesystem>
#include <fstream>

namespace Game {
namespace {
InventoryHost host;
}
InventoryHost &inventoryHost() {
    return host;
}
namespace {
nlohmann::json playStart;
nlohmann::json progress;
std::string restoreError;
}

bool restoreInventoryProgress(const nlohmann::json &world, bool defer, std::string &error) {
    if (!world.contains("inventory")) return true;
    if (defer) {
        progress = world.at("inventory");
        return true;
    }
    auto next = host;
    if (!next.load(world.at("inventory"), error) || !next.restoreDrops(error)) return false;
    host = std::move(next);
    return true;
}

bool ensureInventoryDefinitions(std::string &error) {
    if (!host.catalog().items().empty())
        return true;
    namespace fs = std::filesystem;
    fs::path root = "assets/items";
    std::error_code ec;
    if (!fs::is_directory(root, ec))
        root = fs::path("RayTrophiStudio") / root;
    auto items = nlohmann::json::array();
    for (fs::directory_iterator i(root, ec), end; !ec && i != end; i.increment(ec)) {
        if (i->path().extension() != ".json")
            continue;
        std::ifstream file(i->path());
        auto value = nlohmann::json::parse(file, nullptr, false);
        if (!value.is_object()) {
            error = "invalid_item_file:" + i->path().filename().string();
            return false;
        }
        items.push_back(std::move(value));
    }
    if (ec || items.empty()) {
        error = "missing_item_definitions";
        return false;
    }
    return host.catalog().load(items, error);
}

void registerInventoryGameModule(ModuleRegistry &registry) {
    ModuleHooks hooks;
    hooks.module = "inventory";
    hooks.display_name = "Inventory";
    hooks.description = "Game-neutral item stacks and world pickup/drop operations.";
    hooks.optional = false;
    hooks.design_save = [](const std::string &, const std::string &) {
        if (host.catalog().items().empty())
            return nlohmann::json(nullptr);
        return nlohmann::json{{"inventory", host.save()}};
    };
    hooks.design_apply = [](SceneData &, const nlohmann::json &design,
                            const std::function<void(const std::string &)> &note) {
        std::string error;
        if (!design.contains("inventory"))
            return;
        auto next = host;
        if (next.load(design.at("inventory"), error))
            host = std::move(next);
        else if (note)
            note("inventory: " + error);
    };
    hooks.design_reset = [](bool) {
        host.reset();
        playStart = progress = nullptr;
        restoreError.clear();
    };
    hooks.playtest_start = [](SceneData &) { playStart = host.save(); };
    hooks.playtest_stop = [](SceneData &) {
        if (!playStart.is_object()) return;
        restoreError.clear();
        host.load(playStart, restoreError);
        playStart = nullptr;
    };
    // PlaytestSnapshot retires temporary handles after stop. Spawn replacements
    // on the next clock tick, once the scene and the API context are ready.
    hooks.reconcile = [](SceneData &) {
        if (progress.is_object()) {
            if (gameDesignPending()) return false;
            restoreError.clear();
            host.load(progress, restoreError);
            progress = nullptr;
        }
        if (!host.pending() || !restoreError.empty()) return false;
        return host.restoreDrops(restoreError);
    };
    hooks.setup_status = [] { return restoreError; };
    std::string error;
    registry.registerHooks(std::move(hooks), error);
    auto registerAction = [&](const char *type, auto execute) {
        ActionSpec spec;
        spec.type = type;
        spec.module = "inventory";
        spec.validate = [type](nlohmann::json &a, std::string &e) {
            if (!a.is_object() || !a.contains("type") || !a.contains("item") ||
                !a["item"].is_string() || a["item"].get<std::string>().empty() ||
                !a.contains("count") || !a["count"].is_number_integer() ||
                a["count"].get<int>() <= 0) {
                e = std::string(type) + "_invalid";
                return false;
            }
            return true;
        };
        spec.execute = execute;
        registry.registerAction(std::move(spec), error);
    };
    for (const char *name : {"inventory.pickup", "inventory.drop"}) {
        registerAction(name, [](ActionContext &c, std::string &e) {
            auto request = c.command.action;
            request["op"] = request.at("type").get<std::string>().substr(10);
            nlohmann::json out;
            auto result = rtapi::inventory(request, out);
            e = result.error;
            return result.ok;
        });
    }
    registerAction("inventory.add", [](ActionContext &c, std::string &e) {
        nlohmann::json out;
        auto r = rtapi::inventory({{"op", "add"},
                                   {"item", c.command.action.value("item", "")},
                                   {"count", c.command.action.value("count", 1)}},
                                  out);
        e = r.error;
        return r.ok;
    });
    registerAction("inventory.remove", [](ActionContext &c, std::string &e) {
        nlohmann::json out;
        auto r = rtapi::inventory({{"op", "remove"},
                                   {"item", c.command.action.value("item", "")},
                                   {"count", c.command.action.value("count", 1)}},
                                  out);
        e = r.error;
        return r.ok;
    });
    registerAction("inventory.transfer", [](ActionContext &c, std::string &e) {
        const auto &a = c.command.action;
        nlohmann::json out;
        auto r = rtapi::inventory({{"op", "transfer"},
                                   {"item", a["item"]},
                                   {"count", a["count"]},
                                   {"from", a.value("from", "player")},
                                   {"to", a.value("to", "player")}},
                                  out);
        e = r.error;
        return r.ok;
    });
}
} // namespace Game
