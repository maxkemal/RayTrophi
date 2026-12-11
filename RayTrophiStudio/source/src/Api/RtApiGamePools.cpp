#include "Api/RtApiGamePools.h"

#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Game/GamePools.h"
#include "Game/GameRules.h"
#include "RtApiInternal.h"
#include "scene_data.h"

#include <map>

namespace rtapi {
namespace {

// Pre-cut fracture groups: shard counts and whether they are still intact. Lives next to
// the pool status because the Player has no other group listing (the cutter is Studio's).
nlohmann::json fractureGroups(const SceneData &scene) {
    struct Counts {
        int shards = 0;
        int broken = 0;
    };
    std::map<std::string, Counts> groups;
    for (const auto &rb : scene.rigid_bodies) {
        if (!rb.getBreakable()) {
            continue;
        }
        Counts &counts = groups[rb.getFractureGroup()];
        ++counts.shards;
        if (rb.broken) {
            ++counts.broken;
        }
    }
    nlohmann::json rows = nlohmann::json::array();
    for (const auto &entry : groups) {
        rows.push_back({{"group", entry.first},
                        {"shard_count", entry.second.shards},
                        {"broken_count", entry.second.broken},
                        {"intact_count", entry.second.shards - entry.second.broken},
                        {"broken", entry.second.broken > 0}});
    }
    return rows;
}

nlohmann::json status() {
    nlohmann::json out = Game::poolsStatus();
    out["fracture_groups"] = fractureGroups(g_ctx->scene);
    return out;
}

// Runs a registered rule action with an empty triggering event, so IPC and rules share
// one validator and one executor.
Result runAction(const char *type, nlohmann::json action, std::string &error) {
    action["type"] = type;
    const Game::ActionSpec *spec = Game::registry().findAction(type);
    if (!spec || !Game::registry().isModuleEnabled(spec->module)) {
        return Result::fail(std::string(type) + " is not available");
    }
    if (!spec->validate(action, error)) {
        return Result::fail(error);
    }
    Game::RuleAction command{action, Game::Event{}};
    Game::ActionContext context{g_ctx->scene, command, [](std::string_view, double) {}};
    if (!spec->execute(context, error)) {
        return Result::fail(error);
    }
    return Result::success();
}

} // namespace

Result gamePoolsCommand(const std::string &operation, const nlohmann::json &config,
                        nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.pools config must be an object");
    }
    if (operation != "status" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        if (operation == "status") {
            output = status();
            return Result::success();
        }
        if (operation == "refresh") {
            Game::poolsRefresh();
            output = status();
            return Result::success();
        }
        if (operation == "activate" || operation == "release") {
            const Result result =
                runAction(operation == "activate" ? "entity.activate" : "entity.release",
                          config, error);
            if (!result.ok) {
                return result;
            }
            output = status();
            return Result::success();
        }
        if (operation == "release_all") {
            const int released = Game::poolReleaseAll(g_ctx->scene);
            output = status();
            output["released"] = released;
            return Result::success();
        }
        return Result::fail(
            "game.pools operation must be status, refresh, activate, release or release_all");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.pools: ") + e.what());
    }
}

} // namespace rtapi
