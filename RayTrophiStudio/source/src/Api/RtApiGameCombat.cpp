#include "Api/RtApiGameCombat.h"

#include "Game/GameCombat.h"
#include "Game/GameRuntime.h"
#include "RtApiInternal.h"
#include "scene_data.h"

#include <cstdint>
#include <exception>
#include <limits>
#include <string>

namespace rtapi {

Result gameCombatCommand(const std::string &operation, const nlohmann::json &config,
                         nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.combat config must be an object");
    }
    if (operation != "status" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        if (operation == "status") {
            output = Game::combatStatus();
            return Result::success();
        }
        if (operation == "fire_now") {
#ifndef RT_PLAYER
            if (!Game::playtestActive()) {
                return Result::fail("game.combat fire_now requires an active Playtest");
            }
#endif
            const auto npc = config.find("npc");
            if (npc == config.end() || !npc->is_string() ||
                npc->get_ref<const std::string &>().empty()) {
                return Result::fail("game.combat fire_now requires non-empty string npc");
            }
            nlohmann::json report;
            std::string error;
            if (!Game::combatFireNow(g_ctx->scene, npc->get_ref<const std::string &>(), report,
                                     error)) {
                return Result::fail(error);
            }
            output = Game::combatStatus();
            output["shot"] = std::move(report);
            return Result::success();
        }
        if (operation == "reset") {
            if (const auto seed_it = config.find("seed");
                seed_it != config.end() && !seed_it->is_null()) {
                if (!seed_it->is_number_integer() || seed_it->get<std::int64_t>() < 0 ||
                    seed_it->get<std::int64_t>() >
                        static_cast<std::int64_t>((std::numeric_limits<unsigned>::max)())) {
                    return Result::fail(
                        "game.combat reset seed must be a non-negative integer");
                }
                const unsigned seed = static_cast<unsigned>(seed_it->get<std::int64_t>());
                Game::combatReset(&seed);
            } else {
                Game::combatReset(nullptr);
            }
            output = Game::combatStatus();
            return Result::success();
        }
        return Result::fail("game.combat operation must be status, fire_now or reset");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.combat: ") + e.what());
    }
}

} // namespace rtapi
