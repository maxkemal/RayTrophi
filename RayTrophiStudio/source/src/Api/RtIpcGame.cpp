#include "RtIpcGame.h"
#include "Api/RtApiResult.h"
#include "Api/RtApiAndroidRelease.h"
#include "Api/RtApiAuthoringGraph.h"
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiSceneAuthoring.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiGameCombat.h"
#include "Api/RtApiGameDynamicTextures.h"
#include "Api/RtApiGameEffects.h"
#include "Api/RtApiGameHazards.h"
#include "Api/RtApiGameInputRecord.h"
#include "Api/RtApiGameState.h"
#include "Api/RtApiGameObjectives.h"
#include "Api/RtApiGamePools.h"
#include "Api/RtApiLinkedPrefab.h"
#include "Api/RtApiInputMap.h"
#include "Api/RtApiGameFlow.h"
#include "Game/GameIdentity.h"
#include "Api/RtApiHud.h"
#include "Api/RtApiObserve.h"

using json = nlohmann::json;

bool dispatchGameIpc(const std::string &method, const json &params,
                     const RtIpcPaintWetEnqueue &enqueue, json &output) {
#ifndef RT_PLAYER
    if (method == "nodes.apply_graph_json") {
        const auto graphType = params.at("graph_type").get<std::string>();
        const auto graphName = params.at("graph_name").get<std::string>();
        const auto scope = params.value("scope", std::string());
        const auto document = params.at("document");
        output = enqueue([graphType, graphName, scope, document](UIContext&) {
            json result;
            const auto status = rtapi::applyGraphJson(graphType, graphName, scope,
                                                      document, result);
            return status.ok ? std::move(result) : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "sim.create_unified_domain") {
        output = enqueue([params](UIContext&) {
            json result;
            const auto status = rtapi::createUnifiedDomain(params, result);
            return status.ok ? std::move(result) : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "scene.create_mesh") {
        json mesh = {
            {"name", params.at("name")},
            {"positions", params.at("positions")},
            {"indices", params.at("indices")},
        };
        if (params.contains("normals")) {
            mesh["normals"] = params["normals"];
        }
        if (params.contains("uvs")) {
            mesh["uvs"] = params["uvs"];
        }
        if (params.size() != mesh.size()) {
            output = json{{"__error", "unknown create_mesh parameter"}};
            return true;
        }
        output = enqueue([mesh = std::move(mesh)](UIContext&) {
            json result;
            const auto status = rtapi::createSceneMesh(mesh, result);
            return status.ok ? std::move(result) : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "scene.place_on_surface") {
        json options = {
            {"name", params.at("name")},
            {"origin", params.at("origin")},
            {"direction", params.at("direction")},
        };
        if (params.contains("filter")) {
            options["filter"] = params["filter"];
        }
        if (params.contains("offset")) {
            options["offset"] = params["offset"];
        }
        if (params.contains("align_to_normal")) {
            options["align_to_normal"] = params["align_to_normal"];
        }
        output = enqueue([options = std::move(options)](UIContext&) {
            json result;
            const auto status = rtapi::placeObjectOnSurface(options, result);
            return status.ok ? std::move(result) : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "blueprint.from_yaml") {
        const auto yaml = params.value("yaml", std::string());
        json result;
        const auto status = rtapi::blueprintFromYaml(yaml, result);
        output = status.ok ? std::move(result) : json{{"__error", status.error}};
        return true;
    }
    if (method == "blueprint.apply") {
        // One read per statement: the descriptor generator scans each value() call.
        const auto documentObject = params.value("document", json(nullptr));
        const auto documentYaml = params.value("document_yaml", json(nullptr));
        json document;
        const auto resolved = rtapi::resolveAuthoringDocument(
            documentObject, documentYaml, "document", "document_yaml", false, document);
        if (!resolved.ok) {
            output = json{{"__error", resolved.error}};
            return true;
        }
        output = enqueue([document](UIContext&) {
            json result;
            const auto status = rtapi::applyBlueprint(document, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "blueprint.generate_map") {
        const auto config = params.value("config", params);
        output = enqueue([config](UIContext&) {
            json result;
            const auto status = rtapi::generateMap(config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "blueprint.patch") {
        // One read per statement: the descriptor generator scans each value() call.
        const auto documentObject = params.value("document", json(nullptr));
        const auto documentYaml = params.value("document_yaml", json(nullptr));
        json document;
        const auto resolved = rtapi::resolveAuthoringDocument(
            documentObject, documentYaml, "document", "document_yaml", false, document);
        if (!resolved.ok) {
            output = json{{"__error", resolved.error}};
            return true;
        }
        const auto operations = params.value("operations", json(nullptr));
        json result;
        const auto status = rtapi::patchBlueprint(document, operations, result);
        output = status.ok ? std::move(result) : json{{"__error", status.error}};
        return true;
    }
    if (method == "blueprint.export") {
        const auto names = params.value("names", json(nullptr));
        output = enqueue([names](UIContext&) {
            json result;
            const auto status = rtapi::exportBlueprint(names, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "prefab.list") {
        json result;
        const auto status = rtapi::listPrefabs(result);
        output = status.ok ? std::move(result) : json{{"__error", status.error}};
        return true;
    }
    if (method == "prefab.instantiate") {
        const auto prefabObject = params.value("prefab", json(nullptr));
        const auto prefabYaml = params.value("prefab_yaml", json(nullptr));
        json prefab;
        const auto resolved = rtapi::resolveAuthoringDocument(
            prefabObject, prefabYaml, "prefab", "prefab_yaml", true, prefab);
        if (!resolved.ok) {
            output = json{{"__error", resolved.error}};
            return true;
        }
        const auto id = params.value("id", json(nullptr));
        const auto arguments = params.value("arguments", json::object());
        output = enqueue([prefab, id, arguments](UIContext&) {
            json result;
            const auto status = rtapi::instantiatePrefab(prefab, id, arguments, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
#endif
    if (method == "prefab.linked") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::linkedPrefabCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.session") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameSessionCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.post_event") {
        const auto event = params.value("event", json::object());
        output = enqueue([event](UIContext &) {
            const auto status = rtapi::postGameEvent(event);
            return status.ok ? json{{"ok", true}} : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.playtest") {
        const auto operation = params.value("operation", std::string("status"));
        output = enqueue([operation](UIContext &) {
            json result;
            const auto status = rtapi::gamePlaytest(operation, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.inspector_workspace") {
        const auto mode = params.value("mode", std::string{});
        output = enqueue([mode](UIContext&) {
            json result;
            const auto status = rtapi::gameInspectorWorkspace(mode, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.debug_overlay") {
        const auto config = params.value("config", json::object());
        output = enqueue([config](UIContext&) {
            json result;
            const auto status = rtapi::gameDebugOverlay(config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.rules") {
        output = enqueue([](UIContext &) {
            json result;
            const auto status = rtapi::getGameRules(result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.modules") {
        output = enqueue([](UIContext &) {
            json result;
            const auto status = rtapi::gameModules(result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.set_module_enabled") {
        if (!params.contains("module") || !params.at("module").is_string() ||
            params.at("module").get<std::string>().empty()) {
            output = json{{"__error", "game.set_module_enabled requires a non-empty string 'module'"}};
            return true;
        }
        if (!params.contains("enabled") || !params.at("enabled").is_boolean()) {
            output = json{{"__error", "game.set_module_enabled requires a boolean 'enabled'"}};
            return true;
        }
        const auto module = params.at("module").get<std::string>();
        const bool enabled = params.at("enabled").get<bool>();
        output = enqueue([module, enabled](UIContext &) {
            json result;
            const auto status = rtapi::setGameModuleEnabled(module, enabled, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.player_camera") {
        const auto operation = params.contains("operation") && params.at("operation").is_string()
            ? params.at("operation").get<std::string>()
            : std::string("status");
        const auto config = params.contains("config") && params.at("config").is_object()
            ? params.at("config")
            : params;
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gamePlayerCamera(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.camera_shake") {
        const auto operation = params.contains("operation") && params.at("operation").is_string()
            ? params.at("operation").get<std::string>()
            : std::string("status");
        const auto config = params.contains("config") && params.at("config").is_object()
            ? params.at("config")
            : json::object();
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameCameraShake(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.identity") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameIdentityCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.input_map") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameInputMap(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.input_inject") {
        const auto config = params.contains("config") && params.at("config").is_object()
            ? params.at("config")
            : params;
        output = enqueue([config](UIContext &) {
            json result;
            const auto status = rtapi::gameInputInject(config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.blackboard") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameBlackboardCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.effects") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameEffectsCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.pools") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gamePoolsCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.combat") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameCombatCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.dynamic_textures") {
        if (params.contains("operation") && !params["operation"].is_string()) {
            output = json{{"__error", "game.dynamic_textures operation must be a string"}};
            return true;
        }
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameDynamicTexturesCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.hazards") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameHazardsCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.state") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameStateCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.objectives") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameObjectivesCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.input_record") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameInputRecordCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.components") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameComponentsCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.rules_v2") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameRulesV2Command(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.surface_query") {
        output = enqueue([params](UIContext &) {
            json result;
            const auto status = rtapi::gameSurfaceQuery(params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.runtime_tier") {
        output = enqueue([params](UIContext &) {
            json result;
            const auto status = rtapi::gameRuntimeTier(params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.navigation") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameNavigationCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.npc") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameNpcCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.rl") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameRlCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.script") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::gameScriptCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
#ifndef RT_PLAYER
    if (method == "game.android_release") {
        const auto operation = params.value("operation", std::string("status"));
        const auto config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::androidReleaseCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.build_package") {
        const auto config = params.value("config", params);
        output = enqueue([config](UIContext &) {
            json result;
            const auto status = rtapi::gameBuildPackage(config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
#endif
    if (method == "game.trace") {
        output = enqueue([params](UIContext &) {
            json result;
            const auto status = rtapi::gameTrace(params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "scene.load") {
        const auto path = params.value("path", json(nullptr));
        const auto spawn = params.value("spawn", json(nullptr));
        if (!path.is_string()) {
            output = json{{"__error", "scene.load requires a string path"}};
            return true;
        }
        output = enqueue([path, spawn](UIContext &) {
            json result;
            const auto status = rtapi::requestSceneLoad(path.get<std::string>(), spawn, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.save_progress" || method == "game.load_progress" ||
        method == "game.delete_progress") {
        const auto slot = params.value("slot", json(nullptr));
        if (!slot.is_string()) {
            output = json{{"__error", method + " requires a string slot"}};
            return true;
        }
        output = enqueue([method, slot](UIContext &) {
            json result;
            const auto name = slot.get<std::string>();
            const auto status = method == "game.save_progress"
                ? rtapi::gameSaveProgress(name, result)
                : method == "game.load_progress" ? rtapi::gameLoadProgress(name, result)
                                                 : rtapi::gameDeleteProgress(name, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "game.list_progress") {
        output = enqueue([](UIContext &) {
            json result;
            const auto status = rtapi::gameListProgress(result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "observe.spatial") {
        output = enqueue([params](UIContext &) {
            json result;
            const auto status = rtapi::observeSpatial(params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "observe.check_invariants") {
        output = enqueue([params](UIContext &) {
            json result;
            const auto status = rtapi::observeCheckInvariants(params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "observe.snapshot") {
        output = enqueue([params](UIContext &) {
            json result;
            const auto status = rtapi::observeSnapshot(params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "hud.status") {
        json config = json::object();
        if (params.contains("canvas_size")) {
            config["canvas_size"] = params.at("canvas_size");
        }
        if (params.contains("message_time_s")) {
            config["message_time_s"] = params.at("message_time_s");
        }
        if (params.contains("widget")) {
            config["widget"] = params.at("widget");
        }
        for (const char *key : {"safe_insets", "menu_page"}) {
            if (params.contains(key)) {
                config[key] = params.at(key);
            }
        }
        output = enqueue([config](UIContext &) {
            json result;
            const auto status = rtapi::hudCommand("status", config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "hud.menu" || method == "hud.briefing" ||
        method == "hud.apply_template" || method == "hud.configure" ||
        method == "hud.set_widget" || method == "hud.remove_widget" ||
        method == "hud.clear" || method == "hud.animate") {
        const std::string op = method.substr(4);
        output = enqueue([op, params](UIContext &) {
            json result;
            const auto status = rtapi::hudCommand(op, params, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    if (method == "hud.toast") {
        const auto text = params.value("text", std::string());
        const double duration_s = params.value("duration_s", 3.0);
        output = enqueue([text, duration_s](UIContext &) {
            json result;
            const auto status = rtapi::hudToast(text, duration_s, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    }
    return false;
}
