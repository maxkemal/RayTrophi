#include "RtPythonGame.h"

#include "Api/RtApiAndroidRelease.h"
#include "Api/RtApiAuthoringGraph.h"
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
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiBatchV2.h"
#include "Api/RtApiSceneAuthoring.h"
#include "Api/RtApiHud.h"
#include "Api/RtApiObserve.h"
#include "RtPyCommon.h"

namespace py = pybind11;
namespace {
nlohmann::json fromPython(const py::object& value) {
    const auto text = py::cast<std::string>(py::module_::import("json").attr("dumps")(value));
    return nlohmann::json::parse(text);
}
py::object toPython(const nlohmann::json &value) {
    return py::module_::import("json").attr("loads")(value.dump());
}
} // namespace

namespace rtpy {

void registerNodeAuthoringBindings(py::module_& nodes) {
    nodes.def("apply_graph_json", [](const std::string& graphType, const std::string& graphName,
                                    const py::dict& document, const std::string& scope) {
        nlohmann::json output;
        requireResult(rtapi::applyGraphJson(graphType, graphName, scope,
                                           fromPython(document), output));
        return toPython(output);
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("document"),
       py::arg("scope") = "");
}

void registerSimulationAuthoringBindings(py::module_& sim) {
    sim.def("create_unified_domain", [](const std::string& name, const py::object& boundsMin,
                                        const py::object& boundsMax, float voxelSize, bool gasEnabled,
                                        bool liquidEnabled, const std::string& defaultSubstance) {
        const nlohmann::json options = {
            {"name", name}, {"bounds_min", fromPython(boundsMin)}, {"bounds_max", fromPython(boundsMax)},
            {"voxel_size", voxelSize}, {"gas_enabled", gasEnabled}, {"liquid_enabled", liquidEnabled},
            {"default_substance", defaultSubstance}
        };
        nlohmann::json output;
        requireResult(rtapi::createUnifiedDomain(options, output));
        return toPython(output);
    }, py::arg("name"), py::arg("bounds_min"), py::arg("bounds_max"),
       py::arg("voxel_size") = 0.1f, py::arg("gas_enabled") = true,
       py::arg("liquid_enabled") = true, py::arg("default_substance") = "Water");
}

void registerSceneAuthoringBindings(py::module_& scene) {
    scene.def("load", [](const std::string& path, const py::object& spawn) {
        nlohmann::json output;
        requireResult(rtapi::requestSceneLoad(
            path, spawn.is_none() ? nlohmann::json(nullptr) : fromPython(spawn), output));
        return toPython(output);
    }, py::arg("path"), py::arg("spawn") = py::none(),
       "Queue a level transition (Player loads it on a later frame; Studio only reports "
       "deferred_in_studio). Relative paths resolve against the project folder.");
    scene.def("create_mesh", [](const std::string& name, const py::object& positions,
                                const py::object& indices, const py::object& normals,
                                const py::object& uvs) {
        nlohmann::json mesh = {
            {"name", name}, {"positions", fromPython(positions)}, {"indices", fromPython(indices)}
        };
        if (!normals.is_none()) {
            mesh["normals"] = fromPython(normals);
        }
        if (!uvs.is_none()) {
            mesh["uvs"] = fromPython(uvs);
        }
        nlohmann::json output;
        requireResult(rtapi::createSceneMesh(mesh, output));
        return toPython(output);
    }, py::arg("name"), py::arg("positions"), py::arg("indices"),
       py::arg("normals") = py::none(), py::arg("uvs") = py::none());

    scene.def("place_on_surface", [](const std::string& name, const py::object& origin,
                                     const py::object& direction, const std::string& filter,
                                     float offset, bool alignToNormal) {
        const nlohmann::json options = {
            {"name", name}, {"origin", fromPython(origin)}, {"direction", fromPython(direction)},
            {"filter", filter}, {"offset", offset}, {"align_to_normal", alignToNormal}
        };
        nlohmann::json output;
        requireResult(rtapi::placeObjectOnSurface(options, output));
        return toPython(output);
    }, py::arg("name"), py::arg("origin"), py::arg("direction"),
       py::arg("filter") = "mesh_and_terrain", py::arg("offset") = 0.0f,
       py::arg("align_to_normal") = true);
}

void registerGameBindings(py::module_ &module) {
    module.def("batch", [](const py::list& calls, int version, bool includeTransaction,
                           const std::string& aiTitle) {
        if (version != 2) {
            throw py::value_error("Python batch requires version 2");
        }
        nlohmann::json output;
        requireResult(rtapi::runAtomicBatch(fromPython(calls), output, includeTransaction, aiTitle));
        return toPython(output);
    }, py::arg("calls"), py::arg("version") = 2, py::arg("include_transaction") = false,
       py::arg("ai_title") = "");

    auto blueprint = module.def_submodule("blueprint", "Declarative scene authoring");
    blueprint.def("from_yaml", [](const std::string& yaml) {
        nlohmann::json output;
        requireResult(rtapi::blueprintFromYaml(yaml, output));
        return toPython(output);
    }, py::arg("yaml"));

    blueprint.def("apply", [](const py::object& document, const py::object& documentYaml) {
        nlohmann::json resolved;
        requireResult(rtapi::resolveAuthoringDocument(
            fromPython(document), fromPython(documentYaml), "document", "document_yaml", false,
            resolved));
        nlohmann::json output;
        requireResult(rtapi::applyBlueprint(resolved, output));
        return toPython(output);
    }, py::arg("document") = py::none(), py::arg("document_yaml") = py::none());

    blueprint.def("patch", [](const py::object& document, const py::object& operations,
                              const py::object& documentYaml) {
        nlohmann::json resolved;
        requireResult(rtapi::resolveAuthoringDocument(
            fromPython(document), fromPython(documentYaml), "document", "document_yaml", false,
            resolved));
        nlohmann::json output;
        requireResult(rtapi::patchBlueprint(resolved, fromPython(operations), output));
        return toPython(output);
    }, py::arg("document") = py::none(), py::arg("operations") = py::none(),
       py::arg("document_yaml") = py::none());

    blueprint.def("export", [](const py::object& names) {
        nlohmann::json output;
        requireResult(rtapi::exportBlueprint(fromPython(names), output));
        return toPython(output);
    }, py::arg("names") = py::none());

    blueprint.def("generate_map", [](const py::dict& config) {
        nlohmann::json output;
        requireResult(rtapi::generateMap(fromPython(config), output));
        return toPython(output);
    }, py::arg("config") = py::dict(),
       "Generate a deterministic procedural WorldBlueprint map (arena|dungeon|village|obstacle_course), "
       "optionally applying it to the scene and baking the 2.5D NavGrid.");

    auto prefab = module.def_submodule("prefab", "Parameterized scene authoring");
    prefab.def("linked", [](const std::string &operation, const py::dict &config) {
        nlohmann::json output;
        requireResult(rtapi::linkedPrefabCommand(operation, fromPython(config), output));
        return toPython(output);
    }, py::arg("operation") = "status", py::arg("config") = py::dict());
    prefab.def("list", [] {
        nlohmann::json output;
        requireResult(rtapi::listPrefabs(output));
        return toPython(output);
    });
    prefab.def("instantiate", [](const py::object& spec, const py::dict& arguments,
                                 const py::object& id, const py::object& prefabYaml) {
        nlohmann::json resolved;
        requireResult(rtapi::resolveAuthoringDocument(
            fromPython(spec), fromPython(prefabYaml), "prefab", "prefab_yaml", true, resolved));
        nlohmann::json output;
        requireResult(rtapi::instantiatePrefab(
            resolved, fromPython(id), fromPython(arguments), output));
        return toPython(output);
    }, py::arg("prefab") = py::none(), py::arg("arguments") = py::dict(),
       py::arg("id") = py::none(), py::arg("prefab_yaml") = py::none());
    auto game = module.def_submodule("game", "Shared game sessions and authored player profiles");
    game.def(
        "session",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameSessionCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Use controller.status or controller.configure for the project player profile. "
        "Set its input_bindings to customize physical keys and mouse buttons. "
        "Use authored.status, authored.configure or authored.clear for saved game rules. "
        "Use audio_cues.status, audio_cues.configure or audio_cues.preview for prepared game sounds. "
        "Use interaction.status, interaction.configure or interaction.use for interactions.");
    game.def(
        "post_event",
        [](const py::dict &event) { requireResult(rtapi::postGameEvent(fromPython(event))); },
        py::arg("event"));
    game.def(
        "playtest",
        [](const std::string &operation) {
            nlohmann::json output;
            requireResult(rtapi::gamePlaytest(operation, output));
            return toPython(output);
        },
        py::arg("operation") = "status",
        "Studio Playtest transport: start, stop, status, pause, resume, step, eject, possess.");
    game.def("inspector_workspace", [](const std::string& mode) {
        nlohmann::json output;
        requireResult(rtapi::gameInspectorWorkspace(mode, output));
        return toPython(output);
    }, py::arg("mode"));
    game.def("debug_overlay", [](const py::dict& config) {
        nlohmann::json output;
        requireResult(rtapi::gameDebugOverlay(fromPython(config), output));
        return toPython(output);
    }, py::arg("config") = py::dict());
    game.def("rules", [] {
        nlohmann::json output;
        requireResult(rtapi::getGameRules(output));
        return toPython(output);
    });
    game.def("modules", [] {
        nlohmann::json output;
        requireResult(rtapi::gameModules(output));
        return toPython(output);
    }, "List registered game modules with their action/event types, catalog, and enabled_modules.");
    game.def(
        "set_module_enabled",
        [](const std::string &module, bool enabled) {
            nlohmann::json output;
            requireResult(rtapi::setGameModuleEnabled(module, enabled, output));
            return toPython(output);
        },
        py::arg("module"), py::arg("enabled"),
        "Enable or disable an optional project game module (addon) and return updated module status.");
    game.def(
        "player_camera",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gamePlayerCamera(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Get or set the project Player camera mode (auto, free, bounded, fixed).");
    game.def(
        "camera_shake",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameCameraShake(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Engine camera shake: status | trigger {amplitude_m, angle_deg, duration_s, "
        "frequency_hz} | clear. The character controller applies it.");
    game.def(
        "input_inject",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameInputInject(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Inject virtual player input (move, look_delta, action, sprint, crouch, interact, "
        "fire, aim, reload, lean (-1..1), duration_s, replace, clear) without requiring OS focus.");
    game.def(
        "blackboard",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameBlackboardCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Manage scoped gameplay blackboard variables (persistent/scene/entity:<id>) and timers.");
    game.def(
        "components",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameComponentsCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Manage entity components. authored.status reads the RTP document; "
        "authored.patch with config.entities updates it in Studio outside Playtest.");
    game.def(
        "effects",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameEffectsCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Effect presets: status, configure {effects} (Studio, Playtest stopped), "
        "play {preset, position?, normal?, target?}, stop (pulses and VFX), "
        "preview {action: vfx.spawn}, stop_preview. status.vfx reports instances and GPU bytes. "
        "VFX bloom 0..2, portal emission 0..8. status.vfx.bloom_levels reports 0, 2 or 4. "
        "Studio capture.start {domain, name?, frames? 3-80, fps? 10-60, loop?} records "
        "isolated domain visuals. Use capture.status and capture.cancel. "
        "Studio solver_capture {domain, lane: gas|liquid|dem} returns a snapshot ID. "
        "Use solver_read {snapshot, offset} until next == count, then solver_release "
        "{snapshot} in finally. Gas requires published GPU fields. Studio solver_bake "
        "{domain, tile, format: bc7|rgba8, density_scale, heat_scale, emission_scale} "
        "returns two Vulkan-baked layers in payload_hex, bytes, crc32 and grid metadata. "
        "Studio matter_arm {domain, lane: liquid|dem|mpm, format: surface|points, edge, center, "
        "half_extent_m, radius_m, dt, foam_gain, isolated?: bool} returns a ticket. "
        "Step fluid once, then matter_finish {ticket} or matter_cancel {ticket}. "
        "Surface requires liquid and edge 128. Isolated DEM skips scene colliders. "
        "asset_info and asset_reload take {cache_asset: 'fx/name.rtvfx'}. Use cache_asset "
        "on vfx.spawn with the matching kind and playback cache.");
    game.def(
        "pools",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gamePoolsCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Entity pools (objects tagged pool:<name>): status (also lists fracture groups), "
        "refresh, activate {pool, position, normal?, align?, impulse?|magnitude+direction?, "
        "lifetime_s?} (needs a running Playtest), release {entity|pool}, release_all.");
    game.def(
        "combat",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameCombatCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Combat loop (game.combat): status, fire_now {npc}, reset {seed?}.");
    game.def(
        "dynamic_textures",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameDynamicTexturesCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Dynamic emission displays: status, get_authored, configure {items} "
        "(replace all items in Studio with Playtest stopped).");
    game.def(
        "hazards",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameHazardsCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Hazard zones (game.hazards): status, set_enabled {id, enabled}, reset.");
    game.def(
        "state",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameStateCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Game state machine (game.state): status, get_authored, configure {game_state}, "
        "set {state}, pause, resume, restart, win, lose {reason?}.");
    game.def(
        "objectives",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameObjectivesCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Objectives and checkpoints (game.objectives): status, configure {items, checkpoints, "
        "complete_when} (Studio, Playtest stopped), activate|complete|fail {id}, progress {id, "
        "amount?}, reset {id?}, set_checkpoint {id}, respawn.");
    game.def(
        "input_record",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameInputRecordCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Input recording/replay (game.input_record): start {watch?, checkpoint_every?, "
        "max_ticks?}, stop, status, save {path}, load {path}, replay {path?, "
        "position_tolerance_m?}, replay_stop, replay_status.");
    game.def(
        "input_map",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameInputMap(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Read or validate action bindings. Configure in Studio and save the project.");
    game.def(
        "rules_v2",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameRulesV2Command(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Configure, inspect, reset, or clear Rules v2 condition-tree rules.");
    game.def(
        "surface_query",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameSurfaceQuery(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Query terrain and contact. Pass position [x,y,z] and optional actor for a floor, "
        "weather and sound tag at the feet, or x,z for terrain.");
    game.def(
        "runtime_tier",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameRuntimeTier(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Get or set explicit RuntimeQualityTier (mobile_low_power | desktop_balanced | desktop_high).");
    game.def(
        "navigation",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameNavigationCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "2.5D navigation grid and A* pathfinding: status, bake, find_path, sample, clear.");
    game.def(
        "npc",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameNpcCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "NPC operations include status (decision, hearing, locomotion), set_goal, clear_goal, "
        "set_state, set_waypoints, emit_sound, sim_status and configure_sim.");
    game.def(
        "rl",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameRlCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Deterministic NPC RL environment and live PolicyBrain: status, reset, step, observe, attach_policy, detach_policy.");
    game.def(
        "script",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameScriptCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Sandboxed Lua-style runtime gameplay scripting: status, load, run, clear, set_enabled.");
    game.def("android_release", [](const std::string &operation, const py::dict &config) {
        nlohmann::json output;
        requireResult(rtapi::androidReleaseCommand(operation, fromPython(config), output));
        return toPython(output);
    }, py::arg("operation") = "status", py::arg("config") = py::dict());
    game.def(
        "build_package",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameBuildPackage(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Run canonical scripts/package_player.ps1 to preflight or package a standalone RayTrophiPlayer game.");

    game.def(
        "trace",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameTrace(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Playtest trace: {op: start|stop|status|read, max_frames, since, limit}. Recorded by "
        "the game frame loop; read returns records plus a cursor.");
    game.def(
        "identity",
        [](const std::string &operation, const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameIdentityCommand(operation, fromPython(config), output));
            return toPython(output);
        },
        py::arg("operation") = "status", py::arg("config") = py::dict(),
        "Inspect, validate or configure the portable game and scene identity catalog.");
    game.def(
        "save_progress",
        [](const std::string &slot) {
            nlohmann::json output;
            requireResult(rtapi::gameSaveProgress(slot, output));
            return toPython(output);
        },
        py::arg("slot"), "Write persistent Blackboard values and scene identity to a slot.");
    game.def(
        "load_progress",
        [](const std::string &slot) {
            nlohmann::json output;
            requireResult(rtapi::gameLoadProgress(slot, output));
            return toPython(output);
        },
        py::arg("slot"), "Restore persistent variables from a slot; queues its scene if different.");
    game.def(
        "list_progress",
        [] {
            nlohmann::json output;
            requireResult(rtapi::gameListProgress(output));
            return toPython(output);
        },
        "List saved progress slots.");
    game.def(
        "delete_progress",
        [](const std::string &slot) {
            nlohmann::json output;
            requireResult(rtapi::gameDeleteProgress(slot, output));
            return toPython(output);
        },
        py::arg("slot"), "Delete a progress slot.");

    auto observe = module.def_submodule("observe", "Bulk spatial observation and scene invariants");
    observe.def(
        "spatial",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::observeSpatial(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Return bulk spatial summary (world AABBs, centers, frustum visibility, physics) in one call.");
    observe.def(
        "check_invariants",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::observeCheckInvariants(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Run engine-side scene invariants (bounds_finite, grounded_on_terrain, no_interpenetration, reachable_from_spawn, light_luminance_ok, zero_raster_as_invariant).");

    observe.def(
        "snapshot",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::observeSnapshot(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Write the captured viewport frame to config['path'] (.jpg) and return its probe measurement.");

    auto hud = module.def_submodule("hud", "Data-driven HUDCanvas widgets and toast notifications");
    hud.def("status", [](const py::object &canvas_size, const py::object &widget,
                         const py::object &message_time_s, const py::object &safe_insets,
                         const py::object &menu_page) {
        nlohmann::json config = nlohmann::json::object();
        if (!canvas_size.is_none()) {
            config["canvas_size"] = fromPython(canvas_size);
        }
        if (!widget.is_none()) {
            config["widget"] = fromPython(widget);
        }
        if (!message_time_s.is_none()) {
            config["message_time_s"] = fromPython(message_time_s);
        }
        if (!safe_insets.is_none()) {
            config["safe_insets"] = fromPython(safe_insets);
        }
        if (!menu_page.is_none()) {
            config["menu_page"] = fromPython(menu_page);
        }
        nlohmann::json output;
        requireResult(rtapi::hudCommand("status", config, output));
        return toPython(output);
    }, py::arg("canvas_size") = py::none(), py::arg("widget") = py::none(),
       py::arg("message_time_s") = py::none(), py::arg("safe_insets") = py::none(),
       py::arg("menu_page") = py::none());
    hud.def("apply_template", [](const std::string &name) {
        nlohmann::json output;
        requireResult(rtapi::hudCommand("apply_template", {{"template", name}}, output));
        return toPython(output);
    }, py::arg("template"));
    hud.def("menu", [](const std::string &action) {
        nlohmann::json output;
        requireResult(rtapi::hudCommand("menu", {{"action", action}}, output));
        return toPython(output);
    }, py::arg("action"));
    hud.def(
        "configure",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::hudCommand("configure", fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict());
    hud.def(
        "set_widget",
        [](const py::dict &widget) {
            nlohmann::json output;
            requireResult(rtapi::hudCommand("set_widget", fromPython(widget), output));
            return toPython(output);
        },
        py::arg("widget") = py::dict());
    hud.def(
        "remove_widget",
        [](const std::string &id) {
            nlohmann::json output;
            nlohmann::json cfg = nlohmann::json::object();
            cfg["id"] = id;
            requireResult(rtapi::hudCommand("remove_widget", cfg, output));
            return toPython(output);
        },
        py::arg("id"));
    hud.def("clear", [] {
        nlohmann::json output;
        requireResult(rtapi::hudCommand("clear", nlohmann::json::object(), output));
        return toPython(output);
    });
    hud.def(
        "animate",
        [](const std::string &widget, const std::string &anim, double duration_s) {
            nlohmann::json output;
            nlohmann::json cfg{{"widget", widget}, {"anim", anim}};
            if (duration_s > 0.0) {
                cfg["duration_s"] = duration_s;
            }
            requireResult(rtapi::hudCommand("animate", cfg, output));
            return toPython(output);
        },
        py::arg("widget"), py::arg("anim"), py::arg("duration_s") = 0.0,
        "Run a runtime animation on a HUD widget: anim is pulse | flash | blink | enter | exit "
        "(uses the widget's authored `anim` block, else defaults; duration_s 0 = authored). "
        "Does not edit the authored HUD; an exit keeps the widget hidden until enter.");
    hud.def(
        "briefing",
        [](const py::object &config) {
            nlohmann::json output;
            nlohmann::json cfg = config.is_none() ? nlohmann::json::object() : fromPython(config);
            requireResult(rtapi::hudCommand("briefing", cfg, output));
            return toPython(output);
        },
        py::arg("config") = py::none(),
        "Control the typewriter mission briefing overlay: operation = start | advance | skip | "
        "stop | status; start accepts lines, anchor (top_right|top_left|center|bottom_center), "
        "pause_mode (live_locked|frozen|none), chars_per_sec, hold_s, audio_cue, skippable.");
    hud.def(
        "toast",
        [](const std::string &text, double duration_s) {
            nlohmann::json output;
            requireResult(rtapi::hudToast(text, duration_s, output));
            return toPython(output);
        },
        py::arg("text"), py::arg("duration_s") = 3.0);
}
} // namespace rtpy
