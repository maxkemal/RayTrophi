#include "RtPythonGame.h"
#include "Api/RtApiAuthoringGraph.h"
#include "Api/RtApiGame.h"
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

    auto prefab = module.def_submodule("prefab", "Parameterized scene authoring");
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
    }, "List registered game modules with their action and event types.");
    game.def(
        "input_inject",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameInputInject(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Inject virtual player input (move, look_delta, action, sprint, interact, "
        "duration_s, replace, clear) without requiring OS window focus.");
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
        "Query terrain/fluid surface properties (height, material_tag, friction, wetness, ice, snow, flow).");
    game.def(
        "runtime_tier",
        [](const py::dict &config) {
            nlohmann::json output;
            requireResult(rtapi::gameRuntimeTier(fromPython(config), output));
            return toPython(output);
        },
        py::arg("config") = py::dict(),
        "Get or set explicit RuntimeQualityTier (mobile_low_power | desktop_balanced | desktop_high).");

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
        "Run engine-side scene invariants (bounds_finite, grounded_on_terrain, no_interpenetration).");

    auto hud = module.def_submodule("hud", "Data-driven HUDCanvas widgets and toast notifications");
    hud.def("status", [] {
        nlohmann::json output;
        requireResult(rtapi::hudCommand("status", nlohmann::json::object(), output));
        return toPython(output);
    });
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
        "toast",
        [](const std::string &text, double duration_s) {
            nlohmann::json output;
            requireResult(rtapi::hudToast(text, duration_s, output));
            return toPython(output);
        },
        py::arg("text"), py::arg("duration_s") = 3.0);
}
} // namespace rtpy
