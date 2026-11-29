#include "RtPythonGame.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiHud.h"
#include "Api/RtApiObserve.h"
#include "RtPyCommon.h"

namespace py = pybind11;
namespace {
nlohmann::json fromPython(const py::dict &value) {
    const auto text = py::cast<std::string>(py::module_::import("json").attr("dumps")(value));
    return nlohmann::json::parse(text);
}
py::object toPython(const nlohmann::json &value) {
    return py::module_::import("json").attr("loads")(value.dump());
}
} // namespace

namespace rtpy {
void registerGameBindings(py::module_ &module) {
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
        py::arg("operation") = "status");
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
        "Manage entity components (interactable, trigger_volume, mover, health, tags).");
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
