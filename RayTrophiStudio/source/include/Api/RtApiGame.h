#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
#include <string>
namespace rtapi {
Result gameSessionCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output);
Result postGameEvent(const nlohmann::json &event);
Result getGameRules(nlohmann::json &output);
// Registered game modules: {modules, actions[{type,module}], events[{type,module}]}.
Result gameModules(nlohmann::json &output);
Result setGameModuleEnabled(const std::string &module, bool enabled, nlohmann::json &output);
Result gamePlayerCamera(const std::string &operation, const nlohmann::json &config,
                        nlohmann::json &output);
// Engine camera shake (Game/CameraShake.h): status | trigger | clear. trigger config:
// amplitude_m, angle_deg, duration_s, frequency_hz (defaults as the camera.shake action).
// Applied by the camera owner (character controller) on the next rendered frame.
Result gameCameraShake(const std::string &operation, const nlohmann::json &config,
                       nlohmann::json &output);
// Studio play test: start | stop | status | pause | resume | step | eject | possess.
// start: live simulation clock, the balloon demo started when its design says
// autostart (as a Player project load does), particles as billboards only,
// background stepping. stop restores the previous clock mode and stops a demo
// the play test started; paint and balloons stay as they are.
Result gamePlaytest(const std::string &operation, nlohmann::json &output);
struct GameDebugOverlaySettings {
    bool colliders = false;
    bool triggers = false;
    bool domains = false;
    bool paths = false;
};
GameDebugOverlaySettings gameDebugOverlaySettings();
Result gameDebugOverlay(const nlohmann::json& config, nlohmann::json& output);
Result gameInspectorWorkspace(const std::string& mode, nlohmann::json& output);
// Virtual player input injection (works in Studio Playtest and Player without OS focus).
Result gameInputInject(const nlohmann::json &config, nlohmann::json &output);
// Scoped gameplay blackboard (persistent/scene/entity variables + built-in timers).
Result gameBlackboardCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output);
// Entity component registry (interactable, trigger_volume, mover, health, tags).
Result gameComponentsCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output);
// Generalized Rules v2 (condition trees + delayed sequential action runner).
Result gameRulesV2Command(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output);
// Query terrain/fluid surface properties (height, material_tag, friction, wetness, ice, snow, flow).
Result gameSurfaceQuery(const nlohmann::json &config, nlohmann::json &output);
// Read or override the explicit RuntimeQualityTier (mobile_low_power | desktop_balanced | desktop_high).
Result gameRuntimeTier(const nlohmann::json &config, nlohmann::json &output);
// 2.5D navigation grid & A* pathfinding: status | bake | find_path | sample | clear.
Result gameNavigationCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output);
// General NPC agent runtime control: status | set_goal | clear_goal | set_state | set_waypoints.
Result gameNpcCommand(const std::string &operation, const nlohmann::json &config,
                      nlohmann::json &output);
// Deterministic NPC RL training & live PolicyBrain: status | reset | step | observe | attach_policy | detach_policy.
Result gameRlCommand(const std::string &operation, const nlohmann::json &config,
                     nlohmann::json &output);
// Sandboxed Lua-style runtime gameplay scripting: status | load | run | clear | set_enabled.
Result gameScriptCommand(const std::string &operation, const nlohmann::json &config,
                         nlohmann::json &output);
// Canonical 1-click Player game packager (Studio-only, runs scripts/package_player.ps1 -> dist/RayTrophiPlayer).
Result gameBuildPackage(const nlohmann::json &config, nlohmann::json &output);
} // namespace rtapi
