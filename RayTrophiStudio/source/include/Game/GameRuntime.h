#pragma once
#include "Vec3.h"
#include "json.hpp"
#include <cstdint>
#include <string>

struct SceneData;
class Camera;
namespace RayTrophiSim::JoltIntegration { class JoltWorld; }
union SDL_Event;
namespace AppRuntime { struct CharacterControllerChanges; }
namespace Game {
bool runtimeCommand(SceneData &scene, const std::string &operation, const nlohmann::json &config,
                    nlohmann::json &output, std::string &error);
void tickRuntime(SceneData &scene, double dt);
void resetRuntime();
bool postExternalEvent(const nlohmann::json &value, std::string &error);
const nlohmann::json& authoredSession();
bool setAuthoredSession(SceneData& scene, const nlohmann::json& config, std::string& error);
bool startAuthoredSession(SceneData& scene, std::string& error);
void endAuthoredSession();
// Undo entity.spawn / entity.despawn performed by rules during the session that
// is ending (GameCoreActionsWorld.cpp). Safe to call with nothing recorded.
void restoreRuntimeEntities(SceneData& scene);
void loadPlayerController(const std::string& project_path);
bool preparePlayerController(SceneData& scene);
AppRuntime::CharacterControllerChanges tickPlayerController(SceneData& scene, float dt);

struct InteractionTarget {
    std::string kind;             // provider kind ("door", "balloon"); empty = none
    int index = -1;
    Vec3 position{0.0f};
    std::uint64_t revision = 0;
    bool reach_animation = false; // copied from the provider
    explicit operator bool() const { return !kind.empty(); }
};
InteractionTarget pickInteractionTarget(SceneData& scene,
    const RayTrophiSim::JoltIntegration::JoltWorld& collision, const Vec3& player,
    const Vec3& view_origin, const Vec3& view_direction, float reach);
bool activateInteractionTarget(SceneData& scene, const InteractionTarget& target);
nlohmann::json doorStatusJson();
void drawPlayerInteractionHint(const Camera& camera);

// Studio play test (2026-11-18): Studio runs the room the way the Player does -
// live simulation clock, particles drawn ONLY as billboards (no RT instance
// pools in the raster viewport), and the main loop keeps stepping while the
// window is in the background. Started and stopped by rtapi::gamePlaytest
// (Game panel, IPC game.playtest); the Player is always in this state.
struct PlaytestState {
    bool active = false;
    bool paused = false;
    bool ejected = false;
    bool step_pending = false;
    bool stepping_frame = false;
    std::uint64_t steps_completed = 0;
    bool previous_timeline_mode = true;   // restored by stop
    double started_seconds = 0.0;         // steady clock, for status
    bool restore_rendered_shading = false;
};
PlaytestState &playtest();
inline bool playtestActive() { return playtest().active; }
#ifndef RT_PLAYER
inline constexpr float kStudioPlaytestStepSeconds = 1.0f / 60.0f;
void beginStudioPlaytestFrame(bool can_step);
bool consumeStudioPlaytestStep();
void releaseStudioPlaytestInput(bool clear_virtual);
bool prepareStudioPlayer(SceneData& scene, const std::string& project_path, std::string& error);
void stopStudioPlayer(SceneData& scene);
bool routeStudioPlaytestInput(const SDL_Event& event, bool blocked);
bool tickStudioPlayer(SceneData& scene, float dt, bool blocked);
bool studioPlayerOwnsCamera();
bool studioPlayerOwnsInteraction();
float studioPlayerAnimationTime(float timeline_time);
#endif
} // namespace Game
