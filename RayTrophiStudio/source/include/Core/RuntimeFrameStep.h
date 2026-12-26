#pragma once

#include "Core/RuntimeSimulationClock.h"
#include "json.hpp"

#include <string_view>

struct SceneData;
class Renderer;
namespace Backend {
class IBackend;
}

namespace AppRuntime {

enum class RuntimeQualityTier : int {
    MobileLowPower = 0,
    DesktopBalanced = 1,
    DesktopHigh = 2
};

RuntimeQualityTier detectDefaultQualityTier();
RuntimeQualityTier currentQualityTier();
void setQualityTier(RuntimeQualityTier tier);
void setLowPowerGpuDetected(bool low_power);
bool isLowPowerGpuDetected();
const char *qualityTierName(RuntimeQualityTier tier);
bool parseQualityTier(std::string_view name, RuntimeQualityTier &out);
nlohmann::json qualityTierProfileJson(RuntimeQualityTier tier);

struct FrameStepInput {
    float dt_seconds = 0.0f;
    float animation_time_s = 0.0f;
    bool live_mode = true;
    bool playing = false;
    bool defer_compute_submit = true;
    Backend::IBackend *backend = nullptr;
};

struct FrameStepResult {
    bool camera_changed = false;
    bool actor_changed = false;
    bool interaction_hint = false;
    bool animation_updated = false;
    bool foliage_updated = false;            // wind moved: redraw
    bool foliage_transforms_changed = false; // CPU wind rewrote instance matrices
    SimulationClockResult clock{};
};

// Shared canonical runtime frame step (Studio Playtest & PC/Android Player):
// PlayerCharacterController -> Animation -> SimulationClock (Jolt + Game::tickRuntime
// + Blackboard/Components/RulesV2/SimBridge/HudCanvas) -> FoliageWindSystem.
FrameStepResult stepRuntimeFrame(SceneData &scene, Renderer &renderer, const FrameStepInput &input);

} // namespace AppRuntime
