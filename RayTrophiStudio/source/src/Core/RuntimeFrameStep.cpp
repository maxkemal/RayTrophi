#include "Core/RuntimeFrameStep.h"
#include "Core/PlayerThirdPersonController.h"
#include "FoliageWindSystem.h"
#include "Game/GameRuntime.h"
#include "Renderer.h"
#include "globals.h"
#include "scene_data.h"

#include <atomic>

namespace AppRuntime {
namespace {

std::atomic<int> g_runtime_quality_tier{-1};

} // namespace

RuntimeQualityTier detectDefaultQualityTier() {
#ifdef __ANDROID__
    return RuntimeQualityTier::MobileLowPower;
#else
    return RuntimeQualityTier::DesktopBalanced;
#endif
}

RuntimeQualityTier currentQualityTier() {
    const int stored = g_runtime_quality_tier.load(std::memory_order_acquire);
    if (stored >= static_cast<int>(RuntimeQualityTier::MobileLowPower) &&
        stored <= static_cast<int>(RuntimeQualityTier::DesktopHigh)) {
        return static_cast<RuntimeQualityTier>(stored);
    }
    return detectDefaultQualityTier();
}

void setQualityTier(RuntimeQualityTier tier) {
    g_runtime_quality_tier.store(static_cast<int>(tier), std::memory_order_release);
}

const char *qualityTierName(RuntimeQualityTier tier) {
    switch (tier) {
    case RuntimeQualityTier::MobileLowPower:
        return "mobile_low_power";
    case RuntimeQualityTier::DesktopBalanced:
        return "desktop_balanced";
    case RuntimeQualityTier::DesktopHigh:
        return "desktop_high";
    }
    return "desktop_balanced";
}

bool parseQualityTier(std::string_view name, RuntimeQualityTier &out) {
    if (name == "mobile_low_power" || name == "MobileLowPower") {
        out = RuntimeQualityTier::MobileLowPower;
        return true;
    }
    if (name == "desktop_balanced" || name == "DesktopBalanced") {
        out = RuntimeQualityTier::DesktopBalanced;
        return true;
    }
    if (name == "desktop_high" || name == "DesktopHigh") {
        out = RuntimeQualityTier::DesktopHigh;
        return true;
    }
    return false;
}

nlohmann::json qualityTierProfileJson(RuntimeQualityTier tier) {
    nlohmann::json j = nlohmann::json::object();
    j["tier"] = qualityTierName(tier);
    j["default_tier"] = qualityTierName(detectDefaultQualityTier());
    switch (tier) {
    case RuntimeQualityTier::MobileLowPower:
        j["shadow_atlas_size"] = 2048;
        j["foliage_wind_enabled"] = true;
        j["taa_default"] = false;
        j["rt_shadow_default"] = false;
        break;
    case RuntimeQualityTier::DesktopBalanced:
        j["shadow_atlas_size"] = 4096;
        j["foliage_wind_enabled"] = true;
        j["taa_default"] = true;
        j["rt_shadow_default"] = false;
        break;
    case RuntimeQualityTier::DesktopHigh:
        j["shadow_atlas_size"] = 4096;
        j["foliage_wind_enabled"] = true;
        j["taa_default"] = true;
        j["rt_shadow_default"] = true;
        break;
    }
    return j;
}

FrameStepResult stepRuntimeFrame(SceneData &scene, Renderer &renderer,
                                 const FrameStepInput &input) {
    FrameStepResult result;

    // 1. Third-person controller & virtual input queue
    const auto third_person = Game::tickPlayerController(scene, input.dt_seconds);
    result.camera_changed = third_person.camera;
    result.actor_changed = third_person.actor;
    result.interaction_hint = third_person.interaction_hint;
    if (third_person.actor) {
        g_gpu_refit_pending = true;
    }

    // 2. Skeletal / node animation evaluation
    result.animation_updated =
        renderer.updateAnimationState(scene, input.animation_time_s, false, false);
    if (result.animation_updated) {
        g_gpu_refit_pending = true;
    }

    // 3. Shared simulation clock (Jolt + Game::tickRuntime + Blackboard/RulesV2/SimBridge/HUD)
    SimulationClockInput clock_in;
    clock_in.dt_seconds = input.dt_seconds;
    clock_in.defer_compute_submit = input.defer_compute_submit;
    clock_in.playing = input.playing;
    clock_in.live_mode = input.live_mode;
    result.clock = simulationClock().tick(scene, clock_in);

    // 4. Foliage wind deformation (shared between Studio Playtest and Player)
    const auto wind = FoliageWindSystem::update(scene, input.animation_time_s, input.backend);
    result.foliage_updated = wind.any_cpu_update || wind.gpu_deform_applied;

    return result;
}

} // namespace AppRuntime
