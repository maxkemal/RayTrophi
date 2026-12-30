#include "Core/RuntimeFrameStep.h"
#include "Animation/DeferredCpuSkinning.h"
#include "Backend/VulkanBackend.h"
#include "../Fauna/FaunaSceneFeed.h"
#include "Core/ContactPoseScope.h"
#include "Core/PlayerAtmosphere.h"
#include "Core/PlayerCharacterController.h"
#include "FoliageWindSystem.h"
#include "Game/GameRuntime.h"
#include "Game/GameStateMachine.h"
#include "PerfProfile.h"
#include "Renderer.h"
#include "globals.h"
#include "scene_data.h"

#include <atomic>

namespace AppRuntime {
namespace {

std::atomic<int> g_runtime_quality_tier{-1};
std::atomic<bool> g_low_power_gpu_detected{false};

} // namespace

RuntimeQualityTier detectDefaultQualityTier() {
#ifdef __ANDROID__
    return RuntimeQualityTier::MobileLowPower;
#else
    return g_low_power_gpu_detected.load(std::memory_order_acquire)
        ? RuntimeQualityTier::MobileLowPower
        : RuntimeQualityTier::DesktopBalanced;
#endif
}

void setLowPowerGpuDetected(bool low_power) {
    g_low_power_gpu_detected.store(low_power, std::memory_order_release);
}

bool isLowPowerGpuDetected() {
    return g_low_power_gpu_detected.load(std::memory_order_acquire);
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
    ContactPoseScope contactPose(renderer.finalBoneMatrices);

    // 1. Character controller & virtual input queue
    AppRuntime::CharacterControllerChanges character{};
    {
        RTPERF_SCOPE("runtime.step.character_controller");
        character = Game::tickPlayerController(scene, input.dt_seconds);
    }
    result.camera_changed = character.camera;
    result.actor_changed = character.actor;
    result.interaction_hint = character.interaction_hint;
    if (character.actor) {
        g_gpu_refit_pending = true;
    }

    // 2. Skeletal / node animation evaluation (poses hold while game_state pauses)
    if (!Game::gameplayFrozen()) {
        RTPERF_SCOPE("runtime.step.animation");
        auto* vkAuthor=dynamic_cast<Backend::VulkanBackendAdapter*>(input.backend);
        auto* vkDevice=vkAuthor?vkAuthor->getVulkanDevice():nullptr;
        RigAuthoring::AuthoringGpuScope authorGpu(vkDevice&&vkDevice->isInitialized()&&vkDevice->hasSkinningPipeline());
        result.animation_updated =
            renderer.updateAnimationState(scene, input.animation_time_s, false, false);
    }
    if (result.animation_updated) {
        g_gpu_refit_pending = true;
    }

    // 3. Shared simulation clock (Jolt + Game::tickRuntime + Blackboard/RulesV2/SimBridge/HUD)
    SimulationClockInput clock_in;
    clock_in.dt_seconds = input.dt_seconds;
    clock_in.defer_compute_submit = input.defer_compute_submit;
    clock_in.playing = input.playing;
    clock_in.live_mode = input.live_mode;
    Fauna::setFaunaWorld(&renderer.world);
    clock_in.world = &renderer.world;
    result.clock = simulationClock().tick(scene, clock_in);

    // 4. Foliage wind deformation (shared between Studio Playtest and Player)
#ifdef RT_PLAYER
    if (stepPlayerWind(input.dt_seconds))
#endif
    {
        RTPERF_SCOPE("runtime.step.foliage_wind");
        const auto wind = FoliageWindSystem::update(scene, input.animation_time_s, input.backend);
        result.foliage_updated = wind.any_cpu_update || wind.gpu_deform_applied;
        result.foliage_transforms_changed = wind.any_cpu_update;
    }

    return result;
}

} // namespace AppRuntime
