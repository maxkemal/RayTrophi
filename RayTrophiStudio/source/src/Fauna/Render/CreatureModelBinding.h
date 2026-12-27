#pragma once

#include "CreatureModelGpu.h"
#include "../ModelSpec.h"
#include "Fauna/AnimalWorld.h"
#include "Fauna/BirdWorld.h"
#include "Fauna/FishWorld.h"
#include <type_traits>

namespace Fauna::Render {
// Shadow, RT and raster consult the same simulation key, even when they cull or
// sort different subsets. CreatureInstances uses this same domain separation.
template<class Pose>
bool selectModel(VkDevice device, const std::shared_ptr<const ModelSpec>& spec,
                 const Pose& p, ModelDraw& draw) {
    if (!spec) return false;
    auto selected = spec;
    CreatureMotion motion;
    motion.speedMps = p.speed_mps;
    Vec3 up;
    float scale = 1.f, strideM = 0;
    if constexpr (std::is_same_v<Pose, AnimalPose>) {
        motion.kind = CreatureKind::Animal;
        motion.animal = p.act;
        if (p.female && spec->femaleModel) {
            selected = spec->femaleModel;
        }
        draw.tint = p.coatTint;
        motion.initialPhase = p.stride;
        scale = p.scale;
        // A recipe brings its own stride; the species may have borrowed another animal's behaviour.
        strideM = selected->recipe ? 0.f : p.stride_m;
        up = p.up;
    } else {
        up = flightUp(p.yaw, p.pitch);
        if constexpr (std::is_same_v<Pose, BirdPose>) {
            motion.kind = CreatureKind::Bird;
            motion.bird = p.state;
            motion.birdAction = p.action;
            motion.wingCycles = p.wing_phase / 6.2831853f;
            strideM = p.action == BirdAction::Escape ? spec->runStride : spec->walkStride;
            motion.initialPhase = p.wing_phase / 6.2831853f;
            motion.birdPoseDriven = true;
            motion.flapPower = p.flap_power;
            motion.wingFold = p.wing_fold;
            motion.tailFan = p.tail_fan;
            motion.legsDown = p.legs_down;
            motion.headYaw = p.head_yaw;
            motion.headPitch = p.head_pitch;
        } else {
            motion.kind = CreatureKind::Fish;
            motion.fish = p.state;
            motion.initialPhase = p.tail_phase / 6.2831853f;
        }
    }
    const uint64_t id = LiveWorld::hashKey(p.key) * 4u + static_cast<uint64_t>(motion.kind);
    return scale > 0 && modelDraw(device, selected, id, p.at, scale, up, p.yaw, motion, draw, strideM);
}
} // namespace Fauna::Render
