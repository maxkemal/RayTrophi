#pragma once

#include "CreatureModelBinding.h"
#include "../AnimalSceneFeed.h"
#include "../BirdSceneFeed.h"
#include "../FishSceneFeed.h"

namespace Fauna::Render {
template<class Pose, class Species>
bool poseModel(VkDevice device, uint32_t index, std::span<const Pose> poses,
               std::span<const Species> species, ModelDraw& out) {
    if (index >= poses.size()) return false;
    const auto& pose = poses[index];
    return pose.species < species.size() &&
           selectModel(device, species[pose.species].modelSpec, pose, out);
}

inline bool instanceModel(VkDevice device, const CreatureInstance& c, ModelDraw& out) {
    if (c.modelPose == UINT32_MAX) return false;
    switch (c.kind) {
    case CreatureKind::Animal:
        return poseModel(device, c.modelPose, animalPoses(), animalSpecies(), out);
    case CreatureKind::Bird:
        return poseModel(device, c.modelPose, birdPoses(), birdSpecies(), out);
    case CreatureKind::Insect:
        return false; // selected in the screen-size pass
    case CreatureKind::Fish:
        return poseModel(device, c.modelPose, fishPoses(), fishSpecies(), out);
    }
    return false;
}

struct ModelBatch {
    uint32_t corners = 0;
    std::vector<GpuBeast> rows;
    uint32_t first = 0;
};

// Instanced batches can mix species. Each row carries its own table address.
inline uint32_t appendModelBatch(std::vector<ModelBatch>& batches, const ModelDraw& model,
                             uint32_t lod) {
    const uint32_t corners = model.corners[lod];
    for (auto& batch : batches) {
        if (batch.corners == corners) {
            batch.rows.push_back(model.at(lod));
            return static_cast<uint32_t>(&batch - batches.data());
        }
    }
    batches.push_back({corners, {model.at(lod)}});
    return static_cast<uint32_t>(batches.size() - 1);
}
} // namespace Fauna::Render
