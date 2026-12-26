#pragma once

#include "CreatureInstances.h"
#include "Fauna/CreatureModel.h"
#include <memory>
#include <string>
#include <vulkan/vulkan.h>

namespace Fauna {
struct ModelSpec;

namespace Render {
struct ModelStatus {
    std::string state = "none", error;
    uint32_t triangles[3]{};
    uint64_t bytes = 0, textureBytes = 0, poseBytes = 0, gpuBytes = 0;
    std::string cache = "none";
    double idleSeconds = 0;
    bool retiring = false, rtReferenced = false;
};

struct ModelDraw {
    GpuBeast row{};
    uint16_t tint = 0;
    std::shared_ptr<const ModelSpec> spec;
    CreatureKind kind{};
    uint32_t corners[3]{};
    uint64_t offsets[3]{};
    float distances[2]{};
    float radius = 0;
    float maxFur = 0;
    uint32_t level(float metres, uint32_t projected) const;
    GpuBeast at(uint32_t lod) const;
};

// Main-thread publication. Only immutable CPU data crosses from the bake worker.
ModelStatus modelStatus(CreatureKind kind, const std::shared_ptr<const ModelSpec>& spec);
uint64_t modelMark();
void prepareModels(VkDevice device, VkPhysicalDevice physical);
void releaseModels(VkDevice device);
bool bindModel(VkDevice device, ModelDraw& draw);
bool modelDraw(VkDevice device, const std::shared_ptr<const ModelSpec>& spec,
               uint64_t id, Vec3 at, float scale, Vec3 up, float yaw,
               CreatureMotion motion, ModelDraw& out, float strideM = 0.f);
Vec3 flightUp(float yaw, float pitch);
} // namespace Render
} // namespace Fauna
