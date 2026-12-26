#pragma once
#include <vulkan/vulkan.h>
#include <array>
#include "InsectDetail.h"
#include "BirdDetail.h"
#include <cstdint>
#include <string>
class Vec3;

namespace Fauna::Render {
class FaunaShadow {
    struct Pose {
        float x, y, z, yaw;
        float length, height, width, phase;
        float neck, head, fold, bird;
        float nx, ny, nz, glide;
    };
    static_assert(sizeof(Pose) == 64);
    InsectDetail insects;
    BirdDetail birdDetail;
    std::array<Pose, 28> rows{};
    std::array<uint32_t, 28> modelCorners{};
    VkPipeline modelPipeline = VK_NULL_HANDLE;
    bool triedModel = false;
    unsigned count = 0;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool failed = false;
    bool create(VkDevice, VkRenderPass, VkPipelineLayout, const std::string&, bool model = false);
public:
    uint64_t prepare(const Vec3&, VkDevice, VkRenderPass, VkPipelineLayout,
                     const std::string&, VkPhysicalDevice, float pixels);
    unsigned draw(VkCommandBuffer, VkPipelineLayout) const;
    void release(VkDevice);
};
}
