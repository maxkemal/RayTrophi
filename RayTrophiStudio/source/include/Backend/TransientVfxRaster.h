#pragma once

#include "Game/TransientVfx.h"
#include <vulkan/vulkan.h>
#include <functional>
#include <string>

class Matrix4x4;
class Vec3;
class Light;

namespace Backend::TransientVfxRaster {
struct DrawInstance : Game::TransientVfx::Instance {
    bool automaticLight = false;
    std::array<float, 3> actorRotation{};
};
using Frame = std::vector<DrawInstance>;

// Call before acquiring the next command buffer. Release only after the
// viewport has retired submissions which reference the previous target.
Frame prepare(const void* owner, VkImageView target, VkExtent2D size,
              const std::function<void()>& drain, bool& dirty);
void release(const void* owner, bool keepPipelines = false);
void record(const void* owner, VkDevice device, VkPhysicalDevice physical,
            VkCommandBuffer cmd, const std::string& dir, VkImage colorImage, VkImageView color,
            VkImage depth, VkImageView depthView, VkExtent2D size, VkFormat format,
            const Matrix4x4& viewProjection, const Vec3& eye, Frame& frame,
            const std::vector<std::shared_ptr<Light>>& lights, bool temporal = false);
} // namespace Backend::TransientVfxRaster
