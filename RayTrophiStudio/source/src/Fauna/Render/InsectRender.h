#pragma once

#include "InsectRenderStats.h"

#include <cstdint>
#include <string>
#include <vulkan/vulkan.h>

class Matrix4x4;
class Vec3;
namespace Water {
struct WaterSkyLighting;
}

// Instanced drawing of the insects Fauna::drawFrame() publishes and of the animals (R3) of
// Fauna::animalPoses(). It decides nothing and keeps only how far an animal has eased into its
// posture; an empty frame costs one comparison. Main thread only. The ray traced views do
// not show insects yet (LIVING_WORLD_PLAN.md, K10); InsectRenderStats.h tells what was drawn.
namespace Fauna::Render {

struct Target {
    VkImageView color = VK_NULL_HANDLE; // GENERAL layout before and after
    VkImageView depth = VK_NULL_HANDLE; // D32, DEPTH_STENCIL_ATTACHMENT_OPTIMAL before and after
    VkImageView motion = VK_NULL_HANDLE; // RG16F, shader-read layout outside the pass
    const Matrix4x4* current = nullptr; // unjittered camera matrices
    const Matrix4x4* previous = nullptr;
    VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkExtent2D image{}; // of both images
    VkExtent2D scene{}; // the part that is drawn
    unsigned coverageFrame = 0;
    bool encoded = false; // the target holds display values, not scene light
};

// True while the poses differ from the ones last drawn, so a still scene can rest.
bool wantsFrame();
// Whether record() has anything to do; ask before preparing the light for it.
bool hasLife();
void resetMotion(const void* owner);
// Outside a render pass. Records nothing and returns 0 when there is no insect in view.
uint32_t record(const void* owner, VkDevice device, VkPhysicalDevice physical, VkCommandBuffer cmd,
                const std::string& shader_dir, const Target& target, const Matrix4x4& view_projection,
                const Vec3& eye, const Water::WaterSkyLighting& sky);
// Call where the owner destroys its images; no submission of the owner may be in flight.
void release(const void* owner, bool keep_pipelines);

} // namespace Fauna::Render
