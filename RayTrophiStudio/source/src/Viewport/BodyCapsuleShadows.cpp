#include "Viewport/BodyCapsuleShadows.h"

#include "Input/BodyProxy.h"

#include <array>
#include <cstring>

namespace RayFusion {
namespace {

struct CapsuleBlock {
    std::uint32_t meta[4];
    float capsules[kBodyCapsuleShadowMax * 2][4];
};
static_assert(sizeof(CapsuleBlock) == kBodyCapsuleShadowBytes, "capsule shadow GLSL ABI");

std::uint32_t g_last_count = 0;
VkBuffer g_last_buffer = VK_NULL_HANDLE;

} // namespace

std::uint32_t bodyCapsuleShadowCount() {
    return g_last_count;
}

void recordBodyCapsuleShadows(VkCommandBuffer cmd, VkBuffer buffer) {
    if (!cmd || !buffer) {
        return;
    }
    auto &rig = Input::bodyProxies();
    rig.refresh(Input::bodyPoses());
    CapsuleBlock block{};
    std::uint32_t count = 0;
    for (const auto &entry : rig.persons()) {
        for (const auto &capsule : entry.second.bones) {
            if (!capsule.active || count >= kBodyCapsuleShadowMax) {
                continue;
            }
            float *a = block.capsules[2 * count];
            float *b = block.capsules[2 * count + 1];
            a[0] = capsule.a.x; a[1] = capsule.a.y; a[2] = capsule.a.z; a[3] = capsule.radius;
            b[0] = capsule.b.x; b[1] = capsule.b.y; b[2] = capsule.b.z; b[3] = 0.0f;
            ++count;
        }
    }
    // A recreated buffer starts zeroed (memset at creation), so "zero again" needs no write.
    if (count == 0 && (g_last_count == 0 || buffer != g_last_buffer)) {
        g_last_count = 0;
        g_last_buffer = buffer;
        return;
    }
    block.meta[0] = count;
    const VkDeviceSize bytes = 16u + static_cast<VkDeviceSize>(count) * 32u;

    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = kPreviewSceneGlobalsBytes;
    barrier.size = bytes;
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    vkCmdUpdateBuffer(cmd, buffer, kPreviewSceneGlobalsBytes, bytes, &block);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0,
                         nullptr);
    g_last_count = count;
    g_last_buffer = buffer;
}

} // namespace RayFusion
