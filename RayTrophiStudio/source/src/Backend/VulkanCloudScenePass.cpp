#include "Backend/VulkanBackend.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "Atmosphere/ObjectSnow.h"
#include "Backend/CloudParams.h"
#include "LightInfluence.h"
#include "SnowLocalLights.h"
#include "CloudSceneBuild.h"
#include "SpotLight.h"

#include <algorithm>
#include <cmath>

namespace Backend {
namespace {

SnowLocalLights selectSnowLights(const std::vector<std::shared_ptr<Light>>& lights,
                                 const Vec3& eye, const Vec3& forward) {
    SnowLocalLights result{};
    float scores[4]{};
    for (const auto& light : lights) {
        if (!light || !light->visible || !(light->intensity > 0.0f) ||
            (light->type() != LightType::Point && light->type() != LightType::Spot)) {
            continue;
        }
        const Vec3 delta = light->position - eye;
        const float distance2 = delta.length_squared();
        if (distance2 > 32.0f * 32.0f) {
            continue;
        }
        const auto bound = LightInfluence::bound(*light);
        const float range = bound.range > 0.0f ? (std::min)(bound.range, 18.0f) : 18.0f;
        const float along = std::clamp(delta.x * forward.x + delta.y * forward.y +
                                       delta.z * forward.z, 0.0f, 12.0f);
        const float lateral2 = (delta - forward * along).length_squared();
        const Vec3 energy = light->color * (std::min)(light->intensity, 1e6f);
        const float score = LightInfluence::maxComponent(energy) /
                            (1.0f + lateral2 + 0.12f * distance2);
        if (!(score > scores[3])) {
            continue;
        }

        Vec3 direction(0.0f);
        float outer = -2.0f;
        float inner = 1.0f;
        if (light->type() == LightType::Spot) {
            const auto* spot = dynamic_cast<const SpotLight*>(light.get());
            if (!spot || light->direction.length_squared() < 1e-8f) {
                continue;
            }
            const float angle = spot->getAngleDegrees() * 0.01745329252f;
            outer = std::cos(angle);
            inner = std::cos(angle * 0.8f);
            direction = light->direction.normalize();
        }
        int slot = 3;
        while (slot > 0 && score > scores[slot - 1]) {
            scores[slot] = scores[slot - 1];
            result.lamps[slot] = result.lamps[slot - 1];
            --slot;
        }
        scores[slot] = score;
        const Vec3& p = light->position;
        const Vec3& lo = bound.boxMin;
        const Vec3& hi = bound.boxMax;
        result.lamps[slot] = {
            {p.x, p.y, p.z, range},
            {energy.x, energy.y, energy.z, LightInfluence::falloffExponent(*light)},
            {direction.x, direction.y, direction.z, outer},
            {lo.x, lo.y, lo.z, inner},
            {hi.x, hi.y, hi.z, bound.hasBox ? 1.0f : 0.0f}
        };
    }
    return result;
}

void uploadSnowLights(VkCommandBuffer cmd, VkBuffer buffer, const SnowLocalLights& lamps) {
    constexpr VkDeviceSize offset = sizeof(CloudRasterFrameGPU) +
                                    sizeof(atmosphere::surface::Packet) +
                                    sizeof(atmosphere::surface::ObjectSnow);
    static_assert(offset % 16 == 0);
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.buffer = buffer;
    barrier.offset = offset;
    barrier.size = sizeof(lamps);
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
    vkCmdUpdateBuffer(cmd, buffer, offset, sizeof(lamps), &lamps);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

} // namespace

void VulkanBackendAdapter::recordCloudScenePass(VkCommandBuffer cmd, uint32_t width,
                                               uint32_t height, float depthA,
                                               float depthB, float depthC) {
    if (!m_device || !m_cloudRtRendering || !m_cloudRasterWritten ||
        m_camera.orthographic || m_viewportMode != ViewportMode::MaterialPreview) {
        return;
    }
    if (!cmd || !CloudSceneBuild::request(*m_device)) {
        return;
    }
    if (m_device->m_cloudRasterFrameBuf.buffer &&
        m_cachedClouds.precipitation.near_enabled) {
        const Vec3 forward = (m_camera.lookAt - m_camera.origin).normalize();
        uploadSnowLights(cmd, m_device->m_cloudRasterFrameBuf.buffer,
                         selectSnowLights(m_cachedLights, m_camera.origin, forward));
    }
    m_device->recordCloudScene(cmd, m_interactiveViewport.hdrColorImage.view,
                              m_interactiveViewport.depthImage.view,
                              m_interactiveViewport.postSampler, width, height,
                              depthA, depthB, depthC,
                              static_cast<uint32_t>((std::clamp)(
                                  m_cachedClouds.quality.realtime_steps, 16, 512)));
}

} // namespace Backend
