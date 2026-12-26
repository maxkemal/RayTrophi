#include "Backend/VulkanBackend.h"
#include "../Fauna/FaunaHost.h"
#include "../Fauna/Render/InsectModelPass.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "../Fauna/FaunaSceneFeed.h"
#include "../Fauna/Render/InsectRenderStats.h"
#include "../Fauna/Render/SkyAmbient.h"
#include "World.h"
#include "Texture.h"

namespace VulkanRT {
namespace {
constexpr uint32_t capacity = 12500;

struct Lighting {
    float sunlight[4], ambient[4], sunView[4], sunWorld[4];
};
static_assert(sizeof(Lighting) == 64);

Vec3 rgb(float3 v) {
    return Vec3(v.x, v.y, v.z);
}

// Approximate cosine-weighted diffuse irradiance / pi, excluding the sun disc.
Vec3 skyLight(const WorldData& wd, const World& world) {
    if (wd.mode == WORLD_MODE_COLOR) {
        return rgb(wd.color) * wd.env_intensity;
    }
    const auto& n = wd.nishita;
    const auto* env = world.getHDRITexture();
    if (wd.mode == WORLD_MODE_HDRI && (!env || !env->is_loaded())) {
        return Vec3(0.f);
    }
    if (wd.mode == WORLD_MODE_NISHITA) {
        // A moving clock shifts the sun every frame: a tenth of a degree is invisible.
        static NishitaSkyParams from{};
        static Vec3 cached(0.f);
        static bool ready = false;
        NishitaSkyParams same = n;
        const float moved = (Vec3(n.sun_direction.x, n.sun_direction.y, n.sun_direction.z) -
                             Vec3(from.sun_direction.x, from.sun_direction.y, from.sun_direction.z)).length();
        same.sun_direction = from.sun_direction;
        same.sun_elevation = from.sun_elevation;
        same.sun_azimuth = from.sun_azimuth;
        if (!ready || moved > 0.0017f || std::memcmp(&same, &from, sizeof(same)) != 0) {
            cached = Fauna::Render::skyAmbient(n);
            from = n;
            ready = true;
        }
        return cached;
    }
    Vec3 sky(0.f);
    for (int i = 0; i < 8; ++i) {
        const float y = std::sqrt((i + 0.5f) / 8.f);
        const float az = i * 2.39996323f;
        if (wd.mode == WORLD_MODE_HDRI) {
            sky += env->get_color(0.5f + (az - wd.env_rotation) / 6.2831853f,
                                  1.f - std::acos(y) / 3.14159265f) * wd.env_intensity;
        }
    }
    return sky / 8.f;
}

Lighting lighting(const VkGpuLight& sun, Vec3 u, Vec3 v, Vec3 towardsEye) {
    Vec3 ambient(0.f);
    Vec3 direction(sun.direction[0], sun.direction[1], sun.direction[2]);
    const Vec3 flux = Vec3(sun.color[0], sun.color[1], sun.color[2]) * sun.color[3];
    if (const auto* world = Fauna::faunaWorld()) {
        // As in closesthit.rchit, Nishita contributes sky only. Direct light
        // comes from the scene's directional lights, even with a visible sky disc.
        ambient = skyLight(world->data, *world);
    }
    const float len = direction.length();
    if (!(len > 1e-6f) || direction.y <= 0.f || !(flux.length() > 0.f)) {
        return {{}, {ambient.x, ambient.y, ambient.z}, {}, {}};
    }
    direction = direction / len;
    return {{flux.x, flux.y, flux.z}, {ambient.x, ambient.y, ambient.z},
            {direction.dot(u) / u.length(), direction.dot(v) / v.length(),
             direction.dot(towardsEye) / towardsEye.length()},
            {direction.x, direction.y, direction.z}};
}

VkPipeline makePipeline(VkDevice device, VkPipelineLayout layout,
                        const std::vector<uint32_t>& code) {
    if (code.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = code.size() * sizeof(uint32_t);
    sm.pCode = code.data();
    VkShaderModule module{};
    if (vkCreateShaderModule(device, &sm, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.module = module;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.pName = "main";
    VkPipeline pipeline{};
    const auto result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
    vkDestroyShaderModule(device, module, nullptr);
    return result == VK_SUCCESS ? pipeline : VK_NULL_HANDLE;
}
} // namespace

struct VulkanDevice::FaunaResources {
    VkPipeline overlay{}, visibility{};
    BufferHandle frames[kFrameSlotCount]{};
    VkQueryPool timer{};
    double tickUs = 0;
    uint64_t mask = 0;
    uint64_t sequence = 0;
    Fauna::Render::RtStats prior[kFrameSlotCount]{};
};

void VulkanDevice::setFaunaSun(const std::vector<VkGpuLight>& lights) {
    m_faunaSun = {};
    // A single shadow ray covers the strongest above-horizon directional.
    float best = 0.f;
    for (const auto& light : lights) {
        if (light.position[3] != 1.f || light.direction[1] <= 0.f) continue;
        const auto& c = light.color;
        const float power = (0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]) * c[3];
        if (power > best) {
            m_faunaSun = light;
            best = power;
        }
    }
}

void VulkanDevice::releaseFaunaOverlay() {
    Fauna::Render::lastRtFrame() = {};
    if (!m_fauna) return;
    for (auto& frame : m_fauna->frames) {
        if (frame.buffer) destroyBuffer(frame);
    }
    vkDestroyPipeline(m_device, m_fauna->overlay, nullptr);
    vkDestroyPipeline(m_device, m_fauna->visibility, nullptr);
    vkDestroyQueryPool(m_device, m_fauna->timer, nullptr);
    m_fauna.reset();
}

void VulkanDevice::recordFaunaOverlay(VkCommandBuffer cmd, uint32_t w, uint32_t h,
                                      uint32_t slot) {
    auto& stats = Fauna::Render::lastRtFrame();
    stats = {};
    if (!acousticSurfacePosition || m_tmDebugView || m_pushConstantData.size() < 64 ||
        !w || !h || m_faunaShader.empty() || !m_capabilities.supportsBufferDeviceAddress) {
        return;
    }
    const auto insects = Fauna::drawFrame();
    if (insects.poses.empty()) return; // larger creatures are geometry, VulkanBackend_FaunaRt.cpp
    // Same projection as motionProject in raygen. Depth comes from position AOV xyz.
    float c[16];
    std::memcpy(c, m_pushConstantData.data(), sizeof(c));
    Vec3 eye(c[0], c[1], c[2]), ll(c[4], c[5], c[6]);
    Vec3 u(c[8], c[9], c[10]), v(c[12], c[13], c[14]);
    const Vec3 normal = u.cross(v);
    const float plane = (ll - eye).dot(normal);
    if (std::abs(plane) < 1e-10f) return;
    struct Stamp {
        float x, y, radius, distance;
        float red, green, blue, unused;
        float ox, oy, oz, phase;
        int32_t left, top;
        float facing, spread;
        float wx, wy, wz, visibility;
        float er, eg, eb, pad;
    };
    static_assert(sizeof(Stamp) == 96);
    std::vector<Stamp> stamps;
    auto add = [&](Vec3 at, float size, Vec3 color, float phase, float yaw, Vec3 glow) {
        if (stamps.size() >= capacity) return;
        const float along = (at - eye).dot(normal);
        if (!(along * plane > 0)) return;
        const float scale = plane / along;
        const Vec3 q = eye + (at - eye) * scale - ll;
        const float x = w * q.dot(u) / u.dot(u);
        const float y = h * (1 - q.dot(v) / v.dot(v));
        const float r = std::clamp(size * scale * h / v.length(), 1.5f, float((std::max)(w, h)));
        if (!(x + r >= 0 && y + r >= 0 && x - r < w && y - r < h)) return;
        const float facing = Vec3(std::sin(yaw), 0, std::cos(yaw)).dot(u) < 0 ? -1.f : 1.f;
        stamps.push_back({x, y, r, (at - eye).length(), color.x, color.y, color.z, 0.f,
                          eye.x, eye.y, eye.z, phase, int32_t(std::floor(x - r)),
                          int32_t(std::floor(y - r)), facing, 1.f,
                          at.x, at.y, at.z, 1.f, glow.x, glow.y, glow.z, 0.f});
    };
    for (const auto& p : insects.poses) {
        if (p.species >= insects.looks.size() || p.scale <= 0) continue;
        const auto& look = insects.looks[p.species];
        if (p.species < insects.species.size() && insects.species[p.species].modelSpec) {
            const auto& scenes = Fauna::Render::tracedInsects;
            const auto scene = scenes.find(m_device);
            if (scene != scenes.end() && scene->second.contains(Fauna::Render::insectId(p))) continue;
            const float span = p.scale * (std::max)(2 * look.wing_length_m, look.body_length_m);
            if (span * std::abs(plane) * h <= 1.5f * v.length() * (p.at - eye).length()) continue;
        }
        add(p.at, p.scale * (look.wing_length_m + look.body_length_m * 0.5f),
            look.wing_color, p.wing_phase, p.yaw, look.glow_color * p.glow);
    }
    if (stamps.empty()) return;
    std::stable_sort(stamps.begin(), stamps.end(), [](const auto& a, const auto& b) {
        return a.distance > b.distance;
    });
    if (!m_fauna) {
        m_fauna = std::make_shared<FaunaResources>();
        m_fauna->overlay = makePipeline(m_device, m_tonemapPipelineLayout, m_faunaShader);
        if (m_capabilities.supportsRayQuery) {
            m_fauna->visibility = makePipeline(m_device, m_tonemapPipelineLayout, m_faunaSunShader);
        }
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &count, families.data());
        const auto bits = families[m_computeQueueFamily].timestampValidBits;
        if (bits) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(m_physicalDevice, &props);
            m_fauna->tickUs = props.limits.timestampPeriod / 1000.0;
            m_fauna->mask = UINT64_MAX >> (64 - bits);
            VkQueryPoolCreateInfo pool{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            pool.queryType = VK_QUERY_TYPE_TIMESTAMP;
            pool.queryCount = 2 * kFrameSlotCount;
            if (vkCreateQueryPool(m_device, &pool, nullptr, &m_fauna->timer) != VK_SUCCESS) {
                m_fauna->timer = VK_NULL_HANDLE;
            }
        }
    }
    auto& res = *m_fauna;
    auto& buffer = res.frames[slot];
    if (!res.overlay) {
        stats.sunVisibility = "overlay_unavailable";
        return;
    }
    if (!buffer.buffer) {
        BufferCreateInfo ci;
        ci.size = sizeof(Lighting) + capacity * sizeof(Stamp);
        ci.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
        buffer = createBuffer(ci);
    }
    if (!buffer.deviceAddress) {
        stats.sunVisibility = "buffer_unavailable";
        return;
    }
    const Lighting light = lighting(m_faunaSun, u, v, normal * (plane < 0 ? 1.f : -1.f));
    stats.sequence = ++res.sequence;
    stats.drawn = static_cast<uint32_t>(stamps.size());
    // Capture the current AS address at record time. Never cache a descriptor by handle.
    VkDeviceAddress address = 0;
    if (light.sunWorld[1] <= 0.f) {
        stats.sunVisibility = "no_sun";
    } else if (m_faunaSun.area_u[3] != 0.f) {
        stats.sunVisibility = "shadows_disabled";
    } else if (!m_capabilities.supportsRayQuery) {
        stats.sunVisibility = "assumed_visible_no_ray_query";
    } else if (!res.visibility) {
        stats.sunVisibility = "assumed_visible_shader_unavailable";
    } else if (!m_tlas.accel || !m_tlas.deviceAddress || !m_tlasInstanceCount ||
               m_recordingGpuTlasBuild || !m_rtPipelineReady) {
        stats.sunVisibility = "assumed_visible_no_tlas";
    } else {
        stats.sunVisibility = "ray_query";
        address = m_tlas.deviceAddress;
    }

    // The caller waited for this slot's fence. Read its previous pair without blocking.
    if (res.timer) {
        auto& prior = res.prior[slot];
        uint64_t ticks[2]{};
        if (prior.drawn && vkGetQueryPoolResults(m_device, res.timer, slot * 2, 2,
                sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            stats.gpuUs = ((ticks[1] - ticks[0]) & res.mask) * res.tickUs;
            stats.sample = prior.sequence;
            stats.measured = prior.drawn;
            stats.measuredVisibility = prior.sunVisibility;
        }
        prior = stats;
        vkCmdResetQueryPool(cmd, res.timer, slot * 2, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, res.timer, slot * 2);
    }
    vkCmdUpdateBuffer(cmd, buffer.buffer, 0, sizeof(light), &light);
    const auto* bytes = reinterpret_cast<const uint8_t*>(stamps.data());
    const size_t sizeBytes = stamps.size() * sizeof(Stamp);
    for (size_t offset = 0; offset < sizeBytes; offset += 65536) {
        const auto chunk = (std::min)(sizeBytes - offset, size_t(65536));
        vkCmdUpdateBuffer(cmd, buffer.buffer, sizeof(light) + offset, chunk, bytes + offset);
    }
    VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    VkPipelineStageFlags src = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (address) {
        src |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        ready.srcAccessMask |= VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        ready.dstAccessMask |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    }
    vkCmdPipelineBarrier(cmd, src, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &ready, 0, nullptr, 0, nullptr);

    struct Prefix {
        VkDeviceAddress frame;
        uint32_t first, count;
        VkDeviceAddress tlas;
        uint32_t abi, reserved;
    } push{buffer.deviceAddress, 0, stats.drawn, address, 0xF9A90101u, 0};
    static_assert(sizeof(Prefix) == 32 && offsetof(Prefix, abi) == 24);
    auto dispatch = [&](uint32_t x, uint32_t y, uint32_t z) {
        vkCmdPushConstants(cmd, m_tonemapPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(push), &push);
        vkCmdDispatch(cmd, x, y, z);
    };
    if (address) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, res.visibility);
        dispatch((stats.drawn + 63) / 64, 1, 1);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, res.overlay);
    // Set zero and post constants stay bound. Batch disjoint stamps by dispatch Z.
    constexpr int kTiles = 32;
    std::array<uint32_t, kTiles> busy{};
    uint32_t groups = 0;
    auto flush = [&](uint32_t end) {
        VkMemoryBarrier wait{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        wait.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        wait.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        VkPipelineStageFlags dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (address && !push.first) dst |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst,
                             0, 1, &wait, 0, nullptr, 0, nullptr);
        dispatch(groups, groups, end - push.first);
        push.first = end;
        busy.fill(0);
        groups = 0;
    };
    for (uint32_t i = 0; i < stats.drawn; ++i) {
        const auto& s = stamps[i];
        const int side = 8 * int(std::ceil((2 * s.radius + 1) / 8));
        const auto tile = [&](int p, uint32_t size) {
            return std::clamp(int(int64_t(p) * kTiles / int64_t(size)), 0, kTiles - 1);
        };
        const int x0 = tile(s.left, w), x1 = tile(s.left + side, w);
        const int y0 = tile(s.top, h), y1 = tile(s.top + side, h);
        const uint32_t mask = (0xffffffffu >> (31 - (x1 - x0))) << x0;
        const uint32_t next = side / 8;
        bool shared = groups && (next > 2 * groups || groups > 2 * next);
        for (int y = y0; y <= y1; ++y) {
            shared |= (busy[size_t(y)] & mask) != 0;
        }
        if (shared) flush(i);
        groups = (std::max)(groups, next);
        for (int y = y0; y <= y1; ++y) {
            busy[size_t(y)] |= mask;
        }
    }
    flush(stats.drawn);
    if (res.timer) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, res.timer, slot * 2 + 1);
    }
}
} // namespace VulkanRT
