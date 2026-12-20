#pragma once

#include "Backend/VulkanBackend.h"
#include "Backend/CloudParams.h"
#include "Device/SimulationPipelineCache.h"
#include "PerfProfile.h"
#include "globals.h"

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace Backend::CloudSceneBuild {

// Check the GPU packet, including local fog and the storm shell. A snow-covered
// surface alone still needs the weather field but not transport over geometry.
inline bool contributes(const CloudParamsGPU& p) {
    if ((p.fog[3] > 0.5f && p.layers[kCloudFogLayer].b[3] > 0.5f) ||
        p.precip[0] > 0 || p.precip3[3] > 0 || p.volume[0] > 0.5f ||
        (p.cirrus[0] >= 0.5f && p.cirrus[3] > 0)) {
        return true;
    }
    for (int i = 0; i < kCloudFogLayer; ++i) {
        const auto& layer = p.layers[i];
        if (layer.b[3] >= 0.5f && layer.b[0] > 0 && layer.a[2] > 0) {
            return true;
        }
    }
    for (const auto& event : p.lightning) {
        if (event.start[3] > 0) {
            return true;
        }
    }
    return false;
}

using Code = std::vector<uint32_t>;
using Compiler = bool (*)(VkDevice, const Code&, VkPipelineLayout, VkPipeline&, VkPipelineCache);

inline uint64_t stamp(const Code& code) {
    // Include the cloud raster layout revision, independent of file timestamps.
    uint64_t hash = 14695981039346656037ull ^ 1ull;
    for (uint32_t word : code) {
        hash = (hash ^ word) * 1099511628211ull;
    }
    return hash | 1ull;
}

inline VkPipeline build(VkDevice device, VkPhysicalDevice physical, VkPipelineLayout layout,
                        const Code& code, Compiler compile,
                        const std::shared_ptr<std::atomic_bool>& cancelled) {
    RTPERF_FRAME_SCOPE("startup.cloud.background");
    // Independent cache: saving/closing the viewport cache cannot contend with
    // the driver compiler. Serialize disk access between Studio device owners.
    static std::mutex disk;
    RayTrophiSim::SimulationPipelineCache cache;
    const auto key = stamp(code);
    {
        std::lock_guard<std::mutex> lock(disk);
        if (cancelled->load()) {
            return VK_NULL_HANDLE;
        }
        cache.open(device, physical, key, "cloud_scene");
        RTPERF_FRAME_SCOPE(cache.status().loaded ? "startup.cloud.cache_seed"
                                                : "startup.cloud.cache_empty");
    }
    // Once inside the driver we must keep the device and layout alive. Finish
    // saving the result even on exit so the next launch can reuse the work.
    if (cancelled->load()) {
        return VK_NULL_HANDLE;
    }
    VkPipeline pipeline = VK_NULL_HANDLE;
    {
        RTPERF_FRAME_SCOPE("startup.cloud.scene");
        if (!compile(device, code, layout, pipeline, cache.handle())) {
            return VK_NULL_HANDLE;
        }
    }
    if (cache.handle() && cache.status().enabled) {
        try {
            std::lock_guard<std::mutex> lock(disk);
            cache.markDirty();
            cache.save();
            RTPERF_FRAME_SCOPE(cache.status().saved_bytes ? "startup.cloud.cache_saved"
                                                         : "startup.cloud.cache_write_failed");
            cache.close();
        } catch (...) {
            vkDestroyPipeline(device, pipeline, nullptr);
            throw;
        }
    }
    return pipeline;
}

// The device owner alone touches Job. A worker retains only immutable SPIR-V
// and Vulkan handles whose lifetimes are fenced by destroyCloudRaster.
struct Job {
    Code code;
    std::future<VkPipeline> task;
    std::shared_ptr<std::atomic_bool> cancelled;
    bool failed = false;

    bool ready() const {
        return task.valid() &&
               task.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }

    void request(VulkanRT::VulkanDevice& owner, Compiler compile) {
        if (failed || task.valid() || code.empty()) {
            return;
        }
        try {
            RTPERF_FRAME_SCOPE("startup.cloud.enqueue");
            cancelled = std::make_shared<std::atomic_bool>(false);
            task = std::async(std::launch::async, build, owner.getDevice(),
                              owner.getPhysicalDevice(), owner.m_cloudRasterLayout,
                              std::move(code), compile, cancelled);
            code.clear();
        } catch (...) {
            failed = true;
            RTPERF_FRAME_SCOPE("startup.cloud.failed");
        }
    }

    VkPipeline take() noexcept {
        try {
            return task.get();
        } catch (...) {
            return VK_NULL_HANDLE;
        }
    }

    bool publish(VulkanRT::VulkanDevice& owner) {
        if (!ready()) {
            return false;
        }
        VkPipeline pipeline = take();
        if (!code.empty()) {
            // Hot reload superseded this build. Never install stale code.
            if (pipeline) {
                vkDestroyPipeline(owner.getDevice(), pipeline, nullptr);
            }
            return true;
        }
        if (!pipeline) {
            failed = true;
            RTPERF_FRAME_SCOPE("startup.cloud.failed");
            return false;
        }
        RTPERF_FRAME_SCOPE("startup.cloud.published");
        owner.m_cloudScenePipeline = pipeline;
        return true;
    }

    void retire(VkDevice device) {
        if (task.valid()) {
            RTPERF_FRAME_SCOPE("cloud.teardown.drain");
            cancelled->store(true);
            const auto start = std::chrono::steady_clock::now();
            if (auto pipeline = take()) {
                vkDestroyPipeline(device, pipeline, nullptr);
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
            SCENE_LOG_INFO("[CloudScene] Pending build drained in " +
                           std::to_string(ms.count()) + " ms");
        }
    }
};

bool ready(const VulkanRT::VulkanDevice* device);
bool publish(VulkanRT::VulkanDevice* device);
bool request(VulkanRT::VulkanDevice& device);

} // namespace Backend::CloudSceneBuild
