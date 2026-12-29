#pragma once

#include <vulkan/vulkan.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace VulkanRT {
// One owner per logical device. Only the joined RT build worker touches these handles.
class RTPipelineLibraries {
public:
    using Indices = std::vector<uint32_t>;
    using Create = std::function<VkResult(VkRayTracingPipelineCreateInfoKHR&, VkPipelineCache,
                                          VkPipeline&, const Indices&)>;
    using Timing = std::function<void(const std::string&, double)>;

    struct Result {
        Indices linkedIndex; // Original SBT record -> group in the linked pipeline.
        size_t loadedBytes = 0;
        unsigned reused = 0;
        unsigned compiled = 0;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    std::atomic<bool> optimizerReady{false};
    bool cacheControl = false;
    VkPhysicalDevicePipelineCreationCacheControlFeatures cacheFeatures{};
    void appendCacheControl(VkPhysicalDevice gpu, void**& next, uint32_t apiVersion) {
        if (apiVersion < VK_API_VERSION_1_3) return;
        cacheFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
        VkPhysicalDeviceFeatures2 query{};
        query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        query.pNext = &cacheFeatures;
        vkGetPhysicalDeviceFeatures2(gpu, &query);
        cacheControl = cacheFeatures.pipelineCreationCacheControl == VK_TRUE;
        if (cacheControl) {
            *next = &cacheFeatures;
            next = &cacheFeatures.pNext;
        }
    }

    RTPipelineLibraries() = default;
    RTPipelineLibraries(const RTPipelineLibraries&) = delete;
    RTPipelineLibraries& operator=(const RTPipelineLibraries&) = delete;
    ~RTPipelineLibraries();

    VkResult build(VkDevice device, const VkPhysicalDeviceProperties& properties,
                   const std::filesystem::path& cacheBase,
                   const VkRayTracingPipelineCreateInfoKHR& source,
                   const std::vector<uint64_t>& stageHashes, const Create& create,
                   const Timing& timing, Result& result);
    static uint64_t digest(const std::vector<uint32_t>& words);

private:
    struct Entry {
        uint64_t hash = 0;
        VkPipeline handle = VK_NULL_HANDLE;
    };
    VkDevice owner = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::array<Entry, 6> entries{};
};
}
