#include "Backend/VulkanRTPipelineLibraries.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <cstdlib>
#include <system_error>

namespace VulkanRT {
namespace {
using Clock = std::chrono::steady_clock;
using Stage = VkPipelineShaderStageCreateInfo;
using Group = VkRayTracingShaderGroupCreateInfoKHR;
using Indices = RTPipelineLibraries::Indices;
constexpr auto unused = VK_SHADER_UNUSED_KHR;
constexpr uint64_t basis = 14695981039346656037ull;
// RayPayload including vec3 padding, shadow vec4, CloudCall and hair vec4.
// Keep identical for every library and the executable. Recursion comes from source.
constexpr uint32_t payloadBytes = 128;
constexpr uint32_t attributeBytes = 16;
enum Bucket : size_t { Camera, Miss, Surface, Volume, Hair, Auxiliary };
constexpr const char* names[] = {"raygen", "miss", "surface", "volume", "hair", "auxiliary"};

void mix(uint64_t& hash, uint64_t word) {
    hash = (hash ^ word) * 1099511628211ull;
}

struct Part {
    std::vector<Stage> stages;
    std::vector<Group> groups;
    Indices originalStages, originalGroups;
    uint64_t hash = basis;

    void append(const VkRayTracingPipelineCreateInfoKHR& source, uint32_t index,
                const std::vector<uint64_t>& hashes) {
        Group group = source.pGroups[index];
        mix(hash, group.type);
        for (auto* id : {&group.generalShader, &group.closestHitShader,
                         &group.anyHitShader, &group.intersectionShader}) {
            if (*id != unused) {
                auto it = std::find(originalStages.begin(), originalStages.end(), *id);
                const auto local = static_cast<uint32_t>(it - originalStages.begin());
                if (it == originalStages.end()) {
                    originalStages.push_back(*id);
                    stages.push_back(source.pStages[*id]);
                    mix(hash, stages.back().stage);
                    mix(hash, hashes[*id]);
                }
                *id = local;
            }
            mix(hash, *id);
        }
        originalGroups.push_back(index);
        groups.push_back(group);
    }
};

// Fixed file per bucket. Store the shader digest and the driver blob together,
// so a partial write or a different device cannot pair data with a stale stamp.
struct DiskCache {
    VkDevice device;
    VkPipelineCache cache = VK_NULL_HANDLE;
    std::filesystem::path file;
    uint64_t hash;
    size_t loaded = 0;

    DiskCache(VkDevice dev, const VkPhysicalDeviceProperties& props,
              const std::filesystem::path& base, const char* suffix, uint64_t key)
        : device(dev), hash(key) {
        std::vector<char> bytes;
        if (!base.empty()) {
            file = base;
            file += std::string(".") + suffix;
            std::ifstream in(file, std::ios::binary);
            uint64_t stamp = 0, size = 0;
            in.read(reinterpret_cast<char*>(&stamp), sizeof(stamp));
            in.read(reinterpret_cast<char*>(&size), sizeof(size));
            if (in && stamp == hash && size >= sizeof(VkPipelineCacheHeaderVersionOne) &&
                size <= 512ull * 1024 * 1024) {
                bytes.resize(static_cast<size_t>(size));
                in.read(bytes.data(), static_cast<std::streamsize>(size));
                VkPipelineCacheHeaderVersionOne header{};
                std::memcpy(&header, bytes.data(), sizeof(header));
                if (!in || header.headerSize != sizeof(header) ||
                    header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
                    header.deviceID != props.deviceID || header.vendorID != props.vendorID ||
                    std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE)) {
                    bytes.clear();
                }
            }
        }
        VkPipelineCacheCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        info.initialDataSize = bytes.size();
        info.pInitialData = bytes.empty() ? nullptr : bytes.data();
        if (vkCreatePipelineCache(device, &info, nullptr, &cache) == VK_SUCCESS) {
            loaded = bytes.size();
        } else {
            cache = VK_NULL_HANDLE;
        }
    }

    void save() const {
        if (file.empty() || !cache) {
            return;
        }
        size_t size = 0;
        if (vkGetPipelineCacheData(device, cache, &size, nullptr) != VK_SUCCESS || !size) {
            return;
        }
        if (size == loaded) {
            return;
        }
        std::vector<char> data(size);
        if (vkGetPipelineCacheData(device, cache, &size, data.data()) != VK_SUCCESS) {
            return;
        }
        std::error_code ec;
        std::filesystem::create_directories(file.parent_path(), ec);
        if (ec) {
            return;
        }
        const uint64_t length = size;
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
        out.write(reinterpret_cast<const char*>(&length), sizeof(length));
        out.write(data.data(), static_cast<std::streamsize>(size));
    }

    ~DiskCache() {
        if (cache) {
            vkDestroyPipelineCache(device, cache, nullptr);
        }
    }
};

Bucket bucket(const VkRayTracingPipelineCreateInfoKHR& ci, uint32_t index, uint32_t surface) {
    const auto& group = ci.pGroups[index];
    if (group.generalShader != unused) {
        if (index == 0) {
            return Camera;
        }
        return ci.pStages[group.generalShader].stage == VK_SHADER_STAGE_MISS_BIT_KHR
            ? Miss : Auxiliary;
    }
    if (group.closestHitShader == surface) {
        return Surface; // Triangles and procedural spheres share closest-hit and any-hit.
    }
    // Hair may omit its any-hit on retry. Keep all remaining procedural hits
    // together when the group lacks an any-hit, including both volume stages.
    return group.anyHitShader == unused ? Volume : Hair;
}
}

uint64_t RTPipelineLibraries::digest(const std::vector<uint32_t>& words) {
    uint64_t hash = basis;
    for (auto word : words) {
        mix(hash, word);
    }
    return hash;
}

RTPipelineLibraries::~RTPipelineLibraries() {
    for (const auto& entry : entries) {
        if (entry.handle) {
            vkDestroyPipeline(owner, entry.handle, nullptr);
        }
    }
}

VkResult RTPipelineLibraries::build(VkDevice device, const VkPhysicalDeviceProperties& properties,
                                    const std::filesystem::path& cacheBase,
                                    const VkRayTracingPipelineCreateInfoKHR& source,
                                    const std::vector<uint64_t>& stageHashes, const Create& create,
                                    const Timing& timing, Result& result) {
    result = {};
    if (!device || !source.layout || !source.groupCount || stageHashes.size() != source.stageCount ||
        (owner && (device != owner || layout != source.layout))) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    owner = device;
    layout = source.layout;
    VkRayTracingPipelineInterfaceCreateInfoKHR iface{};
    iface.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR;
    iface.maxPipelineRayPayloadSize = payloadBytes;
    iface.maxPipelineRayHitAttributeSize = attributeBytes;
    uint32_t surface = unused;
    for (uint32_t i = 0; i < source.groupCount; ++i) {
        const auto& g = source.pGroups[i];
        if (g.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR) {
            surface = g.closestHitShader;
        }
        for (auto id : {g.generalShader, g.closestHitShader, g.anyHitShader, g.intersectionShader}) {
            if (id != unused && id >= source.stageCount) {
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }
    std::array<Part, 6> parts;
    for (uint32_t i = 0; i < source.groupCount; ++i) {
        parts[bucket(source, i, surface)].append(source, i, stageHashes);
    }
    std::vector<VkPipeline> handles;
    result.linkedIndex.resize(source.groupCount);
    uint32_t linked = 0;
    uint64_t linkHash = basis;
    for (size_t slot = 0; slot < parts.size(); ++slot) {
        auto& part = parts[slot];
        if (part.groups.empty()) {
            continue;
        }
        for (uint32_t record : part.originalGroups) {
            result.linkedIndex[record] = linked++;
        }
        mix(part.hash, payloadBytes);
        mix(part.hash, attributeBytes);
        mix(part.hash, source.maxPipelineRayRecursionDepth);
        mix(linkHash, slot);
        mix(linkHash, part.hash);
    }

    // Run the expensive volume compilation alongside the other independent
    // libraries. Keep the original library order for linking and SBT indices.
    struct BuildResult {
        VkResult status = VK_SUCCESS;
        size_t loaded = 0;
        double seconds = 0.0;
        bool reused = false;
    };
    std::array<BuildResult, 6> builds{};
    auto compilePart = [&](size_t slot) {
        const auto& part = parts[slot];
        auto& report = builds[slot];
        auto& entry = entries[slot];
        if (part.groups.empty()) {
            return;
        }
        if (entry.handle && entry.hash == part.hash) {
            report.reused = true;
            return;
        }
        const auto start = Clock::now();
        DiskCache disk(device, properties, cacheBase, names[slot], part.hash);
        report.loaded = disk.loaded;
        auto ci = source;
        ci.flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        ci.pLibraryInterface = &iface;
        ci.stageCount = static_cast<uint32_t>(part.stages.size());
        ci.pStages = part.stages.data();
        ci.groupCount = static_cast<uint32_t>(part.groups.size());
        ci.pGroups = part.groups.data();
        VkPipeline fresh = VK_NULL_HANDLE;
        report.status = create(ci, disk.cache, fresh, part.originalStages);
        report.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (report.status != VK_SUCCESS) {
            if (fresh) {
                vkDestroyPipeline(device, fresh, nullptr);
            }
            return;
        }
        if (entry.handle) {
            vkDestroyPipeline(device, entry.handle, nullptr);
        }
        entry = {part.hash, fresh};
        disk.save();
    };

    const char* serial = std::getenv("RT_VK_LIBRARY_SERIAL");
    const char* limit = std::getenv("RT_VK_RT_COMPILE_THREADS");
    const bool allowParallel = !(serial && std::strcmp(serial, "1") == 0) &&
        !(limit && (std::strcmp(limit, "0") == 0 || std::strcmp(limit, "1") == 0));
    std::future<void> volume;
    if (allowParallel && !parts[Volume].groups.empty() &&
        (!entries[Volume].handle || entries[Volume].hash != parts[Volume].hash)) {
        volume = std::async(std::launch::async | std::launch::deferred, compilePart, Volume);
    }
    for (size_t slot = 0; slot < parts.size(); ++slot) {
        if (slot == Volume && volume.valid()) {
            continue;
        }
        compilePart(slot);
        if (builds[slot].status != VK_SUCCESS) {
            break;
        }
    }
    if (volume.valid()) {
        volume.get();
    }
    if (builds[Volume].status == VK_ERROR_DEVICE_LOST) {
        return VK_ERROR_DEVICE_LOST;
    }
    for (size_t slot = 0; slot < parts.size(); ++slot) {
        if (parts[slot].groups.empty()) {
            continue;
        }
        const auto& report = builds[slot];
        const std::string label = std::string("library.") + names[slot];
        timing(report.reused ? label + ".reused" : label, report.seconds);
        if (report.status != VK_SUCCESS) {
            return report.status;
        }
        result.loadedBytes += report.loaded;
        if (report.reused) {
            ++result.reused;
        } else {
            ++result.compiled;
        }
        handles.push_back(entries[slot].handle);
    }

    VkPipelineLibraryCreateInfoKHR libraries{};
    libraries.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
    libraries.libraryCount = static_cast<uint32_t>(handles.size());
    libraries.pLibraries = handles.data();
    auto link = source;
    link.pLibraryInfo = &libraries;
    link.pLibraryInterface = &iface;
    link.stageCount = link.groupCount = 0;
    link.pStages = nullptr;
    link.pGroups = nullptr;
    DiskCache disk(device, properties, cacheBase, "link", linkHash);
    result.loadedBytes += disk.loaded;
    const auto start = Clock::now();
    VkResult r = create(link, disk.cache, result.pipeline, {});
    timing("link", std::chrono::duration<double>(Clock::now() - start).count());
    if (r == VK_SUCCESS) {
        disk.save();
    }
    return r;
}
}
