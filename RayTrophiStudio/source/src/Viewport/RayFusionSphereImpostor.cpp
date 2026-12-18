#include "Backend/VulkanMaterialTextureBinding.h"
#include "Viewport/RayFusionSphereImpostor.h"

#include "Backend/VulkanBackend.h"
#include "Fluid/FluidRenderProxy.h"
#include "InstanceGroup.h"
#include "MaterialManager.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "Viewport/ViewportPipelineCache.h"
#include "globals.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>

namespace RayFusion {
namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kMinInstanceCapacity = 256u;

std::vector<uint32_t> loadSpvWords(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return {};
    }
    const std::streamsize byteSize = file.tellg();
    if (byteSize < 20 || (byteSize % static_cast<std::streamsize>(sizeof(uint32_t))) != 0) {
        return {};
    }
    std::vector<uint32_t> words(static_cast<std::size_t>(byteSize) / sizeof(uint32_t));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(words.data()), byteSize)) {
        return {};
    }
    if (words[0] != kSpirvMagic) {
        return {};
    }
    return words;
}

VkShaderModule createShaderModuleFromFile(VkDevice device, const std::string& path) {
    const std::vector<uint32_t> words = loadSpvWords(path);
    if (words.empty()) {
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = words.size() * sizeof(uint32_t);
    smci.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return module;
}

uint64_t hashMixBytes(uint64_t seed, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        seed ^= static_cast<uint64_t>(bytes[i]);
        seed *= 1099511628211ull;
    }
    return seed;
}

uint64_t computeSpecializationHash(const VkSpecializationInfo* specInfo) {
    if (!specInfo) {
        return 0ull;
    }
    uint64_t h = 1469598103934665603ull;
    h = hashMixBytes(h, &specInfo->mapEntryCount, sizeof(specInfo->mapEntryCount));
    if (specInfo->mapEntryCount > 0u && specInfo->pMapEntries != nullptr) {
        h = hashMixBytes(
            h,
            specInfo->pMapEntries,
            static_cast<std::size_t>(specInfo->mapEntryCount) * sizeof(VkSpecializationMapEntry));
    }
    h = hashMixBytes(h, &specInfo->dataSize, sizeof(specInfo->dataSize));
    if (specInfo->dataSize > 0u && specInfo->pData != nullptr) {
        h = hashMixBytes(h, specInfo->pData, specInfo->dataSize);
    }
    return h == 0ull ? 1ull : h;
}

uint32_t findHostVisibleMemoryType(VkPhysicalDevice physicalDevice,
                                   uint32_t typeFilter,
                                   bool& outCoherent) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    const VkMemoryPropertyFlags preferred =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) != 0u &&
            (memProps.memoryTypes[i].propertyFlags & preferred) == preferred) {
            outCoherent = true;
            return i;
        }
    }
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) != 0u &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
            outCoherent = false;
            return i;
        }
    }
    return UINT32_MAX;
}

bool createDepthOnlySpherePipeline(VkDevice vkDevice,
                                   VkRenderPass renderPass,
                                   VkPipelineLayout layout,
                                   VkSampleCountFlagBits samples,
                                   uint32_t colorAttachmentCount,
                                   bool enableDepthBias,
                                   const std::string& shaderDir,
                                   VkPipeline& outPipeline) {
    if (vkDevice == VK_NULL_HANDLE || renderPass == VK_NULL_HANDLE || layout == VK_NULL_HANDLE) {
        return false;
    }

    const std::string vertPath = shaderDir + "/material_preview_sphere_shadow.spv";
    const std::string fragPath = shaderDir + "/material_preview_sphere_shadow_frag.spv";
    if (!std::filesystem::exists(vertPath) || !std::filesystem::exists(fragPath)) {
        SCENE_LOG_WARN("[RayFusionSphereImpostor] Missing depth/shadow sphere shaders: " +
                       vertPath + " / " + fragPath);
        return false;
    }

    VkShaderModule vertModule = createShaderModuleFromFile(vkDevice, vertPath);
    VkShaderModule fragModule = createShaderModuleFromFile(vkDevice, fragPath);
    if (vertModule == VK_NULL_HANDLE || fragModule == VK_NULL_HANDLE) {
        if (vertModule != VK_NULL_HANDLE) vkDestroyShaderModule(vkDevice, vertModule, nullptr);
        if (fragModule != VK_NULL_HANDLE) vkDestroyShaderModule(vkDevice, fragModule, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0u;
    binding.stride = sizeof(RayFusionSphereInstance);
    binding.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

    VkVertexInputAttributeDescription attrib{};
    attrib.location = 0u;
    attrib.binding = 0u;
    attrib.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attrib.offset = offsetof(RayFusionSphereInstance, center_x);

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1u;
    vi.pVertexBindingDescriptions = &binding;
    vi.vertexAttributeDescriptionCount = 1u;
    vi.pVertexAttributeDescriptions = &attrib;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1u;
    vp.scissorCount = 1u;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    if (enableDepthBias) {
        rs.depthBiasEnable = VK_TRUE;
        rs.depthBiasConstantFactor = 1.25f;
        rs.depthBiasClamp = 0.0f;
        rs.depthBiasSlopeFactor = 1.75f;
    }

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = samples;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    std::array<VkPipelineColorBlendAttachmentState, 4> blendAttachments{};
    for (uint32_t i = 0; i < colorAttachmentCount; ++i) {
        blendAttachments[i].blendEnable = VK_FALSE;
        blendAttachments[i].colorWriteMask = 0u;
    }

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = colorAttachmentCount;
    cb.pAttachments = colorAttachmentCount > 0u ? blendAttachments.data() : nullptr;

    const VkDynamicState dynStates[2] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2u;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pci.stageCount = 2u;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = layout;
    pci.renderPass = renderPass;
    pci.subpass = 0u;

    VkPipeline created = VK_NULL_HANDLE;
    const VkResult res = vkCreateGraphicsPipelines(
        vkDevice,
        Backend::currentViewportPipelineCache(vkDevice),
        1u,
        &pci,
        nullptr,
        &created);

    vkDestroyShaderModule(vkDevice, vertModule, nullptr);
    vkDestroyShaderModule(vkDevice, fragModule, nullptr);

    if (res != VK_SUCCESS) {
        if (created != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, created, nullptr);
        }
        SCENE_LOG_WARN("[RayFusionSphereImpostor] Failed to create depth/shadow pipeline, VkResult=" +
                       std::to_string(static_cast<int>(res)));
        return false;
    }

    Backend::markViewportPipelineCacheDirty(vkDevice);
    if (outPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(vkDevice, outPipeline, nullptr);
    }
    outPipeline = created;
    return true;
}

uint32_t resolveSourceMaterial(const ScatterSource& source) {
    for (const auto& mesh : source.flat_meshes) {
        if (!mesh || !mesh->geometry || mesh->geometry->indices.empty()) {
            continue;
        }
        const uint16_t* ids = mesh->geometry->get_material_ids();
        if (!ids) {
            continue;
        }
        const uint32_t firstVertex = mesh->geometry->indices.front();
        if (firstVertex >= mesh->geometry->get_vertex_count()) {
            continue;
        }
        const uint16_t id = ids[firstVertex];
        return id == MaterialManager::INVALID_MATERIAL_ID ? 0u : static_cast<uint32_t>(id);
    }

    const auto* triangles = source.centered_triangles_ptr
        ? source.centered_triangles_ptr.get()
        : &source.triangles;
    if (triangles && !triangles->empty() && triangles->front()) {
        const uint16_t id = triangles->front()->getMaterialID();
        return id == MaterialManager::INVALID_MATERIAL_ID ? 0u : static_cast<uint32_t>(id);
    }
    return 0u;
}

uint32_t resolveGroupFallbackMaterial(const InstanceGroup& group) {
    const auto* triangles = group.source_triangles_ptr
        ? group.source_triangles_ptr.get()
        : &group.source_triangles;
    if (triangles && !triangles->empty() && triangles->front()) {
        const uint16_t id = triangles->front()->getMaterialID();
        return id == MaterialManager::INVALID_MATERIAL_ID ? 0u : static_cast<uint32_t>(id);
    }
    return 0u;
}

uint64_t makeGroupCacheKey(const InstanceGroup& group) {
    if (group.id >= 0) {
        return static_cast<uint64_t>(group.id);
    }
    return (1ull << 63) | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&group));
}

void collectGroupSpheres(
    const InstanceGroup& group,
    SphereCloudSnapshot& out,
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>>& prevCache,
    std::unordered_set<uint64_t>& seenKeys) {
    if (!group.point_sphere_mode || group.rendered_rt_excluded || group.instances.empty()) {
        return;
    }

    const uint64_t groupKey = makeGroupCacheKey(group);
    seenKeys.insert(groupKey);

    std::vector<uint32_t> sourceMaterials;
    sourceMaterials.reserve(group.sources.size());
    for (const auto& source : group.sources) {
        sourceMaterials.push_back(resolveSourceMaterial(source));
    }
    const uint32_t fallbackMaterial = resolveGroupFallbackMaterial(group);

    const uint32_t children = (std::max)(1u, static_cast<uint32_t>(group.point_sphere_visual_children));
    const std::size_t slotCount = group.instances.size() * static_cast<std::size_t>(children);
    auto& prevVec = prevCache[groupKey];
    std::vector<std::array<float, 4>> nextPrev(slotCount, {0.0f, 0.0f, 0.0f, 0.0f});

    out.instances.reserve(out.instances.size() + slotCount);

    for (std::size_t parentIndex = 0; parentIndex < group.instances.size(); ++parentIndex) {
        const InstanceTransform& inst = group.instances[parentIndex];
        uint32_t matId = fallbackMaterial;
        if (!sourceMaterials.empty()) {
            int srcIdx = inst.source_index;
            if (srcIdx < 0 || srcIdx >= static_cast<int>(sourceMaterials.size())) {
                srcIdx = 0;
            }
            matId = sourceMaterials[static_cast<std::size_t>(srcIdx)];
        }

        for (uint32_t child = 0; child < children; ++child) {
            Vec3 center = inst.position;
            float radius = 0.0f;
            if (children <= 1u) {
                const float diameter = (std::max)({
                    std::abs(inst.scale.x),
                    std::abs(inst.scale.y),
                    std::abs(inst.scale.z)
                });
                radius = diameter * 0.5f;
            } else {
                InstanceTransform visualTransform;
                if (!RayTrophiSim::Fluid::resolveFluidRenderProxyTransform(
                        group,
                        static_cast<uint32_t>(parentIndex),
                        child,
                        visualTransform)) {
                    continue;
                }
                center = visualTransform.position;
                const float diameter = (std::max)({
                    std::abs(visualTransform.scale.x),
                    std::abs(visualTransform.scale.y),
                    std::abs(visualTransform.scale.z)
                });
                radius = diameter * 0.5f;
            }

            const bool valid =
                (radius > 0.0f) &&
                std::isfinite(radius) &&
                std::isfinite(center.x) &&
                std::isfinite(center.y) &&
                std::isfinite(center.z);
            if (!valid) {
                continue;
            }

            const std::size_t slot = parentIndex * static_cast<std::size_t>(children) + child;
            std::array<float, 4> prevSample{center.x, center.y, center.z, radius};
            if (slot < prevVec.size() &&
                prevVec[slot][3] > 0.0f &&
                std::isfinite(prevVec[slot][0]) &&
                std::isfinite(prevVec[slot][1]) &&
                std::isfinite(prevVec[slot][2]) &&
                std::isfinite(prevVec[slot][3])) {
                prevSample = prevVec[slot];
            }
            nextPrev[slot] = {center.x, center.y, center.z, radius};

            RayFusionSphereInstance record{};
            record.center_x = center.x;
            record.center_y = center.y;
            record.center_z = center.z;
            record.radius = radius;
            record.prev_x = prevSample[0];
            record.prev_y = prevSample[1];
            record.prev_z = prevSample[2];
            record.prev_radius = prevSample[3];
            record.material_id = matId;
            record.object_random = RayTrophiSim::Fluid::fluidRenderProxyObjectRandom(
                group, static_cast<uint32_t>(parentIndex), child);
            record.pad0 = 0u;
            record.pad1 = 0u;
            out.instances.push_back(record);

            const Vec3 bMin(center.x - radius, center.y - radius, center.z - radius);
            const Vec3 bMax(center.x + radius, center.y + radius, center.z + radius);
            if (!out.hasBounds) {
                out.boundsMin = bMin;
                out.boundsMax = bMax;
                out.hasBounds = true;
            } else {
                out.boundsMin.x = (std::min)(out.boundsMin.x, bMin.x);
                out.boundsMin.y = (std::min)(out.boundsMin.y, bMin.y);
                out.boundsMin.z = (std::min)(out.boundsMin.z, bMin.z);
                out.boundsMax.x = (std::max)(out.boundsMax.x, bMax.x);
                out.boundsMax.y = (std::max)(out.boundsMax.y, bMax.y);
                out.boundsMax.z = (std::max)(out.boundsMax.z, bMax.z);
            }
        }
    }

    prevVec.swap(nextPrev);
}

void pruneStalePrevCache(
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>>& prevCache,
    const std::unordered_set<uint64_t>& seenKeys) {
    for (auto it = prevCache.begin(); it != prevCache.end();) {
        if (seenKeys.find(it->first) == seenKeys.end()) {
            it = prevCache.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace

bool SphereImpostorRenderer::ensureBufferCapacity(VulkanRT::VulkanDevice& device,
                                                  VkDeviceSize requiredBytes) {
    if (requiredBytes <= m_capacityBytes &&
        m_buffer != VK_NULL_HANDLE &&
        m_mappedPtr != nullptr) {
        return true;
    }

    const VkDevice vkDevice = device.getDevice();
    const VkPhysicalDevice physicalDevice = device.getPhysicalDevice();
    if (vkDevice == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
        return false;
    }

    const VkDeviceSize minBytes =
        static_cast<VkDeviceSize>(kMinInstanceCapacity) * sizeof(RayFusionSphereInstance);
    const VkDeviceSize grownBytes = m_capacityBytes + m_capacityBytes / 2u;
    const VkDeviceSize allocBytes = (std::max)({requiredBytes, grownBytes, minBytes});

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = allocBytes;
    bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer newBuffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(vkDevice, &bci, nullptr, &newBuffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements memReq{};
    vkGetBufferMemoryRequirements(vkDevice, newBuffer, &memReq);

    bool coherent = true;
    const uint32_t memType =
        findHostVisibleMemoryType(physicalDevice, memReq.memoryTypeBits, coherent);
    if (memType == UINT32_MAX) {
        vkDestroyBuffer(vkDevice, newBuffer, nullptr);
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = memReq.size;
    mai.memoryTypeIndex = memType;

    VkDeviceMemory newMemory = VK_NULL_HANDLE;
    if (vkAllocateMemory(vkDevice, &mai, nullptr, &newMemory) != VK_SUCCESS) {
        vkDestroyBuffer(vkDevice, newBuffer, nullptr);
        return false;
    }

    if (vkBindBufferMemory(vkDevice, newBuffer, newMemory, 0) != VK_SUCCESS) {
        vkDestroyBuffer(vkDevice, newBuffer, nullptr);
        vkFreeMemory(vkDevice, newMemory, nullptr);
        return false;
    }

    void* newMapped = nullptr;
    if (vkMapMemory(vkDevice, newMemory, 0, allocBytes, 0, &newMapped) != VK_SUCCESS ||
        newMapped == nullptr) {
        vkDestroyBuffer(vkDevice, newBuffer, nullptr);
        vkFreeMemory(vkDevice, newMemory, nullptr);
        return false;
    }

    // Wait only when replacing an existing GPU buffer that may still be read in flight.
    if (m_buffer != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vkDevice);
        if (m_mappedPtr != nullptr && m_memory != VK_NULL_HANDLE) {
            vkUnmapMemory(vkDevice, m_memory);
        }
        vkDestroyBuffer(vkDevice, m_buffer, nullptr);
        if (m_memory != VK_NULL_HANDLE) {
            vkFreeMemory(vkDevice, m_memory, nullptr);
        }
    }

    m_buffer = newBuffer;
    m_memory = newMemory;
    m_mappedPtr = newMapped;
    m_capacityBytes = allocBytes;
    m_hostCoherent = coherent;
    return true;
}

bool SphereImpostorRenderer::upload(VulkanRT::VulkanDevice& device,
                                    const RayFusionSphereInstance* data,
                                    uint32_t count,
                                    const Vec3& boundsMin,
                                    const Vec3& boundsMax,
                                    uint64_t version) {
    if (count == 0u) {
        clear();
        m_version = version;
        return true;
    }
    if (data == nullptr) {
        return false;
    }

    const VkDeviceSize requiredBytes =
        static_cast<VkDeviceSize>(count) * sizeof(RayFusionSphereInstance);
    if (!ensureBufferCapacity(device, requiredBytes)) {
        return false;
    }

    std::memcpy(m_mappedPtr, data, static_cast<std::size_t>(requiredBytes));
    if (!m_hostCoherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = m_memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(device.getDevice(), 1u, &range);
    }

    m_sphereCount = count;
    m_boundsMin = boundsMin;
    m_boundsMax = boundsMax;
    m_hasBounds = std::isfinite(boundsMin.x) && std::isfinite(boundsMin.y) &&
                  std::isfinite(boundsMin.z) && std::isfinite(boundsMax.x) &&
                  std::isfinite(boundsMax.y) && std::isfinite(boundsMax.z) &&
                  boundsMin.x <= boundsMax.x && boundsMin.y <= boundsMax.y &&
                  boundsMin.z <= boundsMax.z;
    m_version = version;
    return true;
}

void SphereImpostorRenderer::clear() {
    m_sphereCount = 0u;
    m_boundsMin = Vec3(0.0f, 0.0f, 0.0f);
    m_boundsMax = Vec3(0.0f, 0.0f, 0.0f);
    m_hasBounds = false;
}

bool SphereImpostorRenderer::bounds(Vec3& outMin, Vec3& outMax) const {
    if (!m_hasBounds || m_sphereCount == 0u) {
        return false;
    }
    outMin = m_boundsMin;
    outMax = m_boundsMax;
    return true;
}

bool SphereImpostorRenderer::ensureHdrPipeline(VulkanRT::VulkanDevice& device,
                                             VkRenderPass hdrRenderPass,
                                             VkPipelineLayout layout,
                                             VkSampleCountFlagBits samples,
                                             const VkSpecializationInfo* specInfo,
                                             const std::string& shaderDir) {
    const VkDevice vkDevice = device.getDevice();
    if (vkDevice == VK_NULL_HANDLE || hdrRenderPass == VK_NULL_HANDLE || layout == VK_NULL_HANDLE) {
        return false;
    }

    const uint64_t specHash = computeSpecializationHash(specInfo);
    if (m_hdrPipeline != VK_NULL_HANDLE &&
        m_hdrRenderPass == hdrRenderPass &&
        m_hdrLayout == layout &&
        m_hdrSamples == samples &&
        m_hdrSpecHash == specHash) {
        return true;
    }

    const std::string vertPath = shaderDir + "/material_preview_sphere.spv";
    const std::string fragPath = shaderDir + Backend::MaterialTextureBinding::shaderName(device, "/material_preview_sphere_frag.spv");
    if (!std::filesystem::exists(vertPath) || !std::filesystem::exists(fragPath)) {
        SCENE_LOG_WARN("[RayFusionSphereImpostor] Missing HDR sphere shaders: " +
                       vertPath + " / " + fragPath);
        return false;
    }

    VkShaderModule vertModule = createShaderModuleFromFile(vkDevice, vertPath);
    VkShaderModule fragModule = createShaderModuleFromFile(vkDevice, fragPath);
    if (vertModule == VK_NULL_HANDLE || fragModule == VK_NULL_HANDLE) {
        if (vertModule != VK_NULL_HANDLE) vkDestroyShaderModule(vkDevice, vertModule, nullptr);
        if (fragModule != VK_NULL_HANDLE) vkDestroyShaderModule(vkDevice, fragModule, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName = "main";
    stages[1].pSpecializationInfo = specInfo;

    VkVertexInputBindingDescription binding{};
    binding.binding = 0u;
    binding.stride = sizeof(RayFusionSphereInstance);
    binding.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

    VkVertexInputAttributeDescription attribs[3]{};
    attribs[0].location = 0u;
    attribs[0].binding = 0u;
    attribs[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attribs[0].offset = offsetof(RayFusionSphereInstance, center_x);

    attribs[1].location = 1u;
    attribs[1].binding = 0u;
    attribs[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attribs[1].offset = offsetof(RayFusionSphereInstance, prev_x);

    attribs[2].location = 2u;
    attribs[2].binding = 0u;
    attribs[2].format = VK_FORMAT_R32G32B32A32_UINT;
    attribs[2].offset = offsetof(RayFusionSphereInstance, material_id);

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1u;
    vi.pVertexBindingDescriptions = &binding;
    vi.vertexAttributeDescriptionCount = 3u;
    vi.pVertexAttributeDescriptions = attribs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1u;
    vp.scissorCount = 1u;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = samples;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState attachments[4]{};
    attachments[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    attachments[0].blendEnable = VK_TRUE;
    attachments[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    attachments[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachments[0].colorBlendOp = VK_BLEND_OP_ADD;
    attachments[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    attachments[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachments[0].alphaBlendOp = VK_BLEND_OP_ADD;
    for (uint32_t i = 1u; i < 4u; ++i) {
        attachments[i].colorWriteMask = (i == 3u)
            ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT)
            : (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT);
        attachments[i].blendEnable = VK_FALSE;
    }

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 4u;
    cb.pAttachments = attachments;

    const VkDynamicState dynStates[2] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2u;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pci.stageCount = 2u;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = layout;
    pci.renderPass = hdrRenderPass;
    pci.subpass = 0u;

    VkPipeline created = VK_NULL_HANDLE;
    const VkResult res = vkCreateGraphicsPipelines(
        vkDevice,
        Backend::currentViewportPipelineCache(vkDevice),
        1u,
        &pci,
        nullptr,
        &created);

    vkDestroyShaderModule(vkDevice, vertModule, nullptr);
    vkDestroyShaderModule(vkDevice, fragModule, nullptr);

    if (res != VK_SUCCESS) {
        if (created != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, created, nullptr);
        }
        SCENE_LOG_WARN("[RayFusionSphereImpostor] Failed to create HDR pipeline, VkResult=" +
                       std::to_string(static_cast<int>(res)));
        return false;
    }

    Backend::markViewportPipelineCacheDirty(vkDevice);
    if (m_hdrPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(vkDevice, m_hdrPipeline, nullptr);
    }
    m_hdrPipeline = created;
    m_hdrRenderPass = hdrRenderPass;
    m_hdrLayout = layout;
    m_hdrSamples = samples;
    m_hdrSpecHash = specHash;
    return true;
}

void SphereImpostorRenderer::invalidateHdrPipeline(VkDevice device) {
    if (m_hdrPipeline != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, m_hdrPipeline, nullptr);
    }
    m_hdrPipeline = VK_NULL_HANDLE;
    m_hdrRenderPass = VK_NULL_HANDLE;
    m_hdrLayout = VK_NULL_HANDLE;
    m_hdrSamples = VK_SAMPLE_COUNT_1_BIT;
    m_hdrSpecHash = 0;
}

bool SphereImpostorRenderer::ensureDepthPrepassPipeline(VulkanRT::VulkanDevice& device,
                                                      VkRenderPass hdrRenderPass,
                                                      VkPipelineLayout layout,
                                                      VkSampleCountFlagBits samples,
                                                      const std::string& shaderDir) {
    if (m_depthPrepassPipeline != VK_NULL_HANDLE &&
        m_depthPrepassRenderPass == hdrRenderPass &&
        m_depthPrepassLayout == layout &&
        m_depthPrepassSamples == samples) {
        return true;
    }
    if (!createDepthOnlySpherePipeline(
            device.getDevice(),
            hdrRenderPass,
            layout,
            samples,
            4u,
            false,
            shaderDir,
            m_depthPrepassPipeline)) {
        return false;
    }
    m_depthPrepassRenderPass = hdrRenderPass;
    m_depthPrepassLayout = layout;
    m_depthPrepassSamples = samples;
    return true;
}

bool SphereImpostorRenderer::ensureShadowAtlasPipeline(VulkanRT::VulkanDevice& device,
                                                     VkRenderPass shadowRenderPass,
                                                     VkPipelineLayout layout,
                                                     const std::string& shaderDir) {
    if (m_shadowAtlasPipeline != VK_NULL_HANDLE &&
        m_shadowRenderPass == shadowRenderPass &&
        m_shadowLayout == layout) {
        return true;
    }
    if (!createDepthOnlySpherePipeline(
            device.getDevice(),
            shadowRenderPass,
            layout,
            VK_SAMPLE_COUNT_1_BIT,
            0u,
            true,
            shaderDir,
            m_shadowAtlasPipeline)) {
        return false;
    }
    m_shadowRenderPass = shadowRenderPass;
    m_shadowLayout = layout;
    return true;
}

void SphereImpostorRenderer::recordHdrDraw(VkCommandBuffer cmd,
                                           VkPipelineLayout layout,
                                           VkDescriptorSet descSet,
                                           const RayFusionDrawPush& push) const {
    if (cmd == VK_NULL_HANDLE ||
        layout == VK_NULL_HANDLE ||
        descSet == VK_NULL_HANDLE ||
        m_hdrPipeline == VK_NULL_HANDLE ||
        m_buffer == VK_NULL_HANDLE ||
        m_sphereCount == 0u) {
        return;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_hdrPipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0u, 1u, &descSet, 0u, nullptr);
    vkCmdPushConstants(cmd,
                       layout,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0u,
                       sizeof(RayFusionDrawPush),
                       &push);
    const VkDeviceSize offset = 0u;
    vkCmdBindVertexBuffers(cmd, 0u, 1u, &m_buffer, &offset);
    vkCmdDraw(cmd, 6u, m_sphereCount, 0u, 0u);
}

void SphereImpostorRenderer::recordDepthPrepassDraw(VkCommandBuffer cmd,
                                                    VkPipelineLayout layout,
                                                    const RayFusionDrawPush& push) const {
    if (cmd == VK_NULL_HANDLE ||
        layout == VK_NULL_HANDLE ||
        m_depthPrepassPipeline == VK_NULL_HANDLE ||
        m_buffer == VK_NULL_HANDLE ||
        m_sphereCount == 0u) {
        return;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_depthPrepassPipeline);
    vkCmdPushConstants(cmd,
                       layout,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0u,
                       sizeof(RayFusionDrawPush),
                       &push);
    const VkDeviceSize offset = 0u;
    vkCmdBindVertexBuffers(cmd, 0u, 1u, &m_buffer, &offset);
    vkCmdDraw(cmd, 6u, m_sphereCount, 0u, 0u);
}

void SphereImpostorRenderer::recordShadowDraw(VkCommandBuffer cmd,
                                              VkPipelineLayout layout,
                                              const RayFusionDrawPush& push) const {
    if (cmd == VK_NULL_HANDLE ||
        layout == VK_NULL_HANDLE ||
        m_shadowAtlasPipeline == VK_NULL_HANDLE ||
        m_buffer == VK_NULL_HANDLE ||
        m_sphereCount == 0u) {
        return;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowAtlasPipeline);
    vkCmdPushConstants(cmd,
                       layout,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0u,
                       sizeof(RayFusionDrawPush),
                       &push);
    const VkDeviceSize offset = 0u;
    vkCmdBindVertexBuffers(cmd, 0u, 1u, &m_buffer, &offset);
    vkCmdDraw(cmd, 6u, m_sphereCount, 0u, 0u);
}

void SphereImpostorRenderer::destroy(VkDevice device) {
    if (device != VK_NULL_HANDLE) {
        if (m_hdrPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, m_hdrPipeline, nullptr);
        }
        if (m_depthPrepassPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, m_depthPrepassPipeline, nullptr);
        }
        if (m_shadowAtlasPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, m_shadowAtlasPipeline, nullptr);
        }
        if (m_mappedPtr != nullptr && m_memory != VK_NULL_HANDLE) {
            vkUnmapMemory(device, m_memory);
        }
        if (m_buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, m_buffer, nullptr);
        }
        if (m_memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, m_memory, nullptr);
        }
    }

    m_hdrPipeline = VK_NULL_HANDLE;
    m_hdrRenderPass = VK_NULL_HANDLE;
    m_hdrLayout = VK_NULL_HANDLE;
    m_hdrSamples = VK_SAMPLE_COUNT_1_BIT;
    m_hdrSpecHash = 0;

    m_depthPrepassPipeline = VK_NULL_HANDLE;
    m_depthPrepassRenderPass = VK_NULL_HANDLE;
    m_depthPrepassLayout = VK_NULL_HANDLE;
    m_depthPrepassSamples = VK_SAMPLE_COUNT_1_BIT;

    m_shadowAtlasPipeline = VK_NULL_HANDLE;
    m_shadowRenderPass = VK_NULL_HANDLE;
    m_shadowLayout = VK_NULL_HANDLE;

    m_buffer = VK_NULL_HANDLE;
    m_memory = VK_NULL_HANDLE;
    m_mappedPtr = nullptr;
    m_capacityBytes = 0;
    m_hostCoherent = true;

    clear();
    m_version = 0;
}

void collectRayFusionSpheres(
    const std::vector<std::shared_ptr<InstanceGroup>>& groups,
    SphereCloudSnapshot& out,
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>>& prevCache) {
    out.instances.clear();
    out.boundsMin = Vec3(0.0f, 0.0f, 0.0f);
    out.boundsMax = Vec3(0.0f, 0.0f, 0.0f);
    out.hasBounds = false;
    out.version = (out.version + 1u == 0u) ? 1u : (out.version + 1u);

    std::unordered_set<uint64_t> seenKeys;
    for (const auto& groupPtr : groups) {
        if (!groupPtr) {
            continue;
        }
        collectGroupSpheres(*groupPtr, out, prevCache, seenKeys);
    }
    pruneStalePrevCache(prevCache, seenKeys);
}

void collectRayFusionSpheres(
    const std::vector<InstanceGroup>& groups,
    SphereCloudSnapshot& out,
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>>& prevCache) {
    out.instances.clear();
    out.boundsMin = Vec3(0.0f, 0.0f, 0.0f);
    out.boundsMax = Vec3(0.0f, 0.0f, 0.0f);
    out.hasBounds = false;
    out.version = (out.version + 1u == 0u) ? 1u : (out.version + 1u);

    std::unordered_set<uint64_t> seenKeys;
    for (const auto& group : groups) {
        collectGroupSpheres(group, out, prevCache, seenKeys);
    }
    pruneStalePrevCache(prevCache, seenKeys);
}

} // namespace RayFusion
