#pragma once
#include "PerfProfile.h"

#include "RayFusionShadowBuild.h"
#include "RayFusionShadowVolume.h"
#include "RayFusionShadowCells.h"
#include "RayFusionShadowGeometry.h"
#include "Viewport/LocalShadowInvalidation.h"
#include "RayFusion/ProbeBounce.h"
#include "Backend/ObjectRayVisibility.h"
#include "Backend/VulkanTlasGeneration.h"
#include <algorithm>
#include "Viewport/RasterGpuCull.h"
#include <array>
#include <cstring>
#include <fstream>

namespace Backend {

// One private TLAS for shadow queries. The scene TLAS, hit order and full-detail
// addresses used by secondary rays and acoustics never change here.
struct RayFusionShadowInstances {
    using Device = VulkanRT::VulkanDevice;
    using Buffer = VulkanRT::BufferHandle;
    using Usage = VulkanRT::BufferUsage;
    static constexpr auto flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

    struct Edit {
        uint32_t source = UINT32_MAX;
        uint32_t originalPlusOne = 0;
        uint64_t address = 0;
    };
    static_assert(sizeof(Edit) == 16);
    static_assert(sizeof(VkAccelerationStructureInstanceKHR) == 64);

    VkDescriptorSetLayout setLayout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    VkAccelerationStructureKHR tlas{};
    Buffer backing{}, scratch{}, instances{}, edits{};
    VkDeviceAddress alignedScratch = 0;
    uint32_t capacity = 0;
    uint64_t generation = 0;
    uint64_t windGeneration = 0;
    uint64_t sceneGeneration = 0;
    std::array<VkBuffer, 5> bound{};
    std::vector<Edit> changes;
    RayFusionShadowCells spatial;
    uint32_t sourceCount = 0;
    uint32_t fallbackCount = 0;
    uint32_t windCount = 0;
    uint32_t reducedCount = 0;
    uint32_t extraGroups = 0;
    uint64_t groupBoxPairs = 0;
    uint64_t groupBoxOverlaps = 0;
    uint32_t groupPending = 0;
    uint32_t groupCooldown = 0;
    struct GroupRestore {
        uint32_t slot;
        uint64_t materialIds;
        uint64_t page;
        uint64_t publication;
    };
    std::vector<GroupRestore> restoreGroups;

    template<class Placements>
    bool pagesCurrent(const ShadowGeometry& scene, const Placements& placements,
                      const MeshletMegaBuffer* pages) const {
        for (const auto& record : restoreGroups) {
            if (record.slot >= scene.rasterSlots.size() ||
                scene.rasterSlots[record.slot] >= placements.size()) {
                return false;
            }
            const auto& key = placements[scene.rasterSlots[record.slot]].meshKey;
            const auto it = scene.groups.find(key);
            if (it == scene.groups.end() || it->second.publication != record.publication ||
                record.page != (pages ? pages->pageGeneration(key) : 0)) {
                return false;
            }
        }
        return true;
    }

    void revertGroups(std::vector<RayFusion::HitInstance>& hits) {
        changes.resize(changes.size() - extraGroups);
        for (const auto& restore : restoreGroups) {
            hits[restore.slot].materialIds = restore.materialIds;
        }
        // Both lists are in original customIndex order after compaction.
        auto next = restoreGroups.begin();
        for (auto& edit : changes) {
            if (next != restoreGroups.end() && edit.originalPlusOne == next->slot + 1) {
                edit.address = 0;
                ++next;
            }
        }
        extraGroups = 0;
        groupBoxPairs = groupBoxOverlaps = 0;
        restoreGroups.clear();
        groupCooldown = 240;
    }
    uint64_t trianglesSaved = 0;

    void releaseGeometry(Device& d) {
        if (tlas) {
            d.fpDestroyAccelerationStructureKHR(d.getDevice(), tlas, nullptr);
            tlas = VK_NULL_HANDLE;
        }
        for (auto* buffer : {&instances, &edits, &scratch, &backing}) {
            if (buffer->buffer) {
                d.destroyBuffer(*buffer);
            }
            *buffer = {};
        }
        bound = {};
        capacity = 0;
        alignedScratch = 0;
    }

    void destroy(Device& d) {
        const auto vk = d.getDevice();
        releaseGeometry(d);
        spatial.meshes.clear();
        if (pipeline) vkDestroyPipeline(vk, pipeline, nullptr);
        if (pool) vkDestroyDescriptorPool(vk, pool, nullptr);
        if (layout) vkDestroyPipelineLayout(vk, layout, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(vk, setLayout, nullptr);
        pipeline = {};
        pool = {};
        layout = {};
        setLayout = {};
        set = {};
    }

    bool initialize(Device& d, const std::string& dir) {
        std::ifstream file(dir + "/rayfusion_shadow_instances.spv",
                           std::ios::binary | std::ios::ate);
        if (!file) return false;
        const auto bytes = file.tellg();
        if (bytes <= 0 || size_t(bytes) % 4 != 0) return false;
        std::vector<uint32_t> code(size_t(bytes) / 4);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(code.data()), bytes)) return false;

        const auto vk = d.getDevice();
        VkDescriptorSetLayoutBinding bindings[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                           nullptr};
        }
        VkDescriptorSetLayoutCreateInfo sl{};
        sl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sl.bindingCount = 5;
        sl.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(vk, &sl, nullptr, &setLayout) != VK_SUCCESS) return false;
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
        VkDescriptorPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &size;
        if (vkCreateDescriptorPool(vk, &pi, nullptr, &pool) != VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &setLayout;
        if (vkAllocateDescriptorSets(vk, &ai, &set) != VK_SUCCESS) return false;
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        li.setLayoutCount = 1;
        li.pSetLayouts = &setLayout;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(vk, &li, nullptr, &layout) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mi.codeSize = code.size() * 4;
        mi.pCode = code.data();
        VkShaderModule module{};
        if (vkCreateShaderModule(vk, &mi, nullptr, &module) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.layout = layout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        const auto result = vkCreateComputePipelines(vk, {}, 1, &ci, nullptr, &pipeline);
        vkDestroyShaderModule(vk, module, nullptr);
        return result == VK_SUCCESS;
    }

    bool allocate(Device& d, uint32_t needed) {
        const uint32_t count = (needed + 255u) & ~255u;
        const auto limit = d.getCapabilities().maxTlasInstances;
        const auto slots = limit ? uint32_t((std::min<uint64_t>)(limit, count)) : count;
        if (slots < needed) return false;
        const auto create = [&](VkDeviceSize bytes, Usage usage) {
            VulkanRT::BufferCreateInfo ci{};
            ci.size = bytes;
            ci.usage = usage;
            ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
            ci.category = VulkanRT::VramCategory::AccelStruct;
            return d.createBuffer(ci);
        };
        instances = create(uint64_t(slots) * 64, Usage::STORAGE | Usage::ACCELERATION);
        edits = create(uint64_t(slots) * sizeof(Edit), Usage::STORAGE | Usage::TRANSFER_DST);
        if (!instances.deviceAddress || !edits.buffer) return false;

        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geom.geometry.instances.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        geom.geometry.instances.data.deviceAddress = instances.deviceAddress;
        VkAccelerationStructureBuildGeometryInfoKHR build{};
        build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        build.flags = flags;
        build.geometryCount = 1;
        build.pGeometries = &geom;
        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        d.fpGetAccelerationStructureBuildSizesKHR(d.getDevice(),
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &slots, &sizes);
        const uint64_t align = (std::max<uint64_t>)(1, d.getCapabilities().minScratchAlignment);
        scratch = create(sizes.buildScratchSize + align - 1, Usage::STORAGE);
        backing = create(sizes.accelerationStructureSize, Usage::ACCELERATION | Usage::STORAGE);
        if (!scratch.deviceAddress || !backing.buffer) return false;
        alignedScratch = (scratch.deviceAddress + align - 1) & ~(align - 1);
        VkAccelerationStructureCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        ci.type = build.type;
        ci.buffer = backing.buffer;
        ci.size = sizes.accelerationStructureSize;
        if (d.fpCreateAccelerationStructureKHR(d.getDevice(), &ci, nullptr, &tlas) != VK_SUCCESS) {
            return false;
        }
        capacity = slots;
        ++generation;
        return true;
    }

    // Build a shadow hit table in lockstep with the address substitutions.
    // Procedural tail slots are copied verbatim. A missing LOD keeps LOD0.
    template<class Meshes, class Placements, class Materials>
    bool select(Device& d, const ShadowGeometry& scene, const Meshes& meshes,
                const Placements& placements, const Materials& materials, float focal,
                const ShadowVolume& volume, bool wind, const std::vector<uint32_t>& hierarchy,
                std::vector<RayFusion::HitInstance>& hits, RasterGpuCull* cull,
                const MeshletMegaBuffer* pages) {
        const auto count = d.tlasInstanceCount();
        RTPERF_FRAME_SCOPE("rayfusion.shadow.select");
        if (scene.rasterSlots.size() != hits.size() || hits.size() > count ||
            d.m_tlasInstanceBuffer.size < uint64_t(count) * 64u) {
            return false;
        }
        if (wind && (hierarchy.size() < 8 ||
                     uint64_t(hierarchy[2]) + 2ull * hierarchy[3] > hierarchy.size())) {
            return false;
        }
        const auto& byRasterSlot = scene.byRasterSlot;
        if (!scene.rasterSlots.empty() && scene.rasterSlots.back() >= placements.size()) {
            return false;
        }
        changes.assign(count, Edit{});
        sourceCount = count;
        fallbackCount = count;
        windCount = 0;
        reducedCount = 0;
        trianglesSaved = 0;
        // Discard demand from older views. A miss always uses the full hit.
        scene.pending.clear();
        scene.groupDemand.clear();
        extraGroups = 0;
        groupBoxPairs = groupBoxOverlaps = 0;
        groupPending = 0;
        restoreGroups.clear();
        spatial.begin(placements.size(), wind, volume.query, focal);
        for (const auto& [key, mesh] : meshes) {
            if (mesh.isScatterProxy) {
                continue;
            }
            const auto* lod = shadowLod(mesh, key, meshes, materials);
            const auto cached = scene.resident.find(key);
            const bool matched = lod && cached != scene.resident.end() &&
                cached->second.key == ShadowGeometry::identity(*lod);
            const uint64_t address = matched ? cached->second.blas.deviceAddress : 0;
            bool requested = false;
            auto& group = spatial.meshes[key];
            const auto generationId = lod ? lod->shadowLodGeneration : 0ull;
            if (!group.ready || group.lodGeneration != generationId || group.first != mesh.firstInstance ||
                group.count != mesh.instanceIndices.size() || group.skin != mesh.hasSkinning) {
                RTPERF_FRAME_SCOPE("rayfusion.shadow.build_cells");
                group = {};
                group.lodGeneration = generationId;
                group.first = mesh.firstInstance;
                group.count = mesh.instanceIndices.size();
                group.skin = mesh.hasSkinning;
                ShadowVolume::WindEnvelope envelope;
                for (uint32_t j = 0; j < mesh.instanceIndices.size(); ++j) {
                    const auto slot = mesh.instanceIndices[j];
                    if (slot >= byRasterSlot.size() || slot >= placements.size()) {
                        continue;
                    }
                    const auto& ri = placements[slot];
                    if (ri.rayFusionExcluded || ri.scatterGroupId < 0 || ri.simPoolSlot ||
                        !(ri.mask & RayVisibility::kShadowCull)) {
                        continue;
                    }
                    RayFusionShadowCells::Item item{slot, UINT32_MAX};
                    if (wind && ri.shadowWind) {
                        const uint32_t source = mesh.firstInstance + j;
                        if (source >= hierarchy[3]) {
                            return false;
                        }
                        // Short grass uses raster-only detail and has no plant integrator.
                        const size_t offset = hierarchy[2] + size_t(source) * 2;
                        if (hierarchy[offset] < hierarchy[0] &&
                            hierarchy[offset + 1] < hierarchy[5]) {
                            const size_t entry = hierarchy[4] + size_t(hierarchy[offset + 1]) * 4;
                            if (entry >= hierarchy.size() ||
                                (hierarchy[entry] != UINT32_MAX &&
                                 size_t(hierarchy[entry]) + 8 > hierarchy.size())) {
                                // The compute pass would dereference an invalid pivot.
                                return false;
                            }
                            item.source = source;
                        }
                    }
                    if (shadowLodExperiment() && !mesh.hasSkinning && ri.worldBBox.is_valid()) {
                        const auto& box = ri.worldBBox;
                        item.lodCenter = (box.min + box.max) * 0.5f;
                        item.diameter = (box.max - box.min).length();
                    }
                    item.bounded = !mesh.hasSkinning && ShadowVolume::bounds(
                        ri, item.source, hierarchy, envelope, item.center, item.extent);
                    group.add(item);
                }
                for (auto& cell : group.cells) {
                    cell.finish();
                }
                group.lookup.clear();
                group.ready = true;
            }
            group.select(volume, focal, spatial.version, lod != nullptr);
            if (cull && !group.kept.empty() && mesh.scatterCut.pages)
                cull->requestShadowPages(mesh.cullMeshIndex);
            for (const auto slot : group.rejected) {
                const auto i = byRasterSlot[slot];
                if (i != UINT32_MAX) {
                    changes[i].originalPlusOne = UINT32_MAX;
                    --fallbackCount;
                }
            }
            // Slots are invariant, custom indices and geometry addresses are not.
            for (const auto& item : group.kept) {
                const auto i = byRasterSlot[item.slot];
                if (i == UINT32_MAX) {
                    continue;
                }
                changes[i].source = item.source;
                if (item.tested) {
                    --fallbackCount;
                }
                if (item.source != UINT32_MAX) {
                    ++windCount;
                }
                if (!item.reduce || !lod || placements[item.slot].shadowWind ||
                    hits[i].triangleCount <= lod->indexCount / 3) continue;
                if (!address) {
                    if (!matched && !requested) {
                        scene.pending.insert_or_assign(key, ShadowGeometry::identity(*lod));
                        requested = true;
                    }
                    continue;
                }
                changes[i].address = address;
                auto& hit = hits[i];
                hit.positions = lod->vertexBuffer.deviceAddress;
                hit.indices = lod->indexBuffer.deviceAddress;
                hit.materialIds = lod->matIdBuffer.deviceAddress;
                hit.uvs = lod->uvBuffer.size >= uint64_t(lod->vertexCount) * 8
                    ? lod->uvBuffer.deviceAddress : 0;
                hit.vertexCount = lod->vertexCount;
                trianglesSaved += hit.triangleCount - lod->indexCount / 3;
                hit.triangleCount = lod->indexCount / 3;
                ++reducedCount;
            }
        }
        // Reuse the source transform and customIndex for each opaque part.
        // A zero material address means unconditional occlusion in the shadow
        // shader. Never use the part-local primitive ID in the original IBO.
        if (groupCooldown) {
            --groupCooldown;
        } else if (ShadowGroupPlan::width() && !shadowLodReference()) {
            const uint64_t limit = d.getCapabilities().maxTlasInstances;
            for (uint32_t i = 0; i < hits.size(); ++i) {
                const auto slot = scene.rasterSlots[i];
                if (slot >= placements.size() || changes[i].originalPlusOne == UINT32_MAX ||
                    changes[i].address || changes[i].source != UINT32_MAX) {
                    continue;
                }
                const auto& ri = placements[slot];
                if (ri.shadowWind || ri.simPoolSlot || ri.rayFusionExcluded ||
                    !(ri.mask & RayVisibility::kShadowCull)) {
                    continue;
                }
                const auto it = meshes.find(ri.meshKey);
                if (it == meshes.end() || !ShadowGeometry::eligible(it->second, materials)) {
                    continue;
                }
                const auto& mesh = it->second;
                const auto& plan = *mesh.shadowGroups;
                if (ri.scatterGroupId >= 0) {
                    if (ri.localShadowPolicy != uint8_t(LocalShadowInvalidation::Mode::Static)) {
                        continue;
                    }
                } else if (std::memcmp(&ri.transform, plan.originalTransform,
                                       sizeof(plan.originalTransform)) != 0) {
                    continue;
                }
                const auto extra = plan.ends.size() - 1;
                if (extraGroups + extra > 4096 || (limit && changes.size() + extra > limit) ||
                    hits[i].positions != mesh.vertexBuffer.deviceAddress ||
                    hits[i].materialIds != mesh.matIdBuffer.deviceAddress ||
                    hits[i].triangleCount != plan.corners.size() / 3) {
                    continue;
                }
                const auto page = pages ? pages->pageGeneration(ri.meshKey) : 0;
                scene.groupDemand.insert_or_assign(
                    ri.meshKey, ShadowGeometry::Demand{mesh.shadowGroups, page});
                const auto found = scene.groups.find(ri.meshKey);
                if (found == scene.groups.end() || found->second.plan != mesh.shadowGroups ||
                    found->second.page != page || !found->second.publication ||
                    found->second.parts.size() != plan.ends.size()) {
                    ++groupPending;
                    continue;
                }
                const auto& parts = found->second.parts;
                groupBoxPairs += parts.size() * (parts.size() - 1) / 2;
                groupBoxOverlaps += plan.overlappingPairs;
                restoreGroups.push_back({i, hits[i].materialIds, page, found->second.publication});
                hits[i].materialIds = 0;
                changes[i].address = parts.front().deviceAddress;
                for (size_t j = 1; j < parts.size(); ++j) {
                    changes.push_back(Edit{UINT32_MAX, i + 1, parts[j].deviceAddress});
                }
                extraGroups += uint32_t(extra);
            }
        }
        // Keep hits indexed by original customIndex, including gaps. Only the
        // edit stream and the resulting AS input become dense.
        uint32_t written = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (changes[i].originalPlusOne != UINT32_MAX) {
                changes[i].originalPlusOne = i + 1;
                changes[written++] = changes[i];
            }
        }
        for (uint32_t i = 0; i < extraGroups; ++i) {
            changes[written++] = changes[count + i];
        }
        if (!written && count) {
            // Keep one harmless record for devices requiring nonempty buffers.
            changes[0].originalPlusOne = 1;
            written = fallbackCount = 1;
            windCount = changes[0].source != UINT32_MAX ? 1u : 0u;
        }
        changes.resize(written);
        return true;
    }

    template<class Drain>
    bool prepare(Device& d, const std::string& dir, RasterGpuCull* cull, Drain drain) {
        if (!pipeline && !initialize(d, dir)) {
            destroy(d);
            return false;
        }
        const auto count = static_cast<uint32_t>(changes.size());
        if (count > capacity) {
            drain();
            releaseGeometry(d);
            if (!allocate(d, count)) {
                releaseGeometry(d);
                return false;
            }
        }
        const auto rest = d.m_tlasInstanceBuffer.buffer;
        const auto windState = windCount ? static_cast<VkBuffer>(cull->windPlantStateBuffer()) : rest;
        const auto windData = windCount ? static_cast<VkBuffer>(cull->windStaticBuffer()) : rest;
        if (!rest || !windState || !windData) return false;
        const uint64_t version = windCount ? cull->windBufferGeneration() : 0;
        const std::array<VkBuffer, 5> buffers = {
            rest, edits.buffer, windState, windData, instances.buffer
        };
        const auto currentGeneration = VulkanRT::tlasObjectGeneration();
        if (buffers != bound || version != windGeneration || sceneGeneration != currentGeneration) {
            if (bound[0]) drain();
            VkDescriptorBufferInfo info[5]{};
            VkWriteDescriptorSet writes[5]{};
            for (uint32_t i = 0; i < 5; ++i) {
                info[i] = {buffers[i], 0, VK_WHOLE_SIZE};
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &info[i];
            }
            vkUpdateDescriptorSets(d.getDevice(), 5, writes, 0, nullptr);
            bound = buffers;
            windGeneration = version;
            sceneGeneration = currentGeneration;
        }
        return true;
    }

    static void update(VkCommandBuffer cmd, VkBuffer dst, const void* data, VkDeviceSize bytes) {
        constexpr VkDeviceSize chunk = 65536;
        const auto* ptr = static_cast<const uint8_t*>(data);
        for (VkDeviceSize offset = 0; offset < bytes; offset += chunk) {
            vkCmdUpdateBuffer(cmd, dst, offset, (std::min)(chunk, bytes - offset), ptr + offset);
        }
    }

    void record(Device& d, VkCommandBuffer cmd) const {
        const uint32_t count = static_cast<uint32_t>(changes.size());
        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        // Last frame's AS build may still read our output. The plant integrator
        // and recorded placement uploads must finish before the shader reads.
        ShadowBuild::barrier(cmd, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, transfer | compute);
        update(cmd, edits.buffer, changes.data(), uint64_t(count) * sizeof(Edit));
        ShadowBuild::barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                             transfer, compute);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(count), &count);
        vkCmdDispatch(cmd, (count + 63u) / 64u, 1, 1);
        ShadowBuild::record(d, cmd, count, instances.deviceAddress, alignedScratch, tlas, flags);
    }
};
} // namespace Backend
