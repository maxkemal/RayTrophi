#pragma once

#include "Backend/VulkanBackend.h"
#include "RayFusionShadowGroups.h"
#include "RayFusionShadowQueue.h"
#include "PerfProfile.h"
#include <cstdint>
#include <array>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace Backend {
class RayFusionSceneASResources;

struct ShadowGeometry {
    uint64_t patched = 0;
    uint64_t reused = 0;
    // Indices follow TLAS customIndex, excluding procedural tail instances.
    std::vector<uint32_t> rasterSlots;
    std::vector<uint32_t> byRasterSlot;
    // Only this private shadow table owns these static AS allocations.
    // A request is consumed on the next scene update, never in a query pass.
    using Key = std::array<uint64_t, 11>;
    struct Entry {
        Key key{};
        VulkanRT::AccelStructHandle blas{};
    };
    std::unordered_map<std::string, Entry> resident;
    mutable std::unordered_map<std::string, Key> pending;
    uint64_t bytes = 0;
    static constexpr uint64_t budget = 64ull << 20;
    struct Surface {
        std::shared_ptr<const ShadowGroupPlan> plan;
        uint64_t page = 0;
        uint64_t publication = 0;
        std::vector<VulkanRT::AccelStructHandle> parts;
        unsigned idle = 0;
        bool failed = false;
    };
    std::unordered_map<std::string, Surface> groups;
    struct Demand {
        std::weak_ptr<const ShadowGroupPlan> plan;
        uint64_t page;
    };
    mutable std::unordered_map<std::string, Demand> groupDemand;
    uint64_t nextPublication = 0;
    uint64_t successfulBuilds = 0;
    uint64_t failedBuilds = 0;

    template<class Mesh, class Materials>
    static bool eligible(const Mesh& mesh, const Materials& materials) {
        if (!mesh.shadowGroups || mesh.shadowGeometryRevision || mesh.hasSkinning ||
            mesh.isScatterProxy || mesh.scatterLodExempt || !mesh.vertexBuffer.deviceAddress ||
            mesh.vertexBuffer.size < 12ull * mesh.vertexCount ||
            mesh.cpuMatIds.size() != mesh.vertexCount || mesh.cpuMatIds.empty() ||
            mesh.materialUsage.ids(mesh.cpuMatIds).size() != 1) {
            return false;
        }
        const auto& plan = *mesh.shadowGroups;
        if (plan.material >= materials.size() || mesh.cpuMatIds.front() != plan.material ||
            plan.corners.size() != (mesh.indexCount ? mesh.indexCount : mesh.vertexCount)) {
            return false;
        }
        const auto& m = materials[plan.material];
        return !(m.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) && !m.opacity_tex &&
               m.opacity >= 1.f && !m.transmission_tex && m.transmission == 0.f;
    }

    void releaseParts(VulkanRT::VulkanDevice& device, Surface& surface);
    template<class Mesh>
    bool buildPart(VulkanRT::VulkanDevice& device, Surface& surface, const Mesh& mesh);

    template<class Mesh>
    static Key identity(const Mesh& lod) {
        return {lod.shadowLodGeneration, lod.shadowOwnerRevision, lod.scatterLodLevel,
                lod.vertexBuffer.deviceAddress, lod.indexBuffer.deviceAddress,
                lod.vertexCount, lod.indexCount, lod.shadowRigidMaterial,
                VK_INDEX_TYPE_UINT32, VK_GEOMETRY_OPAQUE_BIT_KHR,
                VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR};
    }

    void clear(VulkanRT::VulkanDevice& device);
    template<class Meshes, class Materials, class Keys, class Drain>
    void service(VulkanRT::VulkanDevice& device, const Meshes& meshes,
                 const Materials& materials, const Keys& active,
                 const MeshletMegaBuffer* pages, Drain drain);
};

const ShadowGeometry* shadowGeometry(const RayFusionSceneASResources* scene,
                                     uint64_t serial, uint32_t count);

// The old caster-size threshold is diagnostic only. Both modes require
// rigid opaque geometry. Set 0 for a full-detail reference capture.
inline bool shadowLodExperiment() {
    static const bool enabled = [] {
        const char* value = std::getenv("RT_SHADOW_LOD_AB");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

inline bool shadowLodReference() {
    static const bool enabled = [] {
        const char* value = std::getenv("RT_SHADOW_LOD_AB");
        return value && std::strcmp(value, "0") == 0;
    }();
    return enabled;
}

// Shared by selection and the independent BLAS cache. Only genuine indexed
// triangle levels can participate. Never trace a camera-facing impostor.
template<class Mesh, class Meshes, class Materials>
const Mesh* shadowLod(const Mesh& owner, const std::string& key, const Meshes& meshes,
                      const Materials& materials) {
    if (shadowLodReference() || owner.hasSkinning || owner.isScatterProxy ||
        owner.scatterLodExempt || owner.lodMeshKeys[0].empty()) {
        return nullptr;
    }
    const auto found = meshes.find(owner.lodMeshKeys[0]);
    if (found == meshes.end()) {
        return nullptr;
    }
    const auto& lod = found->second;
    const auto id = lod.shadowRigidMaterial;
    if (!lod.shadowLodGeneration || lod.shadowOwnerRevision != owner.shadowGeometryRevision ||
        id >= materials.size() || owner.cpuMatIds.size() < owner.vertexCount ||
        owner.materialUsage.ids(owner.cpuMatIds).size() != 1 || owner.cpuMatIds.front() != id)
        return nullptr;
    const auto& mat = materials[id];
    if ((mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) || mat.opacity_tex ||
        !(mat.opacity >= 1.f) || mat.transmission_tex || mat.transmission != 0.f)
        return nullptr;
    const auto corners = owner.indexCount >= 3 ? owner.indexCount : owner.vertexCount;
    if (!lod.isScatterProxy || lod.scatterLodLevel != 1 || lod.scatterLodOwnerKey != key ||
        lod.hasSkinning || lod.vertexCount < 3 || lod.indexCount < 3 || lod.indexCount % 3 != 0 ||
        lod.indexCount >= corners || !lod.vertexBuffer.deviceAddress ||
        !lod.indexBuffer.deviceAddress || !lod.matIdBuffer.deviceAddress ||
        lod.vertexBuffer.size < uint64_t(lod.vertexCount) * 12 ||
        lod.indexBuffer.size < uint64_t(lod.indexCount) * 4 ||
        lod.matIdBuffer.size < uint64_t(lod.vertexCount) * 4 ||
        (owner.uvBuffer.buffer && (!lod.uvBuffer.deviceAddress ||
                                   lod.uvBuffer.size < uint64_t(lod.vertexCount) * 8))) {
        return nullptr;
    }
    return &lod;
}

// Called under the adapter lock, after in-flight readers have drained.
// Vertex and index buffers are borrowed from the raster owner.
inline void releaseShadowBlas(VulkanRT::VulkanDevice& device, VulkanRT::AccelStructHandle& blas) {
    if (blas.accel) device.fpDestroyAccelerationStructureKHR(device.getDevice(), blas.accel, nullptr);
    if (blas.buffer.buffer) device.destroyBuffer(blas.buffer);
    blas = {};
}

inline void ShadowGeometry::clear(VulkanRT::VulkanDevice& device) {
    for (auto& pair : groups) {
        releaseParts(device, pair.second);
    }
    groups.clear();
    groupDemand.clear();
    for (auto& pair : resident) releaseShadowBlas(device, pair.second.blas);
    resident.clear();
    pending.clear();
    bytes = 0;
}

template<class Meshes, class Materials, class Keys, class Drain>
void ShadowGeometry::service(VulkanRT::VulkanDevice& device, const Meshes& meshes,
                             const Materials& materials, const Keys& active,
                             const MeshletMegaBuffer* pages, Drain drain) {
    if (resident.empty() && pending.empty() && groups.empty() && groupDemand.empty()) {
        return;
    }
    RTPERF_FRAME_SCOPE("rayfusion.shadow.blas_cache");
    const auto current = [&](const std::string& name) -> const typename Meshes::mapped_type* {
        const auto it = meshes.find(name);
        return it != meshes.end() && active.count(name)
            ? shadowLod(it->second, name, meshes, materials) : nullptr;
    };
    bool drained = false;
    for (auto it = resident.begin(); it != resident.end();) {
        const auto* lod = current(it->first);
        if (lod && identity(*lod) == it->second.key) {
            ++it;
            continue;
        }
        if (it->second.blas.accel && !drained) {
            drain();
            drained = true;
        }
        bytes -= it->second.blas.buffer.size;
        releaseShadowBlas(device, it->second.blas);
        it = resident.erase(it);
    }
    // At most one synchronous build per update. Failed generations are
    // remembered to avoid retrying an allocation every frame.
    for (auto it = groups.begin(); it != groups.end();) {
        const auto mesh = meshes.find(it->first);
        auto& surface = it->second;
        surface.idle = groupDemand.count(it->first) ? 0 : surface.idle + 1;
        if (mesh != meshes.end() && active.count(it->first) && surface.idle < 120 &&
            surface.page == (pages ? pages->pageGeneration(it->first) : 0) &&
            surface.plan == mesh->second.shadowGroups && eligible(mesh->second, materials)) {
            ++it;
            continue;
        }
        if (!surface.parts.empty() && !drained) {
            drain();
            drained = true;
        }
        releaseParts(device, surface);
        it = groups.erase(it);
    }
    while (!pending.empty() && bytes < budget && device.m_pendingCompactions.empty()) {
        auto request = pending.extract(pending.begin());
        const auto* lod = current(request.key());
        if (!lod || identity(*lod) != request.mapped() || resident.count(request.key())) continue;
        auto& entry = resident[request.key()];
        entry.key = request.mapped();
        RTPERF_FRAME_SCOPE("rayfusion.shadow.blas_build");
        const auto index = device.createTriangleBLAS_Device(
            lod->vertexBuffer, lod->vertexCount, sizeof(float)*3u,
            lod->indexBuffer, lod->indexCount, nullptr, false, budget - bytes);
        if (index == UINT32_MAX) {
            ++failedBuilds;
            return;
        }
        // This synchronous builder appends exactly one handle. Finish any
        // compaction before detaching the tail, preserving all public indices.
        device.finishPendingBlasCompactions();
        auto& built = device.m_blasList.back();
        if (!built.deviceAddress || built.buffer.size > budget - bytes) {
            device.destroyOwnedBLASRange(index, 1);
            ++failedBuilds;
            return;
        }
        entry.blas = built;
        device.m_blasList.pop_back();
        bytes += entry.blas.buffer.size;
        ++successfulBuilds;
        return;
    }
    if (!device.m_pendingCompactions.empty()) {
        return;
    }
    for (const auto& [name, request] : groupDemand) {
        const auto it = meshes.find(name);
        if (it == meshes.end() || !active.count(name) || !eligible(it->second, materials) ||
            request.plan.lock() != it->second.shadowGroups ||
            request.page != (pages ? pages->pageGeneration(name) : 0)) {
            continue;
        }
        auto& surface = groups[name];
        surface.plan = it->second.shadowGroups;
        surface.page = request.page;
        if (surface.failed || surface.parts.size() == surface.plan->ends.size()) {
            continue;
        }
        RTPERF_FRAME_SCOPE("rayfusion.shadow.group_build");
        if (!buildPart(device, surface, it->second)) {
            // No partial surface was ever visible to a submit.
            releaseParts(device, surface);
            surface.failed = true;
            ++failedBuilds;
        } else if (surface.parts.size() == surface.plan->ends.size()) {
            // No reader sees a mixture of old and new page BLAS addresses.
            surface.publication = ++nextPublication;
        }
        break;
    }
}

inline void ShadowGeometry::releaseParts(VulkanRT::VulkanDevice& device, Surface& surface) {
    for (auto& part : surface.parts) {
        bytes -= part.buffer.size;
        releaseShadowBlas(device, part);
    }
    surface.parts.clear();
    surface.publication = 0;
}

template<class Mesh>
bool ShadowGeometry::buildPart(VulkanRT::VulkanDevice& device, Surface& surface, const Mesh& mesh) {
    const auto& plan = *surface.plan;
    const auto i = surface.parts.size();
    const uint32_t start = i ? plan.ends[i - 1] : 0;
    const auto count = plan.ends[i] - start;
    VulkanRT::BufferCreateInfo ci{};
    ci.size = count * sizeof(uint32_t);
    ci.usage = VulkanRT::BufferUsage::INDEX;
    const auto src = device.shadowTransferFamily();
    const auto dst = device.getComputeQueueFamily();
    const auto* data = plan.corners.data() + start;
    if (src == UINT32_MAX) {
        ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
        ci.initialData = data;
    } else {
        ci.usage = ci.usage | VulkanRT::BufferUsage::TRANSFER_DST;
        ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    }
    ci.category = VulkanRT::VramCategory::Geometry;
    if (ci.size >= budget - bytes) {
        return false;
    }
    auto indices = device.createBuffer(ci);
    if (!indices.buffer) {
        return false;
    }
    if (!indices.deviceAddress) {
        device.destroyBuffer(indices);
        return false;
    }
    if (src != UINT32_MAX) {
        RTPERF_FRAME_SCOPE("rayfusion.shadow.page_transfer");
        VkQueue producer{};
        vkGetDeviceQueue(device.getDevice(), src, src == dst ? 1u : 0u, &producer);
        ShadowTransfer transfer{device.getDevice()};
        if (!producer || !transfer.upload(producer, src, device.getComputeQueue(), dst,
                                          indices.buffer, data, ci.size)) {
            device.destroyBuffer(indices);
            return false;
        }
    }
    const auto index = device.createTriangleBLAS_Device(
        mesh.vertexBuffer, mesh.vertexCount, 12, indices, count, nullptr, false,
        budget - bytes - ci.size);
    if (index == UINT32_MAX) {
        device.destroyBuffer(indices);
        return false;
    }
    device.finishPendingBlasCompactions();
    auto& built = device.m_blasList.back();
    built.indexBuffer = {};
    device.destroyBuffer(indices);
    if (!built.deviceAddress || built.buffer.size > budget - bytes) {
        device.destroyOwnedBLASRange(index, 1);
        return false;
    }
    bytes += built.buffer.size;
    surface.parts.push_back(built);
    ++successfulBuilds;
    device.m_blasList.pop_back();
    return true;
}
} // namespace Backend
