#include "Backend/VulkanBackend.h"
#include "Backend/VulkanShapePass.h"
#include "Backend/MeshTopologyEdits.h"
#include "PerfProfile.h"
#include "RayFusionShadowBuild.h"
#include "RayFusionUpload.h"
#include "RayFusionPlacementDelta.h"
#include "RayFusionPlacementRoster.h"
#include "RayFusionShadowGeometry.h"
#include "globals.h"
#include "Viewport/RayFusionScatterCap.h"
#include "Viewport/RayFusionSphereAS.h"
#include "Viewport/RayFusionSphereImpostor.h"
#include "Viewport/SkinnedAsScheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace VulkanRT {

// Triangle BLAS built from buffers that ALREADY live on the device. The raster
// viewport uploaded those positions to draw them; borrowing the same allocation
// is the whole point -- the alternative (VulkanDevice::createBLAS, which takes
// CPU pointers) would upload a second copy of every vertex and the bill this
// step is meant to measure would be double what ray tracing actually costs.
//
// Geometry is EITHER flat SoA (consecutive triples) OR welded with a uint32
// index buffer -- the raster upload chooses per mesh, and this builder has to
// follow it. Building a welded mesh as if it were flat SoA does not fail: it
// silently traces triangles that were never in the model.
uint32_t VulkanDevice::createTriangleBLAS_Device(const BufferHandle& vertices,
                                                 uint32_t vertexCount,
                                                 uint32_t vertexStride,
                                                 const BufferHandle& indices,
                                                 uint32_t indexCount,
                                                 uint64_t* outAsBytes,
                                                 bool allowUpdate,
                                                 uint64_t buildBudget) {
    if (outAsBytes) *outAsBytes = 0;
    if (!hasHardwareRT() || !fpCreateAccelerationStructureKHR) return UINT32_MAX;
    if (!vertices.buffer || vertices.deviceAddress == 0 || vertexCount < 3) return UINT32_MAX;

    // An index buffer without a readable device address is NOT a reason to fall
    // back to the flat-SoA reading: that fallback is exactly the bug. Refuse the
    // mesh instead, so it is counted in meshes_skipped and the shadow path sees
    // an incomplete AS rather than a wrong one.
    const bool indexed = indexCount >= 3u;
    if (indexed && (!indices.buffer || indices.deviceAddress == 0 ||
                    indices.size < uint64_t(indexCount) * sizeof(uint32_t))) return UINT32_MAX;

    const uint32_t primitiveCount = indexed ? indexCount / 3u : vertexCount / 3u;
    if (primitiveCount == 0u) return UINT32_MAX;

    VkAccelerationStructureGeometryTrianglesDataKHR triangles{};
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = vertices.deviceAddress;
    triangles.vertexStride = vertexStride;
    triangles.maxVertex = vertexCount - 1u;
    triangles.indexType = indexed ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_NONE_KHR;
    if (indexed) triangles.indexData.deviceAddress = indices.deviceAddress;

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    // Opaque for now: probe visibility rays do not evaluate alpha yet, and a
    // non-opaque flag without an any-hit shader is a slower BVH for nothing.
    geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geometry.geometry.triangles = triangles;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    // ALLOW_UPDATE only where the positions actually move. Setting it on every
    // BLAS would slow traversal across the whole scene to buy refits for the
    // static 99% that never refit.
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (allowUpdate) buildInfo.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    const bool wantCompaction = !allowUpdate && blasCompactionEnabled() &&
                                m_compactionStats.supported;
    if (wantCompaction) buildInfo.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    // Updatable here means skinned: recordTriangleBLASRefit rebuilds in place.
    else if (allowUpdate) ++m_compactionStats.skippedSkinned;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geometry;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    fpGetAccelerationStructureBuildSizesKHR(m_device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &primitiveCount, &sizeInfo);

    const uint64_t alignment = m_capabilities.minScratchAlignment > 0
        ? m_capabilities.minScratchAlignment : 128;
    const auto scratchBytes = (sizeInfo.buildScratchSize + alignment - 1) & ~(alignment - 1);
    // Private builds reserve room for both sides of a possible compaction.
    if (scratchBytes > buildBudget ||
        sizeInfo.accelerationStructureSize > (buildBudget - scratchBytes) / (wantCompaction ? 2 : 1)) {
        return UINT32_MAX;
    }
    AccelStructHandle blas{};
    BufferCreateInfo asBufInfo;
    asBufInfo.size = sizeInfo.accelerationStructureSize;
    asBufInfo.usage = BufferUsage::ACCELERATION | BufferUsage::STORAGE;
    asBufInfo.location = MemoryLocation::GPU_ONLY;
    asBufInfo.category = VramCategory::AccelStruct;
    blas.buffer = createBuffer(asBufInfo);
    if (!blas.buffer.buffer) return UINT32_MAX;

    VkAccelerationStructureCreateInfoKHR asCI{};
    asCI.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asCI.buffer = blas.buffer.buffer;
    asCI.size = sizeInfo.accelerationStructureSize;
    asCI.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (fpCreateAccelerationStructureKHR(m_device, &asCI, nullptr, &blas.accel) != VK_SUCCESS ||
        blas.accel == VK_NULL_HANDLE) {
        destroyBuffer(blas.buffer);
        return UINT32_MAX;
    }

    BufferCreateInfo scratchCI;
    scratchCI.size = scratchBytes;
    scratchCI.usage = BufferUsage::STORAGE;
    scratchCI.location = MemoryLocation::GPU_ONLY;
    scratchCI.category = VramCategory::Scratch;
    BufferHandle scratch = createBuffer(scratchCI);
    if (!scratch.buffer) {
        fpDestroyAccelerationStructureKHR(m_device, blas.accel, nullptr);
        destroyBuffer(blas.buffer);
        return UINT32_MAX;
    }

    buildInfo.dstAccelerationStructure = blas.accel;
    buildInfo.scratchData.deviceAddress = scratch.deviceAddress;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = primitiveCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    VkCommandBuffer cmd = beginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        destroyBuffer(scratch);
        fpDestroyAccelerationStructureKHR(m_device, blas.accel, nullptr);
        destroyBuffer(blas.buffer);
        return UINT32_MAX;
    }
    VkMemoryBarrier uploaded{};
    uploaded.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    uploaded.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    uploaded.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &uploaded, 0, nullptr, 0, nullptr);
    fpCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
    VkMemoryBarrier buildBarrier{};
    buildBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    buildBarrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    buildBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &buildBarrier, 0, nullptr, 0, nullptr);
    const bool queued = wantCompaction && recordBlasCompactionQuery(cmd, blas.accel);
    if (!endSingleTimeCommands(cmd)) {
        if (queued) {
            m_pendingCompactions.pop_back();
        }
        destroyBuffer(scratch);
        fpDestroyAccelerationStructureKHR(m_device, blas.accel, nullptr);
        destroyBuffer(blas.buffer);
        return UINT32_MAX;
    }
    // The build is complete (endSingleTimeCommands waits), so the scratch is
    // free again. Static geometry is not refit, so keeping it would be a
    // permanent allocation for work that never happens twice. An UPDATABLE
    // BLAS refits every frame, so its scratch is kept instead -- and kept at
    // BUILD size, because the periodic MODE_BUILD reset inside
    // recordTriangleBLASRefit needs the larger of the two sizes.
    if (allowUpdate) {
        blas.skinScratchBuffer = scratch;
    } else {
        destroyBuffer(scratch);
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
    addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addrInfo.accelerationStructure = blas.accel;
    blas.deviceAddress = fpGetAccelerationStructureDeviceAddressKHR(m_device, &addrInfo);

    // ADDRESS only. The raster path owns this buffer and will free it; an AS
    // teardown that also destroyed it would take the drawn geometry with it.
    blas.vertexBuffer = vertices;
    blas.externalGeometry = true;
    blas.allowUpdate = allowUpdate;
    blas.vertexCount = vertexCount;
    // *** The BLAS's OWN triangulation, not a copy of the raster mesh's stats.
    //   recordTriangleBLASRefit has to reproduce the primitive count of the
    //   original build exactly; recording 0 for an indexed mesh would make the
    //   refit push vertexCount/3 fabricated triangles into a tree sized for
    //   indexCount/3. (The non-updatable path never refits, so the old 0 was
    //   harmless there. It stops being harmless the moment allowUpdate can be
    //   true, and indexBuffer is BORROWED here exactly as vertexBuffer is.)
    blas.indexCount = indexed ? indexCount : 0u;
    blas.indexBuffer = indexed ? indices : BufferHandle{};
    // A later MODE_UPDATE must reproduce these flags exactly, so record them
    // rather than assume the default.
    blas.geometryFlags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    blas.buildFlags = buildInfo.flags;

    if (outAsBytes) *outAsBytes = sizeInfo.accelerationStructureSize;
    const uint32_t index = static_cast<uint32_t>(m_blasList.size());
    m_blasList.push_back(blas);
    // Compacted in groups: each copy is a submit, and a scene rebuild creates
    // a thousand of these. The caller flushes the tail before the TLAS reads
    // the (changed) addresses; outAsBytes is the PRE-compaction size.
    if (queued && m_pendingCompactions.size() >= 8u) finishPendingBlasCompactions();
    return index;
}

// Destroys a CONTIGUOUS range this caller created and shrinks the list back to
// it. Only legal when the range sits at the end -- the caller checks that,
// because indices below it are other owners and shifting them would leave every
// stored BLAS index pointing at the wrong geometry.
void VulkanDevice::destroyOwnedBLASRange(uint32_t first, uint32_t count) {
    if (count == 0u || first >= m_blasList.size()) return;
    const size_t end = std::min<size_t>(m_blasList.size(), size_t(first) + count);
    for (size_t i = first; i < end; ++i) {
        AccelStructHandle& blas = m_blasList[i];
        // A destroyed handle value can be reused by the next BLAS; a pending
        // compaction must not follow it there with this one's size.
        m_pendingCompactions.erase(
            std::remove_if(m_pendingCompactions.begin(), m_pendingCompactions.end(),
                           [&](const PendingCompaction& p) { return p.accel == blas.accel; }),
            m_pendingCompactions.end());
        if (blas.accel != VK_NULL_HANDLE && fpDestroyAccelerationStructureKHR)
            fpDestroyAccelerationStructureKHR(m_device, blas.accel, nullptr);
        blas.accel = VK_NULL_HANDLE;
        if (blas.buffer.buffer) destroyBuffer(blas.buffer);
        if (blas.skinScratchBuffer.buffer) destroyBuffer(blas.skinScratchBuffer);
        // vertexBuffer and indexBuffer are BORROWED from the raster path
        // (externalGeometry). Freeing either here would take the drawn geometry
        // with the AS. skinScratchBuffer above is ours, and only updatable
        // BLASes have one.
    }
    if (end == m_blasList.size()) m_blasList.resize(first);
}

// Refit over vertices the DEVICE rewrote. This is the whole reason the skinned
// path exists: GPU skinning writes its output into the same allocation the BLAS
// was built over, so there is nothing to upload -- only the BVH has to catch
// up. updateBLAS() cannot serve here: it takes CPU pointers and would upload a
// base pose over the skinned result.
//
// A MODE_UPDATE keeps the topology of the last full build and only moves the
// nodes. That is accurate while a character deforms around the pose the tree
// was built for, but it degenerates over a long take, so a full in-place
// MODE_BUILD is forced periodically -- same cadence and reasoning as
// refitHairAABB_BLAS.
bool VulkanDevice::recordTriangleBLASRefit(VkCommandBuffer cmd, uint32_t blasIndex) {
    if (!hasHardwareRT() || !fpCmdBuildAccelerationStructuresKHR) return false;
    if (cmd == VK_NULL_HANDLE) return false;
    if (blasIndex >= m_blasList.size()) return false;
    AccelStructHandle& blas = m_blasList[blasIndex];
    if (!blas.allowUpdate || blas.accel == VK_NULL_HANDLE) return false;
    if (!blas.vertexBuffer.buffer || blas.vertexBuffer.deviceAddress == 0 ||
        blas.vertexCount < 3u) return false;
    if (!blas.skinScratchBuffer.buffer) return false;

    constexpr uint32_t kSkinRefitBeforeRebuild = 32;
    const bool fullRebuild = (blas.refitCount >= kSkinRefitBeforeRebuild);

    // The topology is whatever the ORIGINAL build used, and a refit may not
    // change it. Reading it back off the handle rather than re-deriving it from
    // the raster mesh is what keeps the two in agreement.
    const bool indexed = blas.indexCount >= 3u && blas.indexBuffer.buffer &&
                         blas.indexBuffer.deviceAddress != 0;

    VkAccelerationStructureGeometryTrianglesDataKHR triangles{};
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = blas.vertexBuffer.deviceAddress;
    triangles.vertexStride = sizeof(float) * 3u;
    triangles.maxVertex = blas.vertexCount - 1u;
    triangles.indexType = indexed ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_NONE_KHR;
    if (indexed) triangles.indexData.deviceAddress = blas.indexBuffer.deviceAddress;

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    // MODE_UPDATE requires the geometry flags to match the original build
    // exactly; a mismatch is undefined behaviour inside the driver, not an
    // error return.
    geometry.flags = blas.geometryFlags;
    geometry.geometry.triangles = triangles;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                    | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    buildInfo.mode = fullRebuild ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                                 : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    buildInfo.srcAccelerationStructure = fullRebuild ? VK_NULL_HANDLE : blas.accel;
    buildInfo.dstAccelerationStructure = blas.accel;  // same handle, same backing buffer
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geometry;
    buildInfo.scratchData.deviceAddress = blas.skinScratchBuffer.deviceAddress;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = indexed ? blas.indexCount / 3u : blas.vertexCount / 3u;
    if (range.primitiveCount == 0u) return false;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    // The skinning dispatch that produced these positions was submitted on its
    // own command buffer and fence-waited, so those writes are already visible.
    // The barrier that matters is the one AFTER the build: the ray query reading
    // this AS must not start before the build lands. It is recorded here rather
    // than left to the caller because a caller that batches several refits would
    // otherwise have to remember one barrier per build.
    fpCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);

    blas.refitCount = fullRebuild ? 0u : (blas.refitCount + 1u);
    return true;
}

} // namespace VulkanRT

namespace Backend {

namespace {
// A scatter forest can carry hundreds of thousands of instances. The TLAS is
// built here for the first time on this device, so the count is capped and the
// remainder REPORTED rather than silently dropped -- an instance that is in the
// raster image but not in the AS is a hole that probe rays would read as sky.
constexpr uint32_t kMaxSceneASInstances = 65536u;

// ★★★★ Byte-at-a-time FNV was costing one saturated core in a foliage scene:
//   every byte is an xor plus a 64-bit multiply whose LATENCY the next byte
//   depends on, so the loop runs at multiply latency per byte, not per word.
//   This consumes eight bytes per step with the same property that matters --
//   every input byte still changes the result, so the gate cannot start missing
//   a change. Only the hash VALUE differs, and nothing persists it.
uint64_t hashMix(uint64_t seed, const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    size_t offset = 0;
    for (; offset + 8 <= size; offset += 8) {
        uint64_t word;
        std::memcpy(&word, bytes + offset, sizeof(word));
        seed = (seed ^ word) * 1099511628211ull;
        seed ^= seed >> 29;   // the multiply alone leaves the low bits sticky
    }
    if (offset < size) {
        uint64_t tail = 0;
        std::memcpy(&tail, bytes + offset, size - offset);
        // The remaining LENGTH goes in too: without it "ab" and "ab\0" would
        // land on the same tail word and two different mesh keys could collide.
        seed = (seed ^ tail ^ (size - offset)) * 1099511628211ull;
        seed ^= seed >> 29;
    }
    return seed;
}
uint64_t hashMix(uint64_t seed, uint64_t value) {
    return hashMix(seed, &value, sizeof(value));
}

// Cached content hash of a mesh's flat material-ID stream. Recomputed only
// after someone writes cpuMatIds; see RasterMeshBuffer::matIdsHashValid.
// Templated because RasterMeshBuffer is declared in a protected section: this
// helper never has to NAME the type, only use an object of it.
template <typename Mesh>
uint64_t meshMatIdsHash(const Mesh& mesh) {
    if (!mesh.matIdsHashValid) {
        mesh.matIdsHash = hashMix(1469598103934665603ull, mesh.cpuMatIds.data(),
                                  mesh.cpuMatIds.size() * sizeof(uint32_t));
        mesh.matIdsHashValid = true;
    }
    return mesh.matIdsHash;
}

template <typename Mesh>
uint64_t meshGeometrySignature(const Mesh& mesh) {
    uint64_t signature = hashMix(1469598103934665603ull, mesh.vertexCount);
    signature = hashMix(signature, reinterpret_cast<uint64_t>(mesh.vertexBuffer.buffer));
    signature = hashMix(signature, mesh.indexCount);
    return hashMix(signature, reinterpret_cast<uint64_t>(mesh.indexBuffer.buffer));
}

template <typename Meshes>
uint64_t acousticCompatibleGeometrySignature(const Meshes& meshes,
    const std::unordered_set<std::string>& keys) {
    uint64_t signature = 1469598103934665603ull;
    for (const auto& [key, mesh] : meshes) {
        if (mesh.isScatterProxy || !keys.contains(key)) {
            continue;
        }
        signature = hashMix(signature, key.data(), key.size());
        signature = hashMix(signature, mesh.vertexCount);
        signature = hashMix(signature, reinterpret_cast<uint64_t>(mesh.vertexBuffer.buffer));
        signature = hashMix(signature, mesh.indexCount);
        signature = hashMix(signature, reinterpret_cast<uint64_t>(mesh.indexBuffer.buffer));
    }
    return signature;
}

template<class Placement>
uint64_t mixPlacement(uint64_t signature, const Placement& instance) {
    signature = hashMix(signature, instance.meshKey.data(), instance.meshKey.size());
    signature = hashMix(signature, &instance.transform, sizeof(instance.transform));
    return hashMix(signature, uint64_t(instance.mask));
}

bool finiteBox(const AABB& box) {
    return std::isfinite(box.min.x) && std::isfinite(box.min.y) && std::isfinite(box.min.z) &&
           std::isfinite(box.max.x) && std::isfinite(box.max.y) && std::isfinite(box.max.z) &&
           box.max.x >= box.min.x && box.max.y >= box.min.y && box.max.z >= box.min.z;
}

// Affine box transform (Arvo): exact AABB of the transformed box, without the
// projective divide transform_point would do on a non-affine bottom row.
AABB transformBoxAffine(const Matrix4x4& m, const AABB& box) {
    const float c[3]{(box.min.x + box.max.x) * 0.5f, (box.min.y + box.max.y) * 0.5f,
                     (box.min.z + box.max.z) * 0.5f};
    const float e[3]{(box.max.x - box.min.x) * 0.5f, (box.max.y - box.min.y) * 0.5f,
                     (box.max.z - box.min.z) * 0.5f};
    float nc[3], ne[3];
    for (int r = 0; r < 3; ++r) {
        nc[r] = m.m[r][0] * c[0] + m.m[r][1] * c[1] + m.m[r][2] * c[2] + m.m[r][3];
        ne[r] = std::fabs(m.m[r][0]) * e[0] + std::fabs(m.m[r][1]) * e[1] +
                std::fabs(m.m[r][2]) * e[2];
    }
    return AABB(Vec3(nc[0] - ne[0], nc[1] - ne[1], nc[2] - ne[2]),
                Vec3(nc[0] + ne[0], nc[1] + ne[1], nc[2] + ne[2]));
}

void growBox(AABB& into, const AABB& box) {
    into.min.x = (std::min)(into.min.x, box.min.x);
    into.min.y = (std::min)(into.min.y, box.min.y);
    into.min.z = (std::min)(into.min.z, box.min.z);
    into.max.x = (std::max)(into.max.x, box.max.x);
    into.max.y = (std::max)(into.max.y, box.max.y);
    into.max.z = (std::max)(into.max.z, box.max.z);
}

// Mesh-local bound of the DEFORMED mesh, for the refit scheduler.
//
// The raster instance bound (localBBox) is the bind-pose box of the base
// positions the skinning shader reads, and the raster path refuses to frustum
// cull skinned meshes for exactly that reason: it goes stale the moment a bone
// moves (worst case root motion carried by a bone -- the node transform never
// moves while the character walks away from its bind box).
//
// Skinned position = sum_i w_i * B_i * p, with p inside the bind box. With
// non-negative weights summing to 1 that point lies in the convex hull of the
// B_i * p, hence in the union of B_i(bindBox) over the bones the mesh
// references. Unweighted vertices stay at p (the shader uses identity), so the
// bind box itself is part of the union. Over-conservative but never too small,
// as long as the importer normalised the weights (the GPU shader does not
// renormalise; isAABBInFrustum's slack absorbs small deviations).
// Returns false when no usable bound exists (caller treats size as unknown).
bool skinnedLocalBound(const AABB& bindBox,
                       const std::vector<uint32_t>& palette,
                       const std::vector<Matrix4x4>& bones,
                       AABB& out) {
    if (!finiteBox(bindBox)) return false;
    out = bindBox;
    bool anyBone = false;
    for (const uint32_t bone : palette) {
        if (bone >= bones.size()) continue;
        const AABB moved = transformBoxAffine(bones[bone], bindBox);
        if (!finiteBox(moved)) continue;
        growBox(out, moved);
        anyBone = true;
    }
    if (!anyBone && !palette.empty()) {
        // No pose to bound with: pad the bind box by its own half-extent on
        // every side. A guess, so it is only the fallback.
        const Vec3 pad = (bindBox.max - bindBox.min) * 0.5f;
        out = AABB(bindBox.min - pad, bindBox.max + pad);
    }
    return true;
}
} // namespace

namespace {
std::atomic<float> g_skinnedAsMinScreenPx{SkinnedAsPolicy::kDefaultMinScreenPx};
std::atomic<uint32_t> g_skinnedAsMaxDeferFrames{SkinnedAsPolicy::kDefaultMaxDeferFrames};
} // namespace

SkinnedAsPolicy skinnedAsPolicy() {
    SkinnedAsPolicy policy;
    policy.minScreenPx = g_skinnedAsMinScreenPx.load(std::memory_order_relaxed);
    policy.maxDeferFrames = g_skinnedAsMaxDeferFrames.load(std::memory_order_relaxed);
    return policy;
}

void setSkinnedAsPolicy(const SkinnedAsPolicy& policy) {
    const float px = std::isfinite(policy.minScreenPx)
        ? (std::clamp)(policy.minScreenPx, 0.0f, 4096.0f) : SkinnedAsPolicy::kDefaultMinScreenPx;
    g_skinnedAsMinScreenPx.store(px, std::memory_order_relaxed);
    g_skinnedAsMaxDeferFrames.store(
        (std::min)(policy.maxDeferFrames, SkinnedAsPolicy::kMaxDeferFramesLimit),
        std::memory_order_relaxed);
}

class RayFusionSceneASResources {
public:
    ShadowGeometry shadow;
    RayFusionPlacementDelta delta;
    RayFusionPlacementRoster alternate;
    uint64_t tlasSerial = 0;
    uint32_t tlasCount = 0;
    bool placementPending = false;
    std::vector<uint32_t> blasIndices;
    std::vector<uint32_t> freeBlas; // among blasIndices: emptied when their mesh left
    std::unordered_map<std::string, uint32_t> meshToBlas;
    std::unordered_map<std::string, uint64_t> meshSignatures; // what each BLAS was built from
    std::vector<std::string> hitMeshKeys; // exact TLAS customIndex order
    std::vector<std::string> acousticNodeNames;
    std::vector<bool> acousticSimulationVisuals;
    // ★★★★★ Emissive uggen listesi ICIN, ve neden ayni dongude toplandigi
    //   onemli: emissive geometri bir ISIK olarak orneklenecek, ama AS'te
    //   OLMAYAN bir ucgeni isik saymak, golgesiz -- yani hicbir seyin
    //   engelleyemedigi -- bir isik uretir. Gizli (mask==0) ve cap ile elenen
    //   instance'lar TLAS'tan cikariliyor; bu dizi ayni kesigi tasir, cunku
    //   AYNI dongude, AYNI `continue`'lardan SONRA yazilir.
    std::vector<Matrix4x4> hitTransforms;
    // ★★★ Content signatures, NOT the global geometry generation. Measured
    //   2026-09-07: scene.delete removes the object from the drawn image but
    //   does not bump g_scene_geometry_generation, so a generation-gated AS kept
    //   a DELETED object -- with no error, and no visible symptom until a ray
    //   is finally traced against it. The gate now watches what the AS actually
    //   depends on.
    uint64_t geometrySignature = 0;  // which BLASes must exist
    uint64_t instanceSignature = 0;  // what the TLAS must contain
    uint64_t acousticGeometrySignature = 0;
    uint64_t acousticPlacementSignature = 0;
    // Traced-scene world box, filled by the SAME loop that fills the TLAS.
    bool worldBoundsValid = false;
    float worldMin[3]{}, worldMax[3]{};
    // ★★★★ The third thing the AS depends on, and the one neither signature
    //   above can see: a GPU-skinned mesh keeps its buffer handle, its device
    //   address and its vertex count while the CONTENTS of that buffer are
    //   rewritten every frame. Both signatures hash handles and counts, so both
    //   match -- and the AS is left describing the pose of the frame it was
    //   built in. The raster image animates; the traced shadow does not, and
    //   nothing anywhere reports a problem. Watch the skin generation instead.
    std::vector<uint32_t> skinnedBlasIndices;
    std::vector<std::string> skinnedMeshKeys;
    SkinnedAsScheduler skinScheduler;
    // Frustum/screen-size priority inputs for the scheduler.
    //   skinnedSlotByBlasOffset: (blasIndex - blasIndices.front()) -> slot, or
    //     UINT32_MAX; an O(1) test in the TLAS loop instead of a hash lookup per
    //     instance (that loop also walks 500K-instance foliage scenes).
    //   skinnedSlotInstances: m_rasterInstances indices each slot is TRACED
    //     with, refilled by every rebuildRayFusionTLAS (which also runs on any
    //     placement change, so indices are re-validated by meshKey at use).
    //   lastBonePalette: the pose noteSkinnedPose last accepted; the deformed
    //     bound is derived from it (see skinnedLocalBound).
    std::vector<uint32_t> skinnedSlotByBlasOffset;
    std::vector<std::vector<uint32_t>> skinnedSlotInstances;
    std::vector<Matrix4x4> lastBonePalette;
    uint64_t lastSkinBudgetFrame = UINT64_MAX;
    uint64_t skinGeneration = UINT64_MAX;
    uint64_t skinRefits = 0;
    uint64_t skinRefitFailures = 0;
    // ★★★★★ Split, because the TOTAL cannot be acted on. Measured 2026-09-13:
    //   2.18 ms per animated frame against a 1.20 ms render frame -- but that
    //   one number covers four different things (waiting for in-flight frames,
    //   a submit plus fence wait, the BLAS refits themselves, and a full TLAS
    //   rebuild), and they have four different fixes. This repo has already
    //   paid for a frame where "no pass was measured separately" (see
    //   RT_SHADOW_HANDOFF): optimising the wrong quarter of a number is the
    //   predictable result.
    double lastSkinRefitMs = 0.0;       // all of the below
    double lastSkinDrainMs = 0.0;       // waiting for in-flight frames
    double lastSkinBlasMs = 0.0;        // record + submit + fence the refits
    double lastSkinTlasMs = 0.0;        // top-level refresh (drains again)
    double lastSignatureMs = 0.0;
    uint64_t tlasOnlyRefreshes = 0;
    // How each TLAS (re)build went out (rebuildRayFusionTLAS): recorded =
    // in place, async, no host wait; sync = drained + synchronous (first build,
    // capacity growth, or a refused recording). A sync count that tracks
    // placement changes means the no-wait path is not being taken.
    // Reuse the mesh prefix only. Recreate hair and procedural tails every frame.
    VulkanRT::TLASCreateInfo placementInputs;
    uint32_t recordedCapacity = 0;
    uint64_t baseGeometry = 0;
    uint64_t basePlacement = 0;
    bool hasSimulationPool = false;
    uint64_t tlasRecordedRefreshes = 0;
    uint64_t tlasSyncRebuilds = 0;
    uint32_t instancesHidden = 0;
    uint64_t builtGeometryGeneration = UINT64_MAX;
    uint32_t blasCount = 0;
    uint32_t blasIndexed = 0;
    uint32_t blasFlat = 0;
    uint32_t instanceCount = 0;
    uint32_t instancesSkipped = 0;
    uint32_t meshesSkipped = 0;
    uint64_t asBytes = 0;
    double lastBuildMs = 0.0;
    uint64_t builds = 0;
    uint32_t hairInstanceCount = 0;  // hair AABB BLAS instances in TLAS
    std::string inactiveReason = "not built yet";
    bool ready = false;
    bool retained = false;
};

const SkinnedAsScheduler* rayFusionSkinnedAsScheduler(const RayFusionSceneASResources* state) {
    return state ? &state->skinScheduler : nullptr;
}

const ShadowGeometry* shadowGeometry(const RayFusionSceneASResources* scene,
                                     uint64_t serial, uint32_t count) {
    if (!scene || !scene->ready || scene->tlasSerial != serial || scene->tlasCount != count) {
        return nullptr;
    }
    return &scene->shadow;
}

bool VulkanBackendAdapter::ensureRayFusionSceneAS() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!allowsPresentationRayFusionAS()) {
        return false;
    }
    auto state = m_rayFusionSceneAS;
    if (!state) {
        state = std::make_shared<RayFusionSceneASResources>();
        m_rayFusionSceneAS = state;
    }
    if (!m_device || !m_device->isInitialized()) {
        state->inactiveReason = "no device";
        return false;
    }
    // Checked before any work: the UI warmers call this every frame on every
    // backend, and a yielded AS rebuilt by them would put the GBs straight
    // back on the GPU the render backend just ran out of.
    if (m_rayFusionSceneASYielded) {
        state->ready = false;
        state->inactiveReason =
            "yielded: the viewport shows Rendered, the render backend owns the VRAM";
        return false;
    }
    // The render backend in Rendered mode: the warmers call this on
    // ctx.backend_ptr too, and it only ever had raster meshes by mistake.
    if (!shouldUseInteractiveViewport()) {
        if (!state->blasIndices.empty()) destroyRayFusionSceneAS();
        auto fresh = m_rayFusionSceneAS;
        if (!fresh) {
            fresh = std::make_shared<RayFusionSceneASResources>();
            m_rayFusionSceneAS = fresh;
        }
        fresh->ready = false;
        fresh->inactiveReason = "backend is not serving the interactive viewport";
        return false;
    }
    if (!m_device->hasHardwareRT() ||
        !m_device->getCapabilities().supportsRayQuery) {
        state->inactiveReason = m_device->hasHardwareRT()
            ? "device reports no ray query support"
            : "device reports no hardware ray tracing";
        return false;
    }
    if (m_rasterMeshes.empty() &&
        !(m_rayFusionSphereAS && m_rayFusionSphereAS->hasActiveSpheres())) {
        state->ready = false;
        state->inactiveReason = "raster geometry not built yet";
        return false;
    }
    // Re-read dynamic rows and current geometry every frame. Only stationary
    // scatter spans with unchanged writer revisions may reuse their digest.
    const auto signatureStart = std::chrono::steady_clock::now();
    std::unordered_set<std::string> rayFusionMeshKeys;
    rayFusionMeshKeys.reserve(m_rasterMeshes.size());
    state->delta.begin(*state, m_hairVkInstances.empty() &&
        !(m_rayFusionSphereAS && m_rayFusionSphereAS->hasActiveSpheres()));
    state->delta.scan(*state, m_rasterInstances, rayFusionMeshKeys,
        [](uint64_t seed, const auto& ri) { return mixPlacement(seed, ri); });
    auto geometrySignature = acousticCompatibleGeometrySignature(m_rasterMeshes, rayFusionMeshKeys);
    state->baseGeometry = geometrySignature;
    // Shadow cuts have independent lifetimes and never invalidate the shared AS.
    uint64_t instanceSignature = state->basePlacement;
    if (m_rayFusionSphereAS && m_rayFusionSphereAS->hasActiveSpheres()) {
        instanceSignature ^= m_rayFusionSphereAS->version() * 1099511628211ull;
        instanceSignature ^= static_cast<uint64_t>(m_rayFusionSphereAS->sphereCount()) << 32;
        instanceSignature ^= static_cast<uint64_t>(m_rayFusionSphereAS->blasIndex() + 1) * 0x9e3779b97f4a7c15ull;
    }
    state->lastSignatureMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - signatureStart).count();

    const bool reusable = state->ready || state->retained;
    state->retained = false;
    // Some meshes got other triangles, came or went: build only their BLASes. The others are known
    // by name and buffers; a mesh whose buffers were replaced is named in MeshTopologyEdits, since
    // Vulkan may hand its old handles out again. Skinned changes fall through to the full build.
    auto& swapped = MeshTopologyEdits::sceneAs;
    const auto swapMeshes = [&]() -> bool {
        if (!reusable || state->meshesSkipped || state->blasIndices.empty() ||
            swapped.count(MeshTopologyEdits::kEveryMesh)) return false;
        const auto wasSkinned = [&](const std::string& key) {
            return std::find(state->skinnedMeshKeys.begin(), state->skinnedMeshKeys.end(), key) !=
                   state->skinnedMeshKeys.end();
        };
        std::vector<std::string> added, changed, removed;
        for (const auto& [key, mesh] : m_rasterMeshes) {
            if (mesh.isScatterProxy || rayFusionMeshKeys.find(key) == rayFusionMeshKeys.end()) continue;
            const auto built = state->meshSignatures.find(key);
            const bool known = built != state->meshSignatures.end() && state->meshToBlas.count(key);
            if (known && !swapped.count(key) && built->second == meshGeometrySignature(mesh)) continue;
            if (mesh.hasSkinning || !mesh.vertexBuffer.buffer || mesh.vertexCount < 3u ||
                (known && wasSkinned(key))) return false;
            (known ? changed : added).push_back(key);
        }
        for (const auto& entry : state->meshToBlas) {
            // Every row of the scene names a mesh; a row without one leaves with it.
            if (rayFusionMeshKeys.count(entry.first) && m_rasterMeshes.count(entry.first)) continue;
            if (wasSkinned(entry.first)) return false;
            removed.push_back(entry.first);
        }
        // Another scene: the full build frees the old memory before it asks for the new.
        if (added.size() + changed.size() > 64 &&
            added.size() + changed.size() > state->meshToBlas.size()) return false;
        // New BLASes take emptied slots, or the end of the list while the list ends with ours.
        const size_t empty = state->freeBlas.size() + removed.size();
        if (added.size() > empty &&
            m_device->m_blasList.size() != size_t(state->blasIndices.back()) + 1u) return false;

        RTPERF_FRAME_SCOPE("rayfusion.blas.mesh_swap");
        drainInteractiveViewportInFlight();
        m_device->finishPendingBlasCompactions();
        for (const auto& key : removed) {
            const uint32_t slot = state->meshToBlas.at(key);
            releaseShadowBlas(*m_device, m_device->m_blasList[slot]);
            state->freeBlas.push_back(slot);
            state->meshToBlas.erase(key);
            state->meshSignatures.erase(key);
        }
        // All are built at the end of the list. Those that stay there come first; the rest move
        // into their slots from the back.
        struct Built {
            std::string key;
            uint32_t slot = UINT32_MAX;
        };
        std::vector<Built> built;
        const size_t growing = added.size() > state->freeBlas.size() ? added.size() - state->freeBlas.size() : 0u;
        for (size_t i = 0; i < added.size(); ++i) {
            uint32_t slot = UINT32_MAX;
            if (i >= growing) {
                slot = state->freeBlas.back();
                state->freeBlas.pop_back();
            }
            built.push_back({added[i], slot});
        }
        for (const auto& key : changed) built.push_back({key, state->meshToBlas.at(key)});

        auto& list = m_device->m_blasList;
        const size_t before = list.size();
        for (const auto& entry : built) {
            const auto& mesh = m_rasterMeshes.at(entry.key);
            if (m_device->createTriangleBLAS_Device(mesh.vertexBuffer, mesh.vertexCount, sizeof(float) * 3u,
                                                    mesh.indexBuffer, mesh.indexCount, nullptr, false) != UINT32_MAX) continue;
            m_device->finishPendingBlasCompactions();
            for (; list.size() > before; list.pop_back()) releaseShadowBlas(*m_device, list.back());
            return false;
        }
        // Before the moves: compaction finds a BLAS by its handle in the list.
        m_device->finishPendingBlasCompactions();
        for (size_t i = built.size(); i-- > 0;) {
            const uint32_t tail = static_cast<uint32_t>(before + i);
            uint32_t slot = built[i].slot;
            if (slot != UINT32_MAX) {
                releaseShadowBlas(*m_device, list[slot]); // already empty for a free slot
                list[slot] = list[tail];
                list.pop_back();
            } else {
                slot = tail;
            }
            state->meshToBlas[built[i].key] = slot;
            state->meshSignatures[built[i].key] = meshGeometrySignature(m_rasterMeshes.at(built[i].key));
        }
        for (size_t i = 0; i < growing; ++i) state->blasIndices.push_back(static_cast<uint32_t>(before + i));

        state->blasCount = static_cast<uint32_t>(state->meshToBlas.size());
        state->blasIndexed = 0;
        for (const auto& entry : state->meshToBlas) {
            const auto& mesh = m_rasterMeshes.at(entry.first);
            state->blasIndexed += mesh.indexBuffer.buffer && mesh.indexCount >= 3u ? 1u : 0u;
        }
        state->blasFlat = state->blasCount - state->blasIndexed;
        state->asBytes = 0;
        for (const uint32_t index : state->blasIndices) state->asBytes += m_device->blasResidentBytes(index);
        state->alternate = {};
        if (state->meshToBlas.empty() || !rebuildRayFusionTLAS()) return false;
        state->geometrySignature = geometrySignature;
        state->instanceSignature = instanceSignature;
        state->builtGeometryGeneration = m_rasterBuiltGeometryGeneration;
        return true;
    };
    // The signature follows the order of the mesh table, so a build that kept every mesh ends here
    // too, with nothing to do but the TLAS. Zero asks for the full build.
    if (!swapped.empty() || (reusable && state->geometrySignature &&
                             state->geometrySignature != geometrySignature)) {
        // A half done swap has old addresses in the TLAS: it must not be reused.
        if (!state->geometrySignature || !swapMeshes()) state->geometrySignature = 0;
        swapped.clear();
    }
    if (reusable && state->geometrySignature == geometrySignature &&
        state->tlasSerial == m_device->motionInstanceSerial() &&
        state->tlasCount == m_device->tlasInstanceCount() && m_device->m_motionLastSource == 0) {
        state->ready = true;
        state->inactiveReason.clear();
        state->shadow.service(*m_device, m_rasterMeshes, m_cachedGpuMaterials,
                              rayFusionMeshKeys, m_meshletMegaBuffer.get(),
                              [&] { drainInteractiveViewportInFlight(); });
        // Deformation first: it is independent of placement, and a mesh can
        // very easily skin without its node transform moving at all (a
        // character animated purely by bones is exactly that case). Handling it
        // only inside the instance-signature branch would mean the commonest
        // skinned scene never refits.
        state->placementPending = state->instanceSignature != instanceSignature ||
                                  state->delta.rosterChanged();
        refreshRayFusionSkinnedBLAS();
        state->placementPending = false;
        // It can give up: a failed top-level refresh leaves a current bottom
        // level under a stale top level, and it clears `ready` to say so. Not
        // re-reading that here would return true on exactly the structure it
        // just declared untraceable.
        if (!state->ready) return false;
        if (state->instanceSignature == instanceSignature && !state->delta.rosterChanged()) {
            return true; // camera motion changes neither, and must not rebuild
        }
        // Only placements moved: the BLASes are still correct, so rebuild the
        // TLAS alone. Tearing down every BLAS because an object slid sideways
        // would turn a cheap refresh into the most expensive path there is.
        const bool patched = state->delta.submit(*m_device, *state, m_rasterInstances);
        if (patched) {
            state->acousticPlacementSignature = state->delta.environmentSignature;
        }
        const bool built = patched || rebuildRayFusionTLAS();
        // Accept the signature either way. If every instance is now hidden there
        // is genuinely nothing to trace, and retrying that same conclusion on
        // every frame would burn the loop without ever changing the answer.
        state->instanceSignature = instanceSignature;
        if (built) {
            ++state->tlasOnlyRefreshes;
            return true;
        }
        state->ready = false;
        return false;
    }

    // ★★★ Only touch a BLAS list that is entirely ours (plus any hair BLASes
    //   appended by the shared VulkanBackendAdapter hair path). Hair BLASes
    //   are always placed AFTER m_meshBlasCount, so the owned range is
    //   [blasIndices.front() .. blasIndices.back()], which must sit at the
    //   start of m_blasList. Hair BLASes may follow.
    const size_t ownedEnd = state->blasIndices.empty()
        ? 0u : (state->blasIndices.back() + 1u);
    const size_t totalBlas = m_device->m_blasList.size();
    // Hair BLASes are the ones appended beyond the owned triangle range.
    const size_t hairBlasCount = (totalBlas > ownedEnd) ? (totalBlas - ownedEnd) : 0u;
    if (!state->blasIndices.empty() && totalBlas != ownedEnd && hairBlasCount == 0u) {
        state->inactiveReason = "another owner appended to this device BLAS list";
        return false;
    }
    if (state->blasIndices.empty() && !m_device->m_blasList.empty()
        && m_hairVkInstances.empty()
        && !(m_rayFusionSphereAS && m_rayFusionSphereAS->blasIndex() >= 0)) {
        state->inactiveReason = "device BLAS list already owned by the render backend";
        return false;
    }
    // Hair-only scene: hair BLASes are present but no RayFusion triangle
    // BLASes have been built yet. Allow the build to proceed — the hair
    // BLASes will be referenced by the TLAS but not owned/destroyed by us.
    const size_t hairBlasOffset = state->blasIndices.empty()
        ? m_device->m_blasList.size() : ownedEnd;

    RTPERF_FRAME_SCOPE("rayfusion.blas.build_all");
    const auto started = std::chrono::steady_clock::now();

    // Destroying an acceleration structure a queued frame may still trace is a
    // device loss, not a glitch. This codebase has already paid for that once.
    drainInteractiveViewportInFlight();
    state->ready = false;
    if (!state->blasIndices.empty()) {
        m_device->destroyOwnedBLASRange(state->blasIndices.front(),
                                        static_cast<uint32_t>(state->blasIndices.size()));
        state->blasIndices.clear();
    }
    state->freeBlas.clear();
    state->asBytes = 0;
    state->meshesSkipped = 0;
    state->blasIndexed = 0;
    state->blasFlat = 0;

    // BLAS residency deliberately mirrors RASTER residency, not scene content.
    // A hidden mesh keeps its raster vertex buffer (undo must be instant), so it
    // keeps its BLAS too; tying the BLAS to visibility instead would mean a
    // placement-only refresh could reference a BLAS that no longer exists.
    // blas_count is therefore a RESIDENCY number, and does not fall on delete.
    state->meshToBlas.clear();
    state->meshSignatures.clear();
    state->recordedCapacity = 0;
    state->placementInputs.instances.clear();
    state->alternate = {};
    // The shared scene can rebuild because of an unrelated mesh. Its
    // drained readers no longer hold any private shadow generation.
    state->shadow.pending.clear();
    state->shadow.groupDemand.clear();
    state->shadow.service(*m_device, m_rasterMeshes, m_cachedGpuMaterials,
                          rayFusionMeshKeys, m_meshletMegaBuffer.get(), [] {});
    state->skinnedBlasIndices.clear();
    state->skinnedMeshKeys.clear();
    auto& meshToBlas = state->meshToBlas;
    for (auto& [meshKey, mesh] : m_rasterMeshes) {
        // Impostor proxies are a raster LOD, not geometry: tracing them would
        // put a camera-facing billboard into the world the rays see.
        if (mesh.isScatterProxy) continue;
        if (rayFusionMeshKeys.find(meshKey) == rayFusionMeshKeys.end()) continue;
        if (!mesh.vertexBuffer.buffer || mesh.vertexCount < 3u) {
            ++state->meshesSkipped;
            continue;
        }
        uint64_t bytes = 0;
        // The index buffer is part of the geometry, not an optimisation: a
        // welded mesh built without it is a different (nonexistent) surface.
        // A skinned mesh is built UPDATABLE so the per-frame refit below is
        // legal; every other mesh keeps the faster non-updatable tree.
        const uint32_t index = m_device->createTriangleBLAS_Device(
            mesh.vertexBuffer, mesh.vertexCount, sizeof(float) * 3u,
            mesh.indexBuffer, mesh.indexCount, &bytes, mesh.hasSkinning);
        if (index == UINT32_MAX) {
            ++state->meshesSkipped;
            continue;
        }
        meshToBlas[meshKey] = index;
        state->meshSignatures[meshKey] = meshGeometrySignature(mesh);
        state->blasIndices.push_back(index);
        if (mesh.hasSkinning) {
            state->skinnedBlasIndices.push_back(index);
            state->skinnedMeshKeys.push_back(meshKey);
        }
        state->asBytes += bytes;
        if (mesh.indexBuffer.buffer && mesh.indexCount >= 3u) ++state->blasIndexed;
        else ++state->blasFlat;
    }

    // Before the TLAS build below: it fills skinnedSlotInstances through this.
    state->skinnedSlotByBlasOffset.clear();
    state->skinnedSlotInstances.assign(state->skinnedBlasIndices.size(), {});
    if (!state->skinnedBlasIndices.empty() && !state->blasIndices.empty()) {
        const uint32_t first = state->blasIndices.front();
        uint32_t last = first;
        for (const uint32_t index : state->blasIndices) last = (std::max)(last, index);
        state->skinnedSlotByBlasOffset.assign(size_t(last - first) + 1u, UINT32_MAX);
        for (size_t slot = 0; slot < state->skinnedBlasIndices.size(); ++slot) {
            const uint32_t index = state->skinnedBlasIndices[slot];
            if (index >= first && size_t(index - first) < state->skinnedSlotByBlasOffset.size()) {
                state->skinnedSlotByBlasOffset[index - first] = static_cast<uint32_t>(slot);
            }
        }
    }

    // ★ Before the TLAS: compaction MOVES a BLAS, and the TLAS reads the
    //   address from the device list when it writes its instances.
    m_device->finishPendingBlasCompactions();
    state->asBytes = 0;
    for (uint32_t index : state->blasIndices) {
        state->asBytes += m_device->blasResidentBytes(index);
    }

    if (meshToBlas.empty()) {
        state->inactiveReason = "no mesh produced a BLAS (missing device address or usage flag?)";
        state->ready = false;
        return false;
    }

    if (!rebuildRayFusionTLAS()) {
        state->ready = false;
        return false;
    }

    const auto finished = std::chrono::steady_clock::now();
    state->lastBuildMs =
        std::chrono::duration<double, std::milli>(finished - started).count();
    ++state->builds;
    state->blasCount = static_cast<uint32_t>(state->blasIndices.size());
    state->geometrySignature = geometrySignature;
    state->instanceSignature = instanceSignature;
    // The BLASes were just built over whatever pose is in the buffers right
    // now, so the current skin generation is already satisfied. Leaving this at
    // UINT64_MAX would spend a refit on the very first frame to reproduce the
    // tree that was just built.
    state->skinScheduler.reset(state->skinnedBlasIndices.size(), m_rasterSkinGeneration);
    for (size_t slot = 0; slot < state->skinnedMeshKeys.size(); ++slot) {
        const auto& mesh = m_rasterMeshes.at(state->skinnedMeshKeys[slot]);
        if (mesh.rasterSkinPaletteGeneration) {
            state->skinScheduler.complete(slot, mesh.rasterSkinPaletteGeneration);
        }
    }
    state->lastSkinBudgetFrame = UINT64_MAX;
    state->skinGeneration = m_rasterSkinGeneration;
    state->builtGeometryGeneration = m_rasterBuiltGeometryGeneration;
    state->inactiveReason.clear();
    state->ready = true;

    SCENE_LOG_INFO(std::string("[RayFusion] scene AS built: ") +
        std::to_string(state->blasCount) + " BLAS (" +
        std::to_string(state->blasIndexed) + " indexed, " +
        std::to_string(state->blasFlat) + " flat), " +
        std::to_string(state->instanceCount) + " instances, " +
        std::to_string(state->skinnedBlasIndices.size()) + " skinned, " +
        std::to_string(state->asBytes / 1024u) + " KB, " +
        std::to_string(state->lastBuildMs) + " ms, device=" +
        std::to_string(reinterpret_cast<uintptr_t>(m_device->getDevice())));
    return true;
}

// ★★★★★ The gate that decides whether anything deformed at all.
//
//   MEASURED 2026-09-13: without it the refit fired ~33 times a second on a
//   timeline parked at frame 0, at 2.18 ms a batch, while the whole rendered
//   frame cost 1.20 ms GPU. The bug was not the refit -- the refit is correct
//   and necessary -- it was asking the wrong question. The skinning COMPUTE
//   DISPATCH runs every frame whether or not the pose changed, so "a dispatch
//   happened" measures the plumbing, not the subject. The pose does.
//
//   Hashing the bone matrices is cheap in the only units that matter here: a
//   200-bone rig is 12.8 KB, against a BLAS refit plus a full TLAS rebuild plus
//   an in-flight drain. And it cannot go stale the way a dirty flag can, since
//   it is derived from the very values the skinning shader consumes.
void VulkanBackendAdapter::collectRasterSkinPalette(RasterMeshBuffer& mesh,
                                                    const std::vector<int32_t>& indices,
                                                    const std::vector<float>& weights) {
    std::unordered_set<uint32_t> referenced;
    const size_t count = std::min(indices.size(), weights.size());
    for (size_t index = 0; index < count; ++index) {
        if (indices[index] >= 0 && weights[index] != 0.0f) {
            referenced.insert(static_cast<uint32_t>(indices[index]));
        }
    }
    mesh.shadowSkinBoundsValid = false;
    mesh.rasterSkinPaletteGeneration = 0;
    mesh.rasterSkinPaletteIndices.assign(referenced.begin(), referenced.end());
    std::sort(mesh.rasterSkinPaletteIndices.begin(), mesh.rasterSkinPaletteIndices.end());
}

bool VulkanBackendAdapter::RasterMeshBuffer::shadowSkinWorldBounds(
    const Matrix4x4& transform, AABB& out) const {
    if (!shadowSkinBoundsValid) {
        return false;
    }
    out = transformBoxAffine(transform, shadowSkinLocalBounds);
    return finiteBox(out);
}

void VulkanBackendAdapter::noteSkinnedPose(const std::vector<Matrix4x4>& boneMatrices) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    // An empty pose is not a pose: callers already refuse to skin without
    // matrices, and treating "no data" as a new pose would refit on nothing.
    if (boneMatrices.empty()) return;
    static_assert(sizeof(Matrix4x4) == 16 * sizeof(float),
                  "Matrix4x4 must stay a bare float[4][4] for the raw-bytes pose hash");
    const uint64_t poseHash = hashMix(1469598103934665603ull, boneMatrices.data(),
                                      boneMatrices.size() * sizeof(Matrix4x4));
    // The COUNT goes in as well: a rig swap that happens to hash the same bytes
    // over a different number of bones is a different pose.
    uint64_t signature = hashMix(poseHash, uint64_t(boneMatrices.size()));
    for (const auto& entry : m_rasterMeshes) {
        if (entry.second.shapeBinding) {
            signature = hashMix(signature, entry.second.shapeBinding->applied);
        }
    }
    if (signature == m_rasterSkinPoseHash) return;
    m_rasterSkinPoseHash = signature;
    ++m_rasterSkinGeneration;
    // Kept for the refit scheduler's deformed bounds. Only on a REAL pose
    // change (after the early return above), so a held pose copies nothing.
    if (const auto state = m_rayFusionSceneAS) {
        state->lastBonePalette = boneMatrices;
    }
    for (auto& [key, mesh] : m_rasterMeshes) {
        if (mesh.rasterSkinPaletteIndices.empty()) {
            continue;
        }
        uint64_t paletteHash = 1469598103934665603ull;
        if (mesh.shapeBinding) {
            paletteHash = hashMix(paletteHash, mesh.shapeBinding->applied);
        }
        for (const uint32_t bone : mesh.rasterSkinPaletteIndices) {
            if (bone < boneMatrices.size()) {
                paletteHash = hashMix(paletteHash, uint64_t(bone));
                paletteHash = hashMix(paletteHash, &boneMatrices[bone], sizeof(Matrix4x4));
            }
        }
        if (!mesh.rasterSkinPaletteGeneration || mesh.rasterSkinPaletteHash != paletteHash) {
            mesh.rasterSkinPaletteHash = paletteHash;
            mesh.rasterSkinPaletteGeneration = m_rasterSkinGeneration;
            const auto box = m_rasterMeshBBoxes.find(key);
            mesh.shadowSkinBoundsValid =
                box != m_rasterMeshBBoxes.end() &&
                mesh.rasterSkinPaletteIndices.back() < boneMatrices.size() &&
                skinnedLocalBound(box->second, mesh.rasterSkinPaletteIndices,
                                  boneMatrices, mesh.shadowSkinLocalBounds);
        }
    }
}

bool VulkanBackendAdapter::rayFusionSkinnedRefitsPending() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    const auto state = m_rayFusionSceneAS;
    if (m_presentationTier == RenderPresentationTier::Automatic ||
        !allowsPresentationRayFusionAS() || m_viewportMode != ViewportMode::MaterialPreview ||
        !state || !state->ready || state->skinGeneration == m_rasterSkinGeneration) {
        return false;
    }
    RtShadowCoverage coverage{};
    std::string reason;
    return m_screenGiSettings.enabled || m_reflectionSettings.enabled ||
           rtShadowCoveredLight(coverage, reason);
}

// Brings the skinned BLASes up to the pose the skinning compute just wrote.
// Silent and free when the pose is unchanged: noteSkinnedPose only advances the
// generation on a real pose change, so a held pose compares two integers.
// During playback it runs once per POSE, not once per rendered frame -- on the
// measured scene that was 33 refits a second against 84 rendered frames.
void VulkanBackendAdapter::refreshRayFusionSkinnedBLAS() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!allowsPresentationRayFusionAS()) {
        return;
    }
    auto state = m_rayFusionSceneAS;
    if (!state || !m_device) return;
    if (state->skinnedBlasIndices.empty()) {
        // Nothing to refit, but the generation still has to be adopted or every
        // future frame would re-enter this and conclude the same thing.
        state->skinGeneration = m_rasterSkinGeneration;
        return;
    }
    if (state->skinGeneration == m_rasterSkinGeneration) return;

    const bool budgeted = m_presentationTier != RenderPresentationTier::Automatic &&
                          m_rasterFrameCounter != 0;
    if (budgeted && state->lastSkinBudgetFrame == m_rasterFrameCounter) {
        return;
    }
    state->lastSkinBudgetFrame = m_rasterFrameCounter;
    constexpr size_t maxRefitsPerFrame = 8;
    constexpr auto recordingBudget = std::chrono::milliseconds(2);
    auto& scheduler = state->skinScheduler;
    const size_t maxRefits = budgeted ? maxRefitsPerFrame : scheduler.size();
    const auto desiredGeneration = [&](size_t slot) {
        const auto it = m_rasterMeshes.find(state->skinnedMeshKeys[slot]);
        return it != m_rasterMeshes.end() && it->second.rasterSkinPaletteGeneration
            ? it->second.rasterSkinPaletteGeneration : m_rasterSkinGeneration;
    };
    const auto pending = [&] {
        for (size_t slot = 0; slot < scheduler.size(); ++slot) {
            if (scheduler.needsRefit(slot, desiredGeneration(slot))) {
                return true;
            }
        }
        return false;
    };
    if (!pending()) {
        state->skinGeneration = m_rasterSkinGeneration;
        return;
    }

    // ── Frustum + projected-size priority (budgeted mode only) ──────────────
    // Camera source: the SAME per-frame raster camera state the raster frustum
    // culler uses (m_frustumPlanes / m_rasterCullCameraPosition /
    // m_rasterCullFocalLengthPixels, written by renderInteractiveViewportImpl
    // before the MaterialPreview bindings call ensureRayFusionSceneAS). A UI
    // warmer calling earlier in a frame sees the previous frame's camera: one
    // frame of lag, bounded by the starvation rule anyway.
    // Unbudgeted (Automatic tier): no gating, every stale slot refits.
    const size_t slotCount = scheduler.size();
    std::vector<uint64_t> desired(slotCount);
    for (size_t slot = 0; slot < slotCount; ++slot) desired[slot] = desiredGeneration(slot);
    std::vector<SkinnedAsSlotView> views(slotCount);
    SkinnedAsPolicy policy;
    if (!budgeted) {
        policy.minScreenPx = 0.0f;
        policy.maxDeferFrames = 0;
    } else {
        policy = skinnedAsPolicy();
        const bool haveCamera = m_rasterCullFocalLengthPixels > 0.0f;
        for (size_t slot = 0; haveCamera && slot < slotCount; ++slot) {
            if (!scheduler.needsRefit(slot, desired[slot])) continue;
            SkinnedAsSlotView& view = views[slot];
            const auto meshIt = m_rasterMeshes.find(state->skinnedMeshKeys[slot]);
            const std::vector<uint32_t>* tracedPtr = slot < state->skinnedSlotInstances.size()
                ? &state->skinnedSlotInstances[slot] : nullptr;
            if (meshIt == m_rasterMeshes.end() || !tracedPtr || tracedPtr->empty()) {
                // Not in the TLAS at all (every instance hidden): nothing
                // traces it, so it is off-screen in every sense that matters.
                view.inFrustum = false;
                view.screenPx = 0.0f;
                continue;
            }
            bool measured = false;
            bool inFrustum = false;
            float screenPx = 0.0f;
            AABB local;
            bool haveLocal = false;
            for (const uint32_t instanceIndex : *tracedPtr) {
                if (instanceIndex >= m_rasterInstances.size()) continue;
                const auto& ri = m_rasterInstances[instanceIndex];
                if (ri.meshKey != state->skinnedMeshKeys[slot] || ri.mask == 0) continue;
                if (!haveLocal) {
                    haveLocal = skinnedLocalBound(ri.localBBox,
                        meshIt->second.rasterSkinPaletteIndices, state->lastBonePalette, local);
                    if (!haveLocal) break;
                }
                const AABB world = transformBoxAffine(ri.transform, local);
                if (!finiteBox(world)) continue;
                measured = true;
                if (!isAABBInFrustum(world)) continue;
                inFrustum = true;
                const Vec3 center = (world.min + world.max) * 0.5f;
                const float radius = ((world.max - world.min) * 0.5f).length();
                const float distance = (center - m_rasterCullCameraPosition).length();
                const float px = distance <= radius
                    ? std::numeric_limits<float>::infinity()
                    : 2.0f * radius * m_rasterCullFocalLengthPixels / distance;
                screenPx = (std::max)(screenPx, px);
            }
            if (!measured) {
                // Unknown bound: never defer what cannot be measured, but do
                // not let it outrank characters that are known to be large.
                view.inFrustum = true;
                view.screenPx = policy.minScreenPx;
                continue;
            }
            view.inFrustum = inFrustum;
            view.screenPx = screenPx;
        }
    }
    const std::vector<size_t> order =
        scheduler.plan(desired, views, m_rasterFrameCounter, maxRefits, policy);
    if (order.empty()) {
        // Every stale slot is deferred this frame. skinGeneration stays behind,
        // so rayFusionSkinnedRefitsPending keeps frames coming until the
        // starvation bound picks the deferred slots up.
        return;
    }

    std::vector<size_t> attempted;
    attempted.reserve(order.size());
    const auto started = std::chrono::steady_clock::now();
    // Raster tracing and the one-shot use the same viewport compute queue.
    // Order earlier AS readers and skinning writes before the in-place build.
    VkCommandBuffer cmd = m_device->beginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        state->skinRefitFailures += state->skinnedBlasIndices.size();
        return;
    }
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                           VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &before, 0, nullptr, 0, nullptr);

    uint32_t refitted = 0;
    for (const size_t slot : order) {
        if (budgeted && !attempted.empty() &&
            std::chrono::steady_clock::now() - started >= recordingBudget) {
            break;   // the rest stays stale and keeps aging toward overdue
        }
        attempted.push_back(slot);
        if (m_device->recordTriangleBLASRefit(cmd, state->skinnedBlasIndices[slot])) {
            ++refitted;
        } else {
            ++state->skinRefitFailures;
        }
    }
    VkMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    after.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &after, 0, nullptr, 0, nullptr);
    // If placements changed the caller immediately publishes the new array.
    // Otherwise rebuild bounds directly in this submission, with no host upload.
    const auto blasDone = std::chrono::steady_clock::now();
    const bool boundsRecorded = refitted > 0 && !state->placementPending &&
        ShadowBuild::refreshBounds(*m_device, cmd, state->tlasCount, state->tlasSerial);
    if (!m_device->endSingleTimeCommandsAsync(cmd)) {
        state->skinRefitFailures += refitted;
        state->ready = false;
        state->geometrySignature = 0;
        return;
    }
    state->skinRefits += refitted;
    if (boundsRecorded) {
        ++state->tlasRecordedRefreshes;
    }
    // *** The TLAS is NOT independent of a BLAS refit. Each TLAS instance
    //   carries the world AABB of the BLAS as it stood when the TLAS was built,
    //   and traversal rejects a ray on that box before it ever reaches the
    //   bottom level. A skinned arm that swings outside the box it had at build
    //   time therefore stops casting a shadow ENTIRELY -- and only the part
    //   that left the box does, which reads as a shadow with a bite out of it
    //   rather than as a missing feature. Refreshing the top level is what
    //   makes the refit above visible to a ray at all.
    if (refitted > 0 && !boundsRecorded && !state->placementPending &&
        !rebuildRayFusionTLAS()) {
        // The bottom level is now current but the top level is not, and there
        // is no honest way to trace that. Fall back to a full rebuild next
        // frame rather than serving a half-updated structure.
        state->ready = false;
        state->geometrySignature = 0;
    }
    const auto finished = std::chrono::steady_clock::now();
    using Ms = std::chrono::duration<double, std::milli>;
    state->lastSkinDrainMs = 0.0;
    state->lastSkinBlasMs = Ms(blasDone - started).count();
    state->lastSkinTlasMs = Ms(finished - blasDone).count();
    state->lastSkinRefitMs = Ms(finished - started).count();
    // A permanently invalid BLAS is attempted once per pose. A submit failure
    // takes the earlier rebuild path and leaves all work unacknowledged.
    for (const size_t slot : attempted) {
        scheduler.complete(slot, desiredGeneration(slot));
    }
    if (!pending()) {
        state->skinGeneration = m_rasterSkinGeneration;
    }
}

bool VulkanBackendAdapter::rebuildRayFusionTLAS() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!allowsPresentationRayFusionAS()) {
        return false;
    }
    auto state = m_rayFusionSceneAS;
    if (!state || !m_device) return false;

    RTPERF_FRAME_SCOPE("rayfusion.tlas.placements");
    auto& tlasInfo = state->placementInputs;
    const bool simple = m_hairVkInstances.empty() &&
        !(m_rayFusionSphereAS && m_rayFusionSphereAS->hasActiveSpheres());
    if (!state->alternate.rotate(*state, m_rasterInstances, simple)) {
        auto& inputs = tlasInfo.instances;
        inputs.resize((std::min)(inputs.size(), size_t(state->instanceCount)));
        inputs.reserve(m_rasterInstances.size() + m_hairVkInstances.size() + 1);
        uint32_t written = 0;
        auto lastBlas = state->meshToBlas.end();
        const std::string* lastMesh = nullptr;
        state->delta.fixed = {};
        state->delta.refits = 0;
        state->delta.staticSlots.clear();
        state->delta.sameMesh.clear();
        state->shadow.rasterSlots.clear();
        state->shadow.byRasterSlot.assign(m_rasterInstances.size(), UINT32_MAX);
        state->acousticSimulationVisuals.clear();
        state->hitTransforms.clear();
        for (auto& traced : state->skinnedSlotInstances) traced.clear();
        state->instancesSkipped = 0;
        state->instancesHidden = 0;
        state->worldBoundsValid = false;
        for (int axis = 0; axis < 3; ++axis) {
            state->worldMin[axis] = std::numeric_limits<float>::max();
            state->worldMax[axis] = -std::numeric_limits<float>::max();
        }
        for (const auto& instance : m_rasterInstances) {
            if (instance.rayFusionExcluded) continue;
            // *** scene.delete does NOT erase anything: it sets mask = 0 and leaves
            //   the mesh and the instance resident so undo is instant. The raster
            //   draw loop skips mask == 0, and the traced scene MUST make the same
            //   cut -- an object the user deleted may not keep blocking light. A
            //   masked-out TLAS slot would be equivalent for tracing, but it makes
            //   instance_count report a scene that is not the one being traced, and
            //   this repo's most expensive bug class is an instrument that lies.
            if (!lastMesh || *lastMesh != instance.meshKey) {
                lastBlas = state->meshToBlas.find(instance.meshKey);
                lastMesh = &instance.meshKey;
            }
            const auto it = lastBlas;
            if (it == state->meshToBlas.end()) continue; // proxy or skipped mesh
            if (instance.mask == 0) {
                // Counted only for instances that would OTHERWISE be traced, so the
                // number answers "what did visibility remove", not "what is absent".
                // An empty splat-pool slot is absent, not removed.
                if (!instance.simPoolSlot) ++state->instancesHidden;
                continue;
            }
            if (written >= kMaxSceneASInstances) {
                ++state->instancesSkipped;
                continue;
            }
            if (written == inputs.size()) {
                inputs.emplace_back();
            }
            auto& entry = inputs[written];
            entry.blasIndex = it->second;
            entry.transform = instance.transform;
            entry.mask = instance.mask;
            entry.customIndex = written++;
            if (!state->skinnedSlotByBlasOffset.empty() && !state->blasIndices.empty() &&
                it->second >= state->blasIndices.front()) {
                const size_t offset = size_t(it->second - state->blasIndices.front());
                if (offset < state->skinnedSlotByBlasOffset.size()) {
                    const uint32_t slot = state->skinnedSlotByBlasOffset[offset];
                    if (slot < state->skinnedSlotInstances.size()) {
                        state->skinnedSlotInstances[slot].push_back(
                            static_cast<uint32_t>(&instance - m_rasterInstances.data()));
                    }
                }
            }
            RayFusionUpload::put(state->hitMeshKeys, entry.customIndex, instance.meshKey);
            state->shadow.rasterSlots.push_back(
                static_cast<uint32_t>(&instance - m_rasterInstances.data()));
            state->shadow.byRasterSlot[state->shadow.rasterSlots.back()] = entry.customIndex;
            RayFusionUpload::put(state->acousticNodeNames, entry.customIndex, instance.nodeName);
            state->acousticSimulationVisuals.push_back(instance.simPoolSlot);
            state->hitTransforms.push_back(instance.transform);
            state->delta.sameMesh.push_back(entry.customIndex > 0 &&
                state->hitMeshKeys[entry.customIndex - 1] == instance.meshKey);
            state->delta.staticSlots.push_back(instance.scatterGroupId >= 0 && !instance.simPoolSlot);
            if (state->delta.staticSlots.back()) {
                state->delta.fixed.include(instance.worldBBox);
            }
            // `worldBBox` zaten instance kurulurken hesaplanmis; burada yalnizca
            // indirgeniyor. Sonsuz/NaN bir kutu TEK BASINA butun sahneyi yutar ve
            // izgarayi olcusuz yapar, o yuzden eleniyor -- sessizce kabul etmek
            // "izgara neden 10^7 metre" sorusunu birakirdi.
            const Vec3 lo = instance.worldBBox.min;
            const Vec3 hi = instance.worldBBox.max;
            const float mn[3]{lo.x, lo.y, lo.z};
            const float mx[3]{hi.x, hi.y, hi.z};
            bool finite = true;
            for (int axis = 0; axis < 3; ++axis)
                if (!std::isfinite(mn[axis]) || !std::isfinite(mx[axis]) || mx[axis] < mn[axis])
                    finite = false;
            if (!finite) continue;
            for (int axis = 0; axis < 3; ++axis) {
                state->worldMin[axis] = (std::min)(state->worldMin[axis], mn[axis]);
                state->worldMax[axis] = (std::max)(state->worldMax[axis], mx[axis]);
            }
            state->worldBoundsValid = true;
        }
        inputs.resize(written);
        state->instanceCount = written;
        state->hitMeshKeys.resize(state->instanceCount);
        state->acousticNodeNames.resize(state->instanceCount);
    }

    // ── Hair AABB BLAS instances ────────────────────────────────────
    // Hair BLAS’ları RayFusion TLAS’ına opak occluder olarak eklenir.
    // customIndex, mesh instance’larından SONRA başlar: bounce shader bu
    // offset’i kullanarak hair hit’lerini triangle hit’lerden ayırır.
    // Hair’in AABB BLAS’ı zaten device’ta oluşturulmuş durumdadır
    // (VulkanBackendAdapter::uploadHairStrands / uploadHairGuidesGPU).
    state->hairInstanceCount = 0;
    for (const auto& hi : m_hairVkInstances) {
        if (tlasInfo.instances.size() >= kMaxSceneASInstances) break;
        VulkanRT::TLASInstance entry;
        entry.blasIndex   = hi.blasIndex;
        entry.transform   = hi.transform;
        entry.mask        = hi.mask;
        // customIndex, mesh instance sayacından devam eder.
        // Bounce shader’da instance >= state->instanceCount ise hair.
        entry.customIndex = static_cast<uint32_t>(tlasInfo.instances.size());
        tlasInfo.instances.push_back(entry);
        ++state->hairInstanceCount;
    }

    if (m_rayFusionSphereAS && m_rayFusionSphereAS->hasActiveSpheres()) {
        m_rayFusionSphereAS->appendTlasInstance(tlasInfo.instances);
    }

    if (tlasInfo.instances.empty()) {
        state->instanceCount = 0;
        state->inactiveReason = state->instancesHidden > 0
            ? "every raster instance is hidden; nothing to trace"
            : "no raster instance referenced a built BLAS";
        return false;
    }

    // ★★★ Placement-only refresh WITHOUT a host wait (2026-11-24). Drifting
    //   balloon meshes change placements ~30 times a second; each refresh used
    //   to drain every in-flight frame, destroy the TLAS and build a new one
    //   with a synchronous submit: the Player's longest frame was that drain,
    //   4-5 ms idle and 12-17 ms while a pop's simulation filled the queue.
    //   Within allocated capacity, rebuild the same object in place using an
    //   async one-shot on the viewport's single queue (createTLAS recorded mode
    //   orders it after in-flight traces and before later frames with barriers
    //   and writes the instance array inside the command buffer). Anything
    //   else - first build, capacity growth, refused recording - is the old
    //   drained synchronous path, which also re-arms ALLOW_UPDATE.
    tlasInfo.allowUpdate = true;
    const uint32_t wanted = static_cast<uint32_t>(tlasInfo.instances.size());
    // perf.list: "rayfusion.tlas.recorded_refresh" vs "rayfusion.tlas.sync_rebuild"
    // (count = how often, total_ms = host cost; the sync one includes its drain).
    bool recordedRefresh = false;
    // BUILD (never UPDATE) permits a different primitive count within
    // the last synchronous allocation. Only reuse our own live CPU mirror.
    if (wanted <= state->recordedCapacity && wanted <= 65536 &&
        state->tlasSerial == m_device->motionInstanceSerial() &&
        m_device->m_motionLastSource == 0 && m_device->canUpdateTLAS(state->tlasCount)) {
        RTPERF_FRAME_SCOPE("rayfusion.tlas.recorded_refresh");
        if (VkCommandBuffer cmd = m_device->beginSingleTimeCommands()) {
            m_device->createTLAS(tlasInfo, cmd);
            const bool accepted = m_device->canUpdateTLAS(wanted);   // false = refused, nothing built
            recordedRefresh = m_device->endSingleTimeCommandsAsync(cmd) && accepted;
        }
    }
    if (recordedRefresh) {
        ++state->tlasRecordedRefreshes;
    } else {
        RTPERF_FRAME_SCOPE("rayfusion.tlas.sync_rebuild");
        // The TLAS a queued frame may be tracing is replaced here, so the same
        // drain the BLAS teardown needs applies (it waits async one-shots too).
        drainInteractiveViewportInFlight();
        m_device->createTLAS(tlasInfo, VK_NULL_HANDLE);
        state->recordedCapacity = m_device->canUpdateTLAS(wanted) ? wanted : 0;
        ++state->tlasSyncRebuilds;
    }
    if (m_device->getTLASHandle() == VK_NULL_HANDLE ||
        m_device->tlasInstanceCount() != wanted) {
        state->inactiveReason = "TLAS handle or built instance count is invalid";
        return false;
    }

    state->tlasSerial = m_device->motionInstanceSerial();
    state->tlasCount = wanted;
    state->delta.acceptRoster();
    // The base signatures precede LOD and procedural additions. Without
    // pool slots their inputs are identical to the audio environment.
    state->acousticGeometrySignature = state->baseGeometry;
    state->acousticPlacementSignature = state->basePlacement;
    if (state->hasSimulationPool) {
        std::unordered_set<std::string> environmentKeys;
        state->delta.scatter.collectEnvironmentKeys(m_rasterInstances, environmentKeys);
        state->acousticGeometrySignature =
            acousticCompatibleGeometrySignature(m_rasterMeshes, environmentKeys);
        state->acousticPlacementSignature = state->delta.environmentSignature;
    }

    return true;
}

bool VulkanBackendAdapter::rayFusionAcousticGeometry(audio::AcousticGpuGeometry& out) const {
    const auto state = m_rayFusionSceneAS;
    if (!state || !state->ready || m_rayFusionSceneASYielded || !allowsPresentationRayFusionAS()) {
        out.error = "Raster scene AS is unavailable; audio does not build or reclaim it";
        return false;
    }
    if (state->skinGeneration != m_rasterSkinGeneration ||
        state->builtGeometryGeneration != m_rasterBuiltGeometryGeneration) {
        out.error = "Raster AS has not incorporated the current geometry/skin revision";
        return false;
    }
    std::unordered_set<std::string> keys;
    for (const auto& instance : m_rasterInstances) {
        if (!instance.rayFusionExcluded && !instance.simPoolSlot) {
            keys.insert(instance.meshKey);
        }
    }
    if (RayFusionScatterRuns::environment(m_rasterInstances,
            [](uint64_t seed, const auto& ri) { return mixPlacement(seed, ri); }) !=
            state->acousticPlacementSignature ||
        acousticCompatibleGeometrySignature(m_rasterMeshes, keys) !=
            state->acousticGeometrySignature) {
        out.error = "Raster AS has not incorporated current geometry/instance placements";
        return false;
    }
    if (state->instancesSkipped || state->instancesHidden || state->meshesSkipped ||
        state->hairInstanceCount ||
        state->acousticNodeNames.size() != state->hitMeshKeys.size() ||
        state->acousticSimulationVisuals.size() != state->hitMeshKeys.size() ||
        state->hitMeshKeys.empty() ||
        state->hitMeshKeys.size() > audio::kAcousticGpuMaxInstances ||
        state->instanceCount != state->hitMeshKeys.size()) {
        out.error = "Raster AS has hidden, skipped or unsupported acoustic geometry";
        return false;
    }
    for (std::size_t i = 0; i < state->hitMeshKeys.size(); ++i) {
        if (state->acousticSimulationVisuals[i]) {
            // Preserve the exact TLAS slot for shader candidate filtering.
            audio::AcousticGpuInstance ignored;
            ignored.defined = audio::kAcousticIgnoredVisual;
            out.instances.push_back(ignored);
            out.names.emplace_back();
            ++out.ignoredSimulationInstances;
            continue;
        }
        const auto found = m_rasterMeshes.find(state->hitMeshKeys[i]);
        if (found == m_rasterMeshes.end() || state->acousticNodeNames[i].empty()) {
            out.error = "Raster AS object identity is unavailable";
            return false;
        }
        const auto& mesh = found->second;
        audio::AcousticGpuInstance item;
        item.positions = mesh.vertexBuffer.deviceAddress;
        item.indices = mesh.indexCount >= 3 ? mesh.indexBuffer.deviceAddress : 0;
        item.vertexCount = mesh.vertexCount;
        item.triangleCount = item.indices ? mesh.indexCount / 3 : mesh.vertexCount / 3;
        if (!item.positions || !item.triangleCount ||
            mesh.vertexBuffer.size < uint64_t(mesh.vertexCount) * 12 ||
            (mesh.indexCount >= 3 && (!item.indices ||
                mesh.indexBuffer.size < uint64_t(mesh.indexCount) * 4))) {
            out.error = "Raster AS acoustic geometry buffers are unavailable";
            return false;
        }
        out.instances.push_back(item);
        out.names.push_back(state->acousticNodeNames[i]);
    }
    out.revision = std::to_string(state->geometrySignature) + ":" +
        std::to_string(state->instanceSignature) + ":" + std::to_string(state->skinRefits);
    out.boundaryRevision = std::to_string(state->acousticGeometrySignature) + ":" +
        std::to_string(state->acousticPlacementSignature) + ":" +
        std::to_string(state->builtGeometryGeneration) + ":" + std::to_string(state->skinRefits);
    return true;
}

bool VulkanBackendAdapter::getRayFusionHitInstances(
    std::vector<RayFusion::HitInstance>& out) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    RTPERF_FRAME_SCOPE("rayfusion.tlas.resolve_hits");
    out.clear();
    const auto state = m_rayFusionSceneAS;
    if (!state || !state->ready) return false;
    // ★★★★ One entry per TLAS INSTANCE, but the payload is per MESH. Built
    //   straight off hitMeshKeys, this hashed the referenced mesh's ENTIRE
    //   material-ID stream once per entry -- so every frame it re-hashed the
    //   whole scene's ID streams, and any mesh referenced by several instances
    //   paid again for each one. On a foliage scene (22M flat triangles = 66M
    //   vertices = 264 MB of serial hashing per frame, plus repeats) that is
    //   one core at 100% while the GPU waits. Resolve each DISTINCT mesh once
    //   and expand by index; the published array and its customIndex order stay
    //   byte-identical, so nothing downstream can tell the difference.
    std::unordered_map<std::string, uint32_t> resolved;
    std::vector<RayFusion::HitInstance> unique;
    unique.reserve(64u);
    out.reserve(state->hitMeshKeys.size());
    // The run boundaries were recorded when assigning customIndex. Resolve
    // addresses afresh for each mesh, even when placement order is unchanged.
    const auto& runs = state->delta.sameMesh;
    for (const auto& key : state->hitMeshKeys) {
        if (!out.empty() && out.size() < runs.size() && runs[out.size()]) {
            out.push_back(out.back());
            continue;
        }
        const auto cached = resolved.find(key);
        if (cached != resolved.end()) {
            out.push_back(unique[cached->second]);
            continue;
        }
        const auto it = m_rasterMeshes.find(key);
        if (it == m_rasterMeshes.end()) return false;
        const auto& mesh = it->second;
        RayFusion::HitInstance hit{};
        hit.positions = mesh.vertexBuffer.deviceAddress;
        hit.materialIds = mesh.matIdBuffer.deviceAddress;
        hit.vertexCount = mesh.vertexCount;
        // Mirrors the BLAS build above EXACTLY. If these two ever disagree,
        // primitiveIndex resolves against a different triangulation than the
        // one the ray hit, and the shader reads someone else's corner.
        const bool indexed = mesh.indexBuffer.buffer && mesh.indexCount >= 3u &&
            mesh.indexBuffer.deviceAddress &&
            mesh.indexBuffer.size >= uint64_t(mesh.indexCount) * sizeof(uint32_t);
        hit.indices = indexed ? mesh.indexBuffer.deviceAddress : 0ull;
        hit.triangleCount = indexed ? mesh.indexCount / 3u : mesh.vertexCount / 3u;
        // A mesh with no UVs is a real state, not a failure: the raster path
        // only allocates uvBuffer when the geometry carries texture
        // coordinates. Publishing 0 lets the shader fall back to the scalar
        // colour instead of sampling a buffer that does not exist. The size
        // check is not paranoia -- reading two floats per vertex past the end
        // of a short buffer is a device fault, not a wrong pixel.
        const bool uvsUsable = mesh.uvBuffer.buffer && mesh.uvBuffer.deviceAddress &&
            mesh.uvBuffer.size >= uint64_t(mesh.vertexCount) * 2u * sizeof(float);
        hit.uvs = uvsUsable ? mesh.uvBuffer.deviceAddress : 0ull;
        // Material reassignment can update the existing GPU buffer in place, so
        // the ID stream has to reach the publication signature. CACHED: the
        // stream only changes where cpuMatIds is written, and every such site
        // clears matIdsHashValid.
        hit.contentHash = static_cast<uint32_t>(meshMatIdsHash(mesh));
        if (!hit.positions || !hit.materialIds || !hit.triangleCount ||
            mesh.matIdBuffer.size < uint64_t(hit.vertexCount) * sizeof(uint32_t)) return false;
        resolved.emplace(key, static_cast<uint32_t>(unique.size()));
        unique.push_back(hit);
        out.push_back(hit);
    }
    return !out.empty();
}

// ★★★★★ Emissive geometriyi ORNEKLENEBILIR bir isik listesine cevirir.
//
//   Bu, eksik olan yetenegi degil KESTIRICIYI duzeltir. `rfBounceRadiance`
//   donusu zaten `emission + diffuse * incoming`; yani emissive bir ucgene
//   CARPAN isin emission'i getiriyordu. Sorun sunu bulmakti: isik tablosu
//   yalnizca point + directional oldugu icin (Spot/Area bile
//   `unsupportedLights`) bir lamba ancak yarim kure isininin SANSINA
//   bulunuyordu, 1-4 ornek/piksel ile.
//
// ★★★ AYNI KESIK: liste `hitMeshKeys` / `hitTransforms` uzerinden kurulur,
//   yani TLAS'a giren instance kumesinin TAM AYNISI. Gizli (mask==0) ya da cap
//   ile elenen bir instance'i isik saymak, hicbir seyin ENGELLEYEMEDIGI bir
//   isik uretirdi: golge isini o ucgeni bulamaz, katki her yerde gorunur.
bool VulkanBackendAdapter::getRayFusionEmissiveTriangles(
    std::vector<RayFusion::EmissiveTriangle>& out,
    std::vector<uint8_t>& materialInNee,
    RayFusion::BounceStatus& status) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    out.clear();
    materialInNee.assign(m_cachedGpuMaterials.size(), 0u);
    status.emissiveTriangles = 0;
    status.emissiveDropped = 0;
    status.emissiveSkippedIndexed = 0;
    status.emissiveRejectedTransparent = 0;
    status.emissiveArea = 0.0f;
    const auto state = m_rayFusionSceneAS;
    if (!state || !state->ready) return false;
    if (state->hitMeshKeys.size() != state->hitTransforms.size()) return false;
    if (m_cachedGpuMaterials.empty()) return false;

    // Cap: tablo sinirsiz buyuyemez (emissive bir arazi milyonlarca ucgen
    // demek). Asilanlar SAYILIR -- sessizce kirpilmis bir isik listesi,
    // "lamba yeterince aydinlatmiyor" olarak raporlanir ve sebebi gorunmez.
    constexpr size_t kMaxEmissiveTriangles = 8192;
    // Radyans esigi: sifira yakin emission'lari isik yapmak, tablonun tamamini
    // katkisi olcum gurultusunun altinda kalan ucgenlerle doldurmak olurdu.
    constexpr float kMinEmissiveRadiance = 1e-3f;

    // --- 1. GECIS: MALZEME UYGUNLUGU ---------------------------------------
    // *** Karar MALZEME granulunde verilir, ucgen granulunde DEGIL, ve sebebi
    //   tek sayim sozlesmesidir: `rfBounceRadiance` bir malzemenin emission'ini
    //   ya NEE'ye BIRAKIR ya kendisi ekler. Bir malzemenin ucgenlerinin bir
    //   kismi listede bir kismi disinda olsa iki yol da yarim kalirdi --
    //   listedeki kisim IKI kez, disindaki HIC sayilmazdi.
    struct EmissiveCandidate {
        float radiance[3]{};
        uint32_t triangles = 0;
        bool viable = true;
    };
    std::vector<EmissiveCandidate> candidates(m_cachedGpuMaterials.size());
    for (size_t id = 0; id < m_cachedGpuMaterials.size(); ++id) {
        const auto& material = m_cachedGpuMaterials[id];
        auto& candidate = candidates[id];
        const float strength = std::isfinite(material.emission_strength)
            ? std::max(material.emission_strength, 0.0f) : 0.0f;
        const float channels[3] = {
            (std::isfinite(material.emission_r) ? std::max(material.emission_r, 0.0f) : 0.0f) * strength,
            (std::isfinite(material.emission_g) ? std::max(material.emission_g, 0.0f) : 0.0f) * strength,
            (std::isfinite(material.emission_b) ? std::max(material.emission_b, 0.0f) : 0.0f) * strength};
        candidate.radiance[0] = channels[0];
        candidate.radiance[1] = channels[1];
        candidate.radiance[2] = channels[2];
        if (std::max(channels[0], std::max(channels[1], channels[2])) < kMinEmissiveRadiance) {
            candidate.viable = false;  // emissive degil: sayilacak bir sey yok
            continue;
        }
        // ★★★ Bu deponun en pratik surprizi: LAMBA ABAJURLARI TRANSPARAN.
        //   Yarisaydam bir emissive yuzeyi alan isigi gibi ornekleyip golge
        //   isinini de ondan gecirmek, isigi iki kez saymak olurdu. Kapsam
        //   disi ve SAYILIR: "en cok beklenen emissive nesne tam olarak katki
        //   VERMEYEN nesne" surprizi gorunur olsun.
        if (material.opacity < 0.999f || material.transmission > 0.001f) {
            candidate.viable = false;
            ++status.emissiveRejectedTransparent;
        }
    }

    // Nothing glows: skip the geometry walk. This runs after every TLAS change,
    // and walking each instance's triangles froze a 650k-plant island for 1.8 s
    // per moved object.
    if (std::none_of(candidates.begin(), candidates.end(),
                     [](const EmissiveCandidate& c) { return c.viable; })) {
        return false;  // out is empty and materialInNee is all zero, as below
    }
    // The ids a mesh carries are cached with it, so meshes that cannot glow cost nothing here.
    // Only a glowing mesh has its triangles walked, once for all of its instances.
    struct Glow {
        const RasterMeshBuffer* mesh = nullptr;
        bool counted = false;
        std::vector<std::pair<uint32_t, uint32_t>> triangles; // material id, count
    };
    std::unordered_map<std::string, Glow> glowByMesh;
    for (const auto& [key, mesh] : m_rasterMeshes) {
        if (mesh.isScatterProxy || mesh.cpuMatIds.size() < size_t(mesh.vertexCount)) continue;
        for (const uint32_t encoded : mesh.materialUsage.ids(mesh.cpuMatIds)) {
            const uint32_t id = encoded & 0x7fffffffu;
            if (id >= candidates.size() || !candidates[id].viable) continue;
            glowByMesh[key].mesh = &mesh;
            break;
        }
    }
    if (glowByMesh.empty()) return false;
    // Rows of one mesh follow each other: look a name up only where it changes.
    std::vector<std::pair<size_t, Glow*>> glowing;
    const std::string* lastKey = nullptr;
    Glow* lastGlow = nullptr;
    for (size_t instance = 0; instance < state->hitMeshKeys.size(); ++instance) {
        const std::string& key = state->hitMeshKeys[instance];
        if (!lastKey || key != *lastKey) {
            const auto found = glowByMesh.find(key);
            lastGlow = found != glowByMesh.end() ? &found->second : nullptr;
            lastKey = &key;
        }
        if (lastGlow) glowing.emplace_back(instance, lastGlow);
    }

    // Indeksli (welded) mesh bir malzemeyi KISMI birakabilir; o malzeme
    // butunuyle elenir, cunku kismi temsil tek sayim sozlesmesini bozar.
    for (const auto& [instance, entryGlow] : glowing) {
        auto& glow = entryGlow->triangles;
        if (entryGlow->counted) {
            for (const auto& [id, count] : glow) candidates[id].triangles += count;
            continue;
        }
        entryGlow->counted = true;
        const auto& mesh = *entryGlow->mesh;
        if (mesh.cpuPositions.size() < size_t(mesh.vertexCount) * 3u) continue;
        // ★ Welded mesh'in indeks tamponu yalnizca GPU'da (RasterMeshBuffer'da
        //   cpuIndices YOK), yani ucgenleri CPU'da COZULEMEZ. `triangle*3` ile
        //   dogrudan vertex dizisine girmek, ucgeni DEPOLAMA SIRASINDAN
        //   uydurmak olurdu -- bu depo o hatayi BLAS tarafinda bir kez odedi.
        if (mesh.indexBuffer.buffer && mesh.indexCount >= 3u) {
            bool removed = false;
            for (const uint32_t encoded : mesh.materialUsage.ids(mesh.cpuMatIds)) {
                const uint32_t id = encoded & 0x7fffffffu;
                if (id < candidates.size() && candidates[id].viable) {
                    candidates[id].viable = false;
                    removed = true;
                }
            }
            if (removed) ++status.emissiveSkippedIndexed;
            continue;
        }
        const uint32_t triangleCount = mesh.vertexCount / 3u;
        for (uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
            const uint32_t id = mesh.cpuMatIds[triangle * 3u] & 0x7fffffffu;
            if (id >= candidates.size() || !candidates[id].viable) continue;
            ++candidates[id].triangles;
            const auto entry = std::find_if(glow.begin(), glow.end(),
                                            [id](const auto& g) { return g.first == id; });
            if (entry == glow.end()) glow.emplace_back(id, 1u);
            else ++entry->second;
        }
    }

    // Cap'i MALZEME butunuyle uygula: sigmayan malzeme tamamen disarida kalir
    // ve ucgenleri `emissiveDropped`'a yazilir. Yarim alinan bir malzeme, iki
    // yolun da yarim kalmasi demek olurdu.
    size_t budget = kMaxEmissiveTriangles;
    for (size_t id = 0; id < candidates.size(); ++id) {
        auto& candidate = candidates[id];
        if (!candidate.viable || candidate.triangles == 0) {
            candidate.viable = false;
            continue;
        }
        if (candidate.triangles > budget) {
            candidate.viable = false;
            status.emissiveDropped += candidate.triangles;
            continue;
        }
        budget -= candidate.triangles;
        materialInNee[id] = 1u;
    }

    // --- 2. GECIS: UCGENLERI URET ------------------------------------------
    std::vector<float> areas;
    out.reserve(kMaxEmissiveTriangles - budget);
    areas.reserve(out.capacity());
    for (const auto& [instance, entryGlow] : glowing) {
        if (std::none_of(entryGlow->triangles.begin(), entryGlow->triangles.end(),
                         [&](const auto& g) { return candidates[g.first].viable; })) continue;
        const auto& mesh = *entryGlow->mesh;
        if (mesh.cpuPositions.size() < size_t(mesh.vertexCount) * 3u) continue;
        if (mesh.indexBuffer.buffer && mesh.indexCount >= 3u) continue;
        const Matrix4x4& model = state->hitTransforms[instance];
        const uint32_t triangleCount = mesh.vertexCount / 3u;
        for (uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
            const uint32_t corner = triangle * 3u;
            const uint32_t id = mesh.cpuMatIds[corner] & 0x7fffffffu;
            if (id >= candidates.size() || !candidates[id].viable) continue;

            Vec3 world[3];
            for (uint32_t v = 0; v < 3; ++v) {
                const size_t base = size_t(corner + v) * 3u;
                world[v] = model.transform_point(Vec3(mesh.cpuPositions[base],
                                                      mesh.cpuPositions[base + 1],
                                                      mesh.cpuPositions[base + 2]));
            }
            const float area = 0.5f *
                (world[1] - world[0]).cross(world[2] - world[0]).length();
            // Dejenere ucgen hicbir isik tasimaz; alan agirligi onu zaten hic
            // secmezdi, ama CDF'de 0'a bolme riskini burada kesiyoruz.
            if (!std::isfinite(area) || area <= 0.0f) continue;

            RayFusion::EmissiveTriangle entry{};
            for (uint32_t v = 0; v < 3; ++v) {
                float* target = v == 0 ? entry.v0 : (v == 1 ? entry.v1 : entry.v2);
                target[0] = world[v].x;
                target[1] = world[v].y;
                target[2] = world[v].z;
            }
            entry.v1[3] = area;
            entry.radiance[0] = candidates[id].radiance[0];
            entry.radiance[1] = candidates[id].radiance[1];
            entry.radiance[2] = candidates[id].radiance[2];
            out.push_back(entry);
            areas.push_back(area);
            status.emissiveArea += area;
        }
    }

    // ★★ Alan-agirlikli CDF. Uniform secim, buyuk bir emissive duvari ile
    //   kucuk bir filamani AYNI olasilikla secerdi ve varyans duvarin
    //   katkisinda patlardi. `v0.w` artan normalize kumulatif; GPU ikili arama
    //   yapar ve katkiyi toplam ALANLA carpar (pdf = 1 / toplamAlan).
    if (!out.empty() && status.emissiveArea > 0.0f) {
        float accumulated = 0.0f;
        for (size_t i = 0; i < out.size(); ++i) {
            accumulated += areas[i];
            out[i].v0[3] = accumulated / status.emissiveArea;
            // ★ Toplam alan HER girise yazilir, bir header elemanina DEGIL: bir
            //   header, CDF ikili aramasinin indekslemesini kaydirirdi ve
            //   belirtisi "yanlis ucgen orneklendi" olurdu. pdf = 1/toplamAlan
            //   oldugu icin shader bu sayiya her ornekte ihtiyac duyuyor.
            out[i].v2[3] = status.emissiveArea;
        }
        // Yuvarlama son kovayi 1'in ALTINDA birakirsa, u=1'e yakin bir ornek
        // hicbir ucgeni secemez ve katki sessizce duser.
        out.back().v0[3] = 1.0f;
    } else {
        // ★★★★ Hicbir ucgen uretilemediyse hicbir malzeme temsil EDILMIYOR:
        //   tek sayim bayragi TEMIZLENMELI. Yoksa emission hem NEE'den (liste
        //   bos) hem yarim kure isinindan (bayrak onu susturuyor) DUSER ve
        //   lambalar GI'da tamamen kaybolur -- eklemeye calistigimiz seyin
        //   tam tersi.
        std::fill(materialInNee.begin(), materialInNee.end(), uint8_t(0));
    }
    status.emissiveTriangles = static_cast<uint32_t>(out.size());
    return !out.empty();
}

bool VulkanBackendAdapter::getRayFusionSceneASStatus(RayFusionSceneASStatus& out) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    out = {};
    out.hardware_rt = m_device && m_device->hasHardwareRT();
    out.yielded = m_rayFusionSceneASYielded;
    out.yields = m_rayFusionSceneASYields;
    if (m_device) {
        out.vram_measured = m_device->queryDeviceLocalMemory(out.vram_usage_bytes,
                                                             out.vram_budget_bytes);
    }
    const auto state = m_rayFusionSceneAS;
    if (!state) {
        out.inactive_reason = m_rayFusionSceneASYielded
            ? "yielded: the viewport shows Rendered, the render backend owns the VRAM"
            : "scene AS has never been requested on this backend";
        return false;
    }
    out.ready = state->ready;
    out.blas_count = state->blasCount;
    out.instance_count = state->instanceCount;
    out.instances_skipped = state->instancesSkipped;
    {
        const auto rfCap = getLastRayFusionScatterCap();
        out.instances_dropped_cap = rfCap.droppedInstances;
        out.groups_dropped_cap = rfCap.droppedGroupNames;
    }
    out.instances_hidden = state->instancesHidden;
    out.blas_indexed = state->blasIndexed;
    for (const auto& pair : state->shadow.groups) {
        const auto count = uint32_t(pair.second.parts.size());
        out.blas_count += count;
        out.blas_indexed += count;
    }
    for (const auto& pair : state->shadow.resident) {
        if (pair.second.blas.deviceAddress) {
            ++out.blas_count;
            ++out.blas_indexed;
        }
    }
    out.blas_flat = state->blasFlat;
    out.meshes_skipped = state->meshesSkipped;
    out.as_bytes = state->asBytes + state->shadow.bytes;
    out.last_build_ms = state->lastBuildMs;
    out.builds = state->builds;
    out.built_geometry_generation = state->builtGeometryGeneration;
    out.geometry_signature = state->geometrySignature;
    out.instance_signature = state->instanceSignature;
    out.signature_ms = state->lastSignatureMs;
    out.tlas_only_refreshes = state->tlasOnlyRefreshes;
    out.tlas_recorded_refreshes = state->tlasRecordedRefreshes;
    out.tlas_sync_rebuilds = state->tlasSyncRebuilds;
    out.world_bounds_valid = state->worldBoundsValid;
    for (int axis = 0; axis < 3; ++axis) {
        out.world_min[axis] = state->worldMin[axis];
        out.world_max[axis] = state->worldMax[axis];
    }
    out.blas_skinned = static_cast<uint32_t>(state->skinnedBlasIndices.size());
    out.skin_refits = state->skinRefits;
    out.skin_refit_failures = state->skinRefitFailures;
    out.last_skin_refit_ms = state->lastSkinRefitMs;
    out.last_skin_drain_ms = state->lastSkinDrainMs;
    out.last_skin_blas_ms = state->lastSkinBlasMs;
    out.last_skin_tlas_ms = state->lastSkinTlasMs;
    out.inactive_reason = state->inactiveReason;
    return true;
}

void VulkanBackendAdapter::destroyRayFusionSceneAS() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto state = m_rayFusionSceneAS;
    if (!state || !m_device) {
        m_rayFusionSceneAS.reset();
        return;
    }
    if (m_rayFusionSphereAS) {
        m_rayFusionSphereAS->destroy(*m_device);
    }
    state->shadow.clear(*m_device);
    if (!state->blasIndices.empty()) {
        m_device->destroyOwnedBLASRange(state->blasIndices.front(),
                                        static_cast<uint32_t>(state->blasIndices.size()));
    }
    m_rayFusionSceneAS.reset();
}

void VulkanBackendAdapter::syncRayFusionSpheresFromGroups(
    const std::vector<InstanceGroup>& instanceGroups) {
    if (!m_device || !m_device->isInitialized()) return;

    RayFusion::SphereCloudSnapshot snap;
    RayFusion::collectRayFusionSpheres(instanceGroups, snap, m_rayFusionSpherePrevCache);

    if (snap.instances.empty()) {
        const bool hadAny = (m_rayFusionSpheres && m_rayFusionSpheres->hasSpheres()) ||
                            (m_rayFusionSphereAS && m_rayFusionSphereAS->hasActiveSpheres());
        if (m_rayFusionSpheres) {
            m_rayFusionSpheres->clear();
        }
        if (m_rayFusionSphereAS) {
            m_rayFusionSphereAS->clear(*m_device);
        }
        if (hadAny) {
            ++m_rayFusionSphereVersion;
            markRasterShadowCacheDirty();
            m_interactiveViewport.dirty = true;
        }
        return;
    }

    if (!m_rayFusionSpheres) {
        m_rayFusionSpheres = std::make_shared<RayFusion::SphereImpostorRenderer>();
    }
    ++m_rayFusionSphereVersion;
    const uint64_t ver = m_rayFusionSphereVersion;
    m_rayFusionSpheres->upload(
        *m_device,
        snap.instances.data(),
        static_cast<uint32_t>(snap.instances.size()),
        snap.boundsMin,
        snap.boundsMax,
        ver);

    if (m_device->hasHardwareRT() &&
        m_device->getCapabilities().supportsRayQuery &&
        !m_rayFusionSceneASYielded &&
        shouldUseInteractiveViewport()) {
        if (!m_rayFusionSphereAS) {
            m_rayFusionSphereAS = std::make_shared<RayFusion::SphereSceneAS>();
            m_rayFusionSphereAS->initialize(*m_device);
        }
        std::vector<RayFusion::RayFusionSphereGpuRecord> records(snap.instances.size());
        for (size_t i = 0; i < snap.instances.size(); ++i) {
            const auto& src = snap.instances[i];
            auto& dst = records[i];
            dst.center_x = src.center_x;
            dst.center_y = src.center_y;
            dst.center_z = src.center_z;
            dst.radius = src.radius;
            dst.material_id = src.material_id;
            dst.object_random = src.object_random;
            dst.pad0 = 0u;
            dst.pad1 = 0u;
        }
        m_rayFusionSphereAS->update(
            *m_device,
            records.data(),
            static_cast<uint32_t>(records.size()),
            ver);
    }

    markRasterShadowCacheDirty();
    m_interactiveViewport.dirty = true;
}

void VulkanBackendAdapter::destroyRayFusionSpheres() {
    if (m_rayFusionSpheres && m_device && m_device->isInitialized()) {
        m_rayFusionSpheres->destroy(m_device->getDevice());
    }
    m_rayFusionSpheres.reset();
    if (m_rayFusionSphereAS && m_device && m_device->isInitialized()) {
        m_rayFusionSphereAS->destroy(*m_device);
    }
    m_rayFusionSphereAS.reset();
    m_rayFusionSpherePrevCache.clear();
}

VkBuffer VulkanBackendAdapter::rayFusionSphereSsboBuffer() const {
    if (m_rayFusionSphereAS) {
        VkBuffer buf = m_rayFusionSphereAS->ssboBuffer();
        if (buf != VK_NULL_HANDLE) return buf;
    }
    if (m_device && m_device->isInitialized()) {
        auto* self = const_cast<VulkanBackendAdapter*>(this);
        if (!self->m_rayFusionSphereAS) {
            self->m_rayFusionSphereAS = std::make_shared<RayFusion::SphereSceneAS>();
            self->m_rayFusionSphereAS->initialize(*self->m_device);
        }
        return self->m_rayFusionSphereAS->ssboBuffer();
    }
    return VK_NULL_HANDLE;
}

VkDeviceSize VulkanBackendAdapter::rayFusionSphereSsboSize() const {
    if (m_rayFusionSphereAS && m_rayFusionSphereAS->ssboBuffer() != VK_NULL_HANDLE) {
        return m_rayFusionSphereAS->ssboSize();
    }
    return sizeof(RayFusion::RayFusionSphereGpuRecord);
}

void VulkanBackendAdapter::yieldRayFusionSceneAS(bool allowReuse) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (m_rayFusionSceneASYielded && allowReuse) return;
    m_rayFusionSceneASYielded = true;
    const auto state = m_rayFusionSceneAS;
    if (!state) return;
    constexpr uint64_t mib = 1024ull * 1024ull;
    const uint64_t released = state->asBytes + state->shadow.bytes;
    uint64_t usage = 0;
    uint64_t budget = 0;
    if (allowReuse && (state->ready || state->retained) && released <= 128 * mib &&
        m_device && m_device->queryDeviceLocalMemory(usage, budget) && budget > usage &&
        budget - usage >= (std::max)(uint64_t(2048 * mib), budget / 4)) {
        state->retained = true;
        state->ready = false;
        state->inactiveReason = "yielded: retained until viewport geometry revalidation";
        SCENE_LOG_INFO("[RayFusion] scene AS retained for viewport return: " +
                       std::to_string(released / mib) + " MB");
        return;
    }
    // The caller drained this backend; the AS must not be referenced by an
    // in-flight shadow/probe submit when its memory goes.
    destroyRayFusionSceneAS();
    ++m_rayFusionSceneASYields;
    SCENE_LOG_INFO("[RayFusion] scene AS yielded to the render backend: " +
                   std::to_string(released / (1024ull * 1024ull)) + " MB released");
}

bool VulkanBackendAdapter::isRayFusionSceneASYielded() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    return m_rayFusionSceneASYielded;
}

} // namespace Backend
