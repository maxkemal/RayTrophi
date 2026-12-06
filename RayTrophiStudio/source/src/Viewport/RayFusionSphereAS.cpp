#include "Viewport/RayFusionSphereAS.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace RayFusion {

namespace {

uint32_t capacityWithHeadroom(uint32_t count) {
    const uint64_t desired = static_cast<uint64_t>(count) +
                             static_cast<uint64_t>(count) / 8ull + 64ull;
    const uint64_t maxU32 = (std::numeric_limits<uint32_t>::max)();
    return static_cast<uint32_t>((std::min)(desired, maxU32));
}

void buildSphereAabbs(const RayFusionSphereGpuRecord* records,
                      uint32_t count,
                      std::vector<VkAabbPositionsKHR>& outAabbs) {
    outAabbs.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        const RayFusionSphereGpuRecord& rec = records[i];
        VkAabbPositionsKHR aabb{};
        if (rec.radius > 0.0f &&
            std::isfinite(rec.center_x) &&
            std::isfinite(rec.center_y) &&
            std::isfinite(rec.center_z) &&
            std::isfinite(rec.radius)) {
            aabb.minX = rec.center_x - rec.radius;
            aabb.minY = rec.center_y - rec.radius;
            aabb.minZ = rec.center_z - rec.radius;
            aabb.maxX = rec.center_x + rec.radius;
            aabb.maxY = rec.center_y + rec.radius;
            aabb.maxZ = rec.center_z + rec.radius;
        }
        outAabbs[i] = aabb;
    }
}

} // namespace

bool SphereSceneAS::initialize(VulkanRT::VulkanDevice& device) {
    if (!device.isInitialized()) {
        return false;
    }
    if (m_dummyBuffer.buffer != VK_NULL_HANDLE) {
        return true;
    }

    const RayFusionSphereGpuRecord zeroRecord{};
    VulkanRT::BufferCreateInfo ci;
    ci.size = sizeof(RayFusionSphereGpuRecord);
    ci.usage = VulkanRT::BufferUsage::STORAGE;
    ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
    ci.initialData = &zeroRecord;
    m_dummyBuffer = device.createBuffer(ci);
    return m_dummyBuffer.buffer != VK_NULL_HANDLE;
}

bool SphereSceneAS::update(VulkanRT::VulkanDevice& device,
                           const RayFusionSphereGpuRecord* records,
                           uint32_t count,
                           uint64_t version) {
    if (!device.isInitialized()) {
        return false;
    }
    if (m_dummyBuffer.buffer == VK_NULL_HANDLE && !initialize(device)) {
        return false;
    }

    if (count == 0u) {
        if (version == m_version && m_count == 0u) {
            return true;
        }
        m_count = 0u;
        m_version = version;
        return true;
    }

    if (records == nullptr) {
        return false;
    }

    // Also verify the underlying BLAS and SSBO still exist; an external m_blasList reset
    // (such as yieldRayFusionSceneAS) invalidates m_blasIndex even if version matches.
    if (version == m_version &&
        count == m_count &&
        m_ssboBuffer.buffer != VK_NULL_HANDLE &&
        hasValidBlas(device)) {
        return true;
    }

    if (!device.hasHardwareRT()) {
        return false;
    }

    const uint64_t requiredBytes =
        static_cast<uint64_t>(count) * sizeof(RayFusionSphereGpuRecord);
    if (m_ssboBuffer.buffer == VK_NULL_HANDLE || count > m_ssboCapacity) {
        device.destroyBuffer(m_ssboBuffer);
        m_ssboCapacity = 0u;

        const uint32_t newCapacity = capacityWithHeadroom(count);
        VulkanRT::BufferCreateInfo ci;
        ci.size = static_cast<uint64_t>(newCapacity) * sizeof(RayFusionSphereGpuRecord);
        ci.usage = VulkanRT::BufferUsage::STORAGE;
        ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
        ci.initialData = nullptr;
        m_ssboBuffer = device.createBuffer(ci);
        if (m_ssboBuffer.buffer == VK_NULL_HANDLE) {
            m_count = 0u;
            m_version = 0u;
            return false;
        }
        m_ssboCapacity = newCapacity;
    }

    device.uploadBuffer(m_ssboBuffer, records, requiredBytes, 0);

    buildSphereAabbs(records, count, m_scratchAabbs);

    bool blasOk = false;
    if (hasValidBlas(device) && count <= m_blasCapacity) {
        blasOk = device.updateFoamSphereBLAS(
            static_cast<uint32_t>(m_blasIndex), m_scratchAabbs);
    }

    if (!blasOk) {
        // Preserve our existing m_blasList slot index if another owner (e.g. hair) sits
        // after us, avoiding dead tombstone entries in m_blasList across capacity growths.
        const int preservedSlot = hasValidBlas(device) ? m_blasIndex : -1;
        releaseBlas(device);

        const uint32_t newBlasCapacity = capacityWithHeadroom(count);
        const uint32_t createdIndex =
            device.createFoamSphereBLAS(m_scratchAabbs, newBlasCapacity);
        if (createdIndex == UINT32_MAX ||
            createdIndex >= device.m_blasList.size()) {
            m_count = 0u;
            m_version = 0u;
            return false;
        }

        if (preservedSlot >= 0 &&
            static_cast<size_t>(preservedSlot) < createdIndex &&
            createdIndex + 1u == device.m_blasList.size()) {
            device.m_blasList[static_cast<size_t>(preservedSlot)] =
                device.m_blasList[createdIndex];
            device.m_blasList.pop_back();
            m_blasIndex = preservedSlot;
        } else {
            m_blasIndex = static_cast<int>(createdIndex);
        }

        m_blasHandle = device.m_blasList[static_cast<size_t>(m_blasIndex)].accel;
        m_blasCapacity = newBlasCapacity;
    }

    m_count = count;
    m_version = version;
    return true;
}

void SphereSceneAS::clear(VulkanRT::VulkanDevice& device) {
    if (m_dummyBuffer.buffer == VK_NULL_HANDLE && device.isInitialized()) {
        initialize(device);
    }
    m_count = 0u;
    m_version = 0u;
}

void SphereSceneAS::destroy(VulkanRT::VulkanDevice& device) {
    device.destroyBuffer(m_ssboBuffer);
    device.destroyBuffer(m_dummyBuffer);
    releaseBlas(device);
    m_scratchAabbs.clear();
    m_ssboCapacity = 0u;
    m_count = 0u;
    m_version = 0u;
}

bool SphereSceneAS::hasActiveSpheres() const {
    return m_count > 0u && m_blasIndex >= 0;
}

int SphereSceneAS::blasIndex() const {
    return m_blasIndex;
}

uint32_t SphereSceneAS::sphereCount() const {
    return m_count;
}

uint64_t SphereSceneAS::version() const {
    return m_version;
}

VkBuffer SphereSceneAS::ssboBuffer() const {
    if (m_count > 0u && m_ssboBuffer.buffer != VK_NULL_HANDLE) {
        return m_ssboBuffer.buffer;
    }
    return m_dummyBuffer.buffer;
}

VkDeviceSize SphereSceneAS::ssboSize() const {
    if (m_count > 0u && m_ssboBuffer.buffer != VK_NULL_HANDLE) {
        return static_cast<VkDeviceSize>(m_count) * sizeof(RayFusionSphereGpuRecord);
    }
    return sizeof(RayFusionSphereGpuRecord);
}

void SphereSceneAS::appendTlasInstance(
    std::vector<VulkanRT::TLASInstance>& outInstances) const {
    if (!hasActiveSpheres()) {
        return;
    }

    VulkanRT::TLASInstance entry;
    entry.blasIndex = static_cast<uint32_t>(m_blasIndex);
    entry.transform = Matrix4x4::identity();
    entry.materialIndex = 0u;
    entry.customIndex = kRayFusionSphereCustomIndex;
    entry.mask = 0xFFu;
    entry.frontFaceCCW = true;
    entry.sbtRecordOffset = 0u;
    outInstances.push_back(entry);
}

void SphereSceneAS::setBlasIndex(int blasIndex) {
    m_blasIndex = blasIndex;
}

bool SphereSceneAS::hasValidBlas(const VulkanRT::VulkanDevice& device) const {
    if (m_blasIndex < 0 || m_blasHandle == VK_NULL_HANDLE) {
        return false;
    }
    const size_t idx = static_cast<size_t>(m_blasIndex);
    if (idx >= device.m_blasList.size()) {
        return false;
    }
    const VulkanRT::AccelStructHandle& handle = device.m_blasList[idx];
    return handle.accel == m_blasHandle &&
           handle.deviceAddress != 0 &&
           handle.vertexBuffer.buffer != VK_NULL_HANDLE;
}

void SphereSceneAS::releaseBlas(VulkanRT::VulkanDevice& device) {
    if (m_blasIndex >= 0 &&
        m_blasHandle != VK_NULL_HANDLE &&
        static_cast<size_t>(m_blasIndex) < device.m_blasList.size()) {
        const size_t idx = static_cast<size_t>(m_blasIndex);
        VulkanRT::AccelStructHandle& blas = device.m_blasList[idx];
        // Match exact handle identity so an externally cleared/rebuilt m_blasList
        // can never cause us to destroy another owner's BLAS.
        if (blas.accel == m_blasHandle) {
            if (device.isInitialized() &&
                blas.accel != VK_NULL_HANDLE &&
                device.fpDestroyAccelerationStructureKHR) {
                device.fpDestroyAccelerationStructureKHR(
                    device.getDevice(), blas.accel, nullptr);
            }
            blas.accel = VK_NULL_HANDLE;
            blas.deviceAddress = 0;
            device.destroyBuffer(blas.buffer);
            if (!blas.externalGeometry) {
                device.destroyBuffer(blas.vertexBuffer);
            }
            device.destroyBuffer(blas.skinScratchBuffer);
            blas = {};
            if (idx + 1u == device.m_blasList.size()) {
                device.m_blasList.pop_back();
            }
        }
    }
    m_blasHandle = VK_NULL_HANDLE;
    m_blasIndex = -1;
    m_blasCapacity = 0u;
}

} // namespace RayFusion
