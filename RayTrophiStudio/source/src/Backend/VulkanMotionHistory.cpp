#include "Backend/VulkanMotionHistory.h"

#include "Backend/VulkanBackend.h"

#include <cmath>
#include <cstring>

namespace VulkanRT {

namespace {

constexpr uint32_t kParamSlots = 4;   // > frames in flight, so a slot is never rewritten while read

struct SkinnedPositionCopy {
    VkBuffer source;
    uint64_t sourceAddress;
    uint64_t indexAddress;
    uint32_t blasIndex;
    uint32_t vertexCount;
    uint32_t triangleCount;

    bool operator==(const SkinnedPositionCopy& other) const {
        return source == other.source && sourceAddress == other.sourceAddress &&
               indexAddress == other.indexAddress && blasIndex == other.blasIndex &&
               vertexCount == other.vertexCount && triangleCount == other.triangleCount;
    }

    uint64_t size() const { return uint64_t(vertexCount) * 3 * sizeof(float); }
    uint64_t stride() const { return (size() + 15u) & ~uint64_t{15}; }
};

struct alignas(16) SkinnedPositionEntry {
    uint64_t positionAddress;
    uint32_t vertexCount;
    uint32_t triangleCount;
};
static_assert(sizeof(SkinnedPositionEntry) == 16);

float halton(uint32_t index, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

} // namespace

struct VulkanMotionHistory::Impl {
    ImageHandle motion;
    ImageHandle history[2];
    BufferHandle params;
    BufferHandle skinnedPositions;
    BufferHandle skinnedTable;
    std::vector<SkinnedPositionCopy> skinnedCopies;
    uint32_t skinnedTableCount = 0;
    bool skinnedSeeded = false;
    bool skinnedRecorded = false;
    bool skinnedPreparedValid = false;
    bool dispatchPrepared = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t activeWidth = 0, activeHeight = 0;
    bool externalJitter = false;
    float externalOffset[2]{};
    uint32_t readIndex = 0;
    bool historyValid = false;
    bool prevCameraValid = false;
    float pendingCamera[4][4] = {};
    float prevCamera[4][4] = {};
    uint64_t dispatch = 0;
};

VulkanMotionHistory::VulkanMotionHistory()
    : m_impl(std::make_unique<Impl>()) {}

VulkanMotionHistory::~VulkanMotionHistory() = default;

bool VulkanMotionHistory::ensure(VulkanDevice& device, uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return false;
    if (m_impl->width == width && m_impl->height == height && m_impl->motion.image &&
        m_impl->history[0].image && m_impl->history[1].image && m_impl->params.buffer) {
        return true;
    }
    destroy(device);

    constexpr VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    m_impl->motion = device.createImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
    for (auto& h : m_impl->history)
        h = device.createImage2D(width, height, VK_FORMAT_R32G32B32A32_UINT, usage);

    BufferCreateInfo pci;
    pci.size = sizeof(MotionParamsGPU) * kParamSlots;
    pci.usage = BufferUsage::STORAGE;
    pci.location = MemoryLocation::CPU_TO_GPU;
    pci.initialData = nullptr;
    m_impl->params = device.createBuffer(pci);

    if (!m_impl->motion.image || !m_impl->history[0].image || !m_impl->history[1].image ||
        !m_impl->params.buffer || m_impl->params.deviceAddress == 0) {
        destroy(device);
        return false;
    }
    m_impl->width = width;
    m_impl->height = height;
    device.clearImages({
        { &m_impl->motion, 0.0f, 0.0f, 0.0f, 1.0f },
        { &m_impl->history[0], 0.0f, 0.0f, 0.0f, 0.0f },
        { &m_impl->history[1], 0.0f, 0.0f, 0.0f, 0.0f }
    });
    invalidate();
    return true;
}

void VulkanMotionHistory::destroy(VulkanDevice& device) {
    if (m_impl->motion.image) device.destroyImage(m_impl->motion);
    for (auto& h : m_impl->history)
        if (h.image) device.destroyImage(h);
    if (m_impl->params.buffer) device.destroyBuffer(m_impl->params);
    if (m_impl->skinnedPositions.buffer) device.destroyBuffer(m_impl->skinnedPositions);
    if (m_impl->skinnedTable.buffer) device.destroyBuffer(m_impl->skinnedTable);
    m_impl->motion = {};
    m_impl->history[0] = {};
    m_impl->history[1] = {};
    m_impl->params = {};
    m_impl->skinnedPositions = {};
    m_impl->skinnedTable = {};
    m_impl->skinnedCopies.clear();
    m_impl->skinnedTableCount = 0;
    m_impl->width = 0;
    m_impl->height = 0;
    invalidate();
}

void VulkanMotionHistory::setEnabled(bool enabled) {
    // History written before the AOV was switched off is not the previous dispatch.
    if (enabled && !m_enabled) invalidate();
    m_enabled = enabled;
}

void VulkanMotionHistory::invalidate() {
    m_impl->historyValid = false;
    m_impl->prevCameraValid = false;
    m_impl->skinnedSeeded = false;
    m_impl->skinnedRecorded = false;
    m_impl->skinnedPreparedValid = false;
    m_impl->dispatchPrepared = false;
    ++m_counters.history_resets;
}

void VulkanMotionHistory::ensureSkinnedPositions(
    VulkanDevice& device, const std::vector<AccelStructHandle>& blases) {
    std::vector<SkinnedPositionCopy> copies;
    uint64_t bytes = 0;
    for (size_t i = 0; i < blases.size(); ++i) {
        const auto& blas = blases[i];
        if (!blas.hasSkinning || blas.externalGeometry || !blas.accel ||
            !blas.vertexBuffer.buffer || !blas.vertexBuffer.deviceAddress ||
            blas.vertexCount < 3) {
            continue;
        }
        const uint32_t triangleCount = blas.indexBuffer.deviceAddress
            ? blas.indexCount / 3 : blas.vertexCount / 3;
        const SkinnedPositionCopy copy{blas.vertexBuffer.buffer, blas.vertexBuffer.deviceAddress,
            blas.indexBuffer.deviceAddress, static_cast<uint32_t>(i), blas.vertexCount,
            triangleCount};
        if (triangleCount > 0 && copy.size() <= blas.vertexBuffer.size) {
            copies.push_back(copy);
            bytes += copy.stride();
        }
    }
    if (copies == m_impl->skinnedCopies) {
        return;
    }

    if (m_impl->skinnedPositions.buffer || m_impl->skinnedTable.buffer) {
        // A recorded trace may still reference both allocations. A layout change
        // is infrequent and drains only at this resource replacement boundary.
        device.waitIdle();
        device.destroyBuffer(m_impl->skinnedPositions);
        device.destroyBuffer(m_impl->skinnedTable);
    }
    m_impl->skinnedCopies.clear();
    m_impl->skinnedTableCount = 0;
    m_impl->skinnedSeeded = false;
    if (copies.empty()) {
        return;
    }

    BufferCreateInfo positions{};
    positions.size = bytes;
    positions.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
    positions.location = MemoryLocation::GPU_ONLY;
    m_impl->skinnedPositions = device.createBuffer(positions);

    const uint32_t count = copies.back().blasIndex + 1;
    BufferCreateInfo table{};
    table.size = uint64_t(count) * sizeof(SkinnedPositionEntry);
    table.usage = BufferUsage::STORAGE;
    table.location = MemoryLocation::CPU_TO_GPU;
    m_impl->skinnedTable = device.createBuffer(table);

    void* mapped = nullptr;
    if (m_impl->skinnedPositions.deviceAddress && m_impl->skinnedTable.deviceAddress) {
        mapped = device.mapBuffer(m_impl->skinnedTable);
    }
    if (!mapped) {
        device.destroyBuffer(m_impl->skinnedPositions);
        device.destroyBuffer(m_impl->skinnedTable);
        return;
    }

    std::memset(mapped, 0, static_cast<size_t>(table.size));
    auto* entries = static_cast<SkinnedPositionEntry*>(mapped);
    uint64_t offset = 0;
    for (const auto& copy : copies) {
        entries[copy.blasIndex] = {m_impl->skinnedPositions.deviceAddress + offset,
                                  copy.vertexCount, copy.triangleCount};
        offset += copy.stride();
    }
    device.unmapBuffer(m_impl->skinnedTable);
    m_impl->skinnedCopies = std::move(copies);
    m_impl->skinnedTableCount = count;
}

uint64_t VulkanMotionHistory::prepareDispatch(VulkanDevice& device, const float camera[4][4],
                                              uint64_t curInstances, uint64_t prevInstances,
                                              uint32_t instanceCount, bool objectMotion,
                                              const std::vector<AccelStructHandle>& blases) {
    std::memcpy(m_impl->pendingCamera, camera, sizeof(m_impl->pendingCamera));
    m_impl->skinnedRecorded = false;
    m_impl->skinnedPreparedValid = false;
    m_impl->dispatchPrepared = false;
    if (!m_enabled || !m_impl->params.buffer) return 0;
    ensureSkinnedPositions(device, blases);

    MotionParamsGPU rec{};
    std::memcpy(rec.prevOrigin, m_impl->prevCamera[0], sizeof(rec.prevOrigin));
    std::memcpy(rec.prevLowerLeft, m_impl->prevCamera[1], sizeof(rec.prevLowerLeft));
    std::memcpy(rec.prevHorizontal, m_impl->prevCamera[2], sizeof(rec.prevHorizontal));
    std::memcpy(rec.prevVertical, m_impl->prevCamera[3], sizeof(rec.prevVertical));

    // Halton(2,3) over 8 phases, centred on the pixel; 0 in random-AA mode.
    if (m_impl->externalJitter) {
        m_jitter[0] = m_impl->externalOffset[0];
        m_jitter[1] = m_impl->externalOffset[1];
    } else if (m_halton) {
        const uint32_t k = static_cast<uint32_t>(m_impl->dispatch % 8u) + 1u;
        m_jitter[0] = halton(k, 2) - 0.5f;
        m_jitter[1] = halton(k, 3) - 0.5f;
    } else {
        m_jitter[0] = m_jitter[1] = 0.0f;
    }
    rec.jitter[0] = m_jitter[0];
    rec.jitter[1] = m_jitter[1];

    const bool objects = objectMotion && curInstances != 0 && prevInstances != 0 && instanceCount > 0;
    rec.instAddr[0] = static_cast<uint32_t>(curInstances & 0xffffffffull);
    rec.instAddr[1] = static_cast<uint32_t>(curInstances >> 32);
    rec.instAddr[2] = static_cast<uint32_t>(prevInstances & 0xffffffffull);
    rec.instAddr[3] = static_cast<uint32_t>(prevInstances >> 32);
    rec.info[0] = objects ? instanceCount : 0u;
    uint32_t flags = 0;
    if (m_impl->historyValid) flags |= kMotionHistoryValid;
    if (objects) flags |= kMotionObjects;
    if (m_halton || m_impl->externalJitter) {
        flags |= kMotionHalton;
    }
    if (m_impl->prevCameraValid) flags |= kMotionPrevCamera;
    rec.info[1] = flags;
    rec.info[2] = static_cast<uint32_t>(m_impl->dispatch);
    const uint64_t skinnedTable = m_impl->skinnedTable.deviceAddress;
    rec.skinInfo[0] = static_cast<uint32_t>(skinnedTable);
    rec.skinInfo[1] = static_cast<uint32_t>(skinnedTable >> 32);
    rec.skinInfo[2] = m_impl->skinnedTableCount;
    rec.skinInfo[3] = m_impl->skinnedSeeded && m_impl->historyValid ? 1u : 0u;

    const uint32_t slot = static_cast<uint32_t>(m_impl->dispatch % kParamSlots);
    const size_t offset = size_t(slot) * sizeof(MotionParamsGPU);
    if (void* mapped = device.mapBuffer(m_impl->params)) {
        std::memcpy(static_cast<char*>(mapped) + offset, &rec, sizeof(rec));
        device.unmapBuffer(m_impl->params);
    } else {
        return 0;
    }
    if (objects) ++m_counters.object_motion_dispatches;
    m_impl->skinnedPreparedValid = rec.skinInfo[3] != 0;
    m_impl->dispatchPrepared = true;
    return m_impl->params.deviceAddress + offset;
}

void VulkanMotionHistory::recordSkinnedPositions(VkCommandBuffer cmd) {
    if (!m_impl->dispatchPrepared || m_impl->skinnedCopies.empty()) {
        return;
    }

    VkMemoryBarrier copyBarrier{};
    copyBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copyBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    copyBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &copyBarrier, 0, nullptr, 0, nullptr);

    VkBufferCopy region{};
    for (const auto& copy : m_impl->skinnedCopies) {
        region.size = copy.size();
        vkCmdCopyBuffer(cmd, copy.source, m_impl->skinnedPositions.buffer, 1, &region);
        region.dstOffset += copy.stride();
    }

    VkBufferMemoryBarrier rayBarrier{};
    rayBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    rayBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    rayBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    rayBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    rayBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    rayBarrier.buffer = m_impl->skinnedPositions.buffer;
    rayBarrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        0, 0, nullptr, 1, &rayBarrier, 0, nullptr);
    m_impl->skinnedRecorded = true;
}

void VulkanMotionHistory::advance() {
    std::memcpy(m_impl->prevCamera, m_impl->pendingCamera, sizeof(m_impl->prevCamera));
    m_impl->prevCameraValid = true;
    m_impl->historyValid = m_impl->dispatchPrepared && m_impl->motion.image;
    if (m_impl->historyValid) {
        m_impl->readIndex ^= 1u;
    }
    m_impl->skinnedSeeded = m_impl->skinnedRecorded;
    if (m_impl->skinnedPreparedValid && m_impl->skinnedRecorded) {
        ++m_counters.skinned_motion_dispatches;
    }
    ++m_impl->dispatch;
    ++m_counters.dispatches;
}

uint32_t VulkanMotionHistory::writeIndex() const { return m_impl->readIndex ^ 1u; }

void VulkanMotionHistory::cameraFootprint(float out[4]) const {
    const float (*cam)[4] = m_impl->pendingCamera;   // origin, lowerLeft, horizontal, vertical
    out[0] = cam[0][0];
    out[1] = cam[0][1];
    out[2] = cam[0][2];
    // Image-plane centre distance and vertical extent give the pixel pitch at
    // that distance; divided by the distance it is per unit of depth.
    float centre[3], dist2 = 0.0f, vlen2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        centre[i] = cam[1][i] + 0.5f * cam[2][i] + 0.5f * cam[3][i] - cam[0][i];
        dist2 += centre[i] * centre[i];
        vlen2 += cam[3][i] * cam[3][i];
    }
    const float dist = std::sqrt(dist2);
    const uint32_t height = m_impl->activeHeight ? m_impl->activeHeight : m_impl->height;
    out[3] = (dist > 0.0f && height > 0)
        ? std::sqrt(vlen2) / (dist * static_cast<float>(height)) : 0.0f;
}
void VulkanMotionHistory::setActiveExtent(uint32_t width, uint32_t height) {
    m_impl->activeWidth = width;
    m_impl->activeHeight = height;
}
void VulkanMotionHistory::setExternalJitter(bool enabled, const float jitter[2]) {
    m_impl->externalJitter = enabled;
    if (enabled) {
        m_impl->externalOffset[0] = jitter[0];
        m_impl->externalOffset[1] = jitter[1];
    }
}
void VulkanMotionHistory::cameraVectors(float out[4][4]) const {
    std::memcpy(out, m_impl->pendingCamera, sizeof(m_impl->pendingCamera));
}
bool VulkanMotionHistory::hasHistory() const { return m_impl->historyValid; }
const ImageHandle* VulkanMotionHistory::motionImage() const { return &m_impl->motion; }
const ImageHandle* VulkanMotionHistory::historySlot(uint32_t index) const { return &m_impl->history[index & 1u]; }
uint32_t VulkanMotionHistory::width() const { return m_impl->width; }
uint32_t VulkanMotionHistory::height() const { return m_impl->height; }

} // namespace VulkanRT
