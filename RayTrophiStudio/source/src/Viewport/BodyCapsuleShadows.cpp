#include "Viewport/BodyCapsuleShadows.h"

#include "Input/BodyProxy.h"
#include "Light.h"
#include "LightInfluence.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>

namespace RayFusion {
namespace {

struct CapsuleBlock {
    std::uint32_t meta[4];
    float capsules[kBodyCapsuleShadowMax * 2][4];
};
static_assert(sizeof(CapsuleBlock) == kBodyCapsuleShadowBytes, "capsule shadow GLSL ABI");

std::uint32_t g_last_count = 0;
VkBuffer g_last_buffer = VK_NULL_HANDLE;

} // namespace

std::uint32_t bodyCapsuleShadowCount() {
    return g_last_count;
}

void recordBodyCapsuleShadows(VkCommandBuffer cmd, VkBuffer buffer) {
    if (!cmd || !buffer) {
        return;
    }
    auto &rig = Input::bodyProxies();
    rig.refresh(Input::bodyPoses());
    CapsuleBlock block{};
    std::uint32_t count = 0;
    for (const auto &entry : rig.persons()) {
        for (const auto &capsule : entry.second.bones) {
            if (!capsule.active || count >= kBodyCapsuleShadowMax) {
                continue;
            }
            float *a = block.capsules[2 * count];
            float *b = block.capsules[2 * count + 1];
            a[0] = capsule.a.x; a[1] = capsule.a.y; a[2] = capsule.a.z; a[3] = capsule.radius;
            b[0] = capsule.b.x; b[1] = capsule.b.y; b[2] = capsule.b.z; b[3] = 0.0f;
            ++count;
        }
    }
    // A recreated buffer starts zeroed (memset at creation), so "zero again" needs no write.
    if (count == 0 && (g_last_count == 0 || buffer != g_last_buffer)) {
        g_last_count = 0;
        g_last_buffer = buffer;
        return;
    }
    block.meta[0] = count;
    const VkDeviceSize bytes = 16u + static_cast<VkDeviceSize>(count) * 32u;

    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = kPreviewSceneGlobalsBytes;
    barrier.size = bytes;
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    vkCmdUpdateBuffer(cmd, buffer, kPreviewSceneGlobalsBytes, bytes, &block);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0,
                         nullptr);
    g_last_count = count;
    g_last_buffer = buffer;
}

// ── Light influence + visible-relevance mask ────────────────────────────────
namespace {

struct InfluenceBlock {
    std::uint32_t relevance[4]; // live, readback slot 0, readback slot 1, 0
    LightInfluence::GpuEntry entries[kPreviewLightInfluenceMax];
};
static_assert(sizeof(InfluenceBlock) == kPreviewLightInfluenceBytes, "light influence GLSL ABI");

struct RelevanceState {
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint64_t lightSetHash = 0;
    std::uint32_t lightCount = 0;
    // True once the live mask has been reset under the CURRENT light set.
    bool liveResetUnderSet = false;
    // Per slot: the copy last recorded into this slot's readback word read a
    // live mask that was reset under the current set (i.e. it is one frame of
    // fragments with the current indices) -> its readback may be trusted.
    std::array<bool, 2> slotClean{};
    std::uint64_t readbacks = 0;
    std::uint32_t lastMask = 0;
    std::array<std::uint32_t, kPreviewLightInfluenceMax> idle{};
    std::uint32_t relevantMask = 0xFFFFFFFFu;
};
RelevanceState g_relevance;

std::uint64_t hashMix(std::uint64_t seed, const void *data, std::size_t size) {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < size; ++i) {
        seed = (seed ^ bytes[i]) * 1099511628211ull;
    }
    return seed;
}

struct ClusterHeader {
    float viewProj[16];  // rows
    std::uint32_t grid[4]; // x, y, z, global mask
    float depth[4];        // near, slice scale, 0, 0
};
static_assert(sizeof(ClusterHeader) == kPreviewLightClusterHeaderBytes, "cluster GLSL ABI");

struct ClusterState {
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint64_t lastHash = 0;
    bool written = false;
    PreviewLightClusterStats stats;
    std::vector<std::uint32_t> masks; // reused
};
ClusterState g_cluster;

float clusterSliceScale() {
    return static_cast<float>(kPreviewLightClusterZ) /
           std::log2(kPreviewLightClusterFar / kPreviewLightClusterNear);
}

// Same formula as previewClusterIndex() in material_preview_frag.frag.
std::uint32_t clusterSlice(float w) {
    const float s = std::log2((std::max)(w, kPreviewLightClusterNear) / kPreviewLightClusterNear) *
                    clusterSliceScale();
    return static_cast<std::uint32_t>(
        std::clamp(s, 0.0f, static_cast<float>(kPreviewLightClusterZ - 1u)));
}

std::uint32_t clusterTile(float ndc, std::uint32_t count) {
    const float t = (ndc * 0.5f + 0.5f) * static_cast<float>(count);
    return static_cast<std::uint32_t>(std::clamp(t, 0.0f, static_cast<float>(count - 1u)));
}

// Bins one bounded light into the masks. Conservative: the light's world AABB
// is projected through the 8 corners. clip.w is linear in P, so its range over
// the box is the corner range; when every corner is in front of the camera the
// box's projection lies inside the corners' projected rectangle. A box reaching
// behind the near plane covers the whole screen for its depth range. Returns
// false when the box lies entirely behind the camera or is empty.
bool binLight(const AABB &box, const float *m, std::uint32_t bit, std::uint32_t *masks) {
    if (!(box.max.x >= box.min.x && box.max.y >= box.min.y && box.max.z >= box.min.z))
        return false;
    float wMin = 1e30f, wMax = -1e30f;
    float xMin = 1e30f, xMax = -1e30f, yMin = 1e30f, yMax = -1e30f;
    bool crossesNear = false;
    for (int c = 0; c < 8; ++c) {
        const float px = (c & 1) ? box.max.x : box.min.x;
        const float py = (c & 2) ? box.max.y : box.min.y;
        const float pz = (c & 4) ? box.max.z : box.min.z;
        const float cx = m[0] * px + m[1] * py + m[2] * pz + m[3];
        const float cy = m[4] * px + m[5] * py + m[6] * pz + m[7];
        const float cw = m[12] * px + m[13] * py + m[14] * pz + m[15];
        wMin = (std::min)(wMin, cw);
        wMax = (std::max)(wMax, cw);
        if (cw <= kPreviewLightClusterNear * 0.5f) {
            crossesNear = true;
            continue;
        }
        const float inv = 1.0f / cw;
        xMin = (std::min)(xMin, cx * inv);
        xMax = (std::max)(xMax, cx * inv);
        yMin = (std::min)(yMin, cy * inv);
        yMax = (std::max)(yMax, cy * inv);
    }
    if (wMax <= 0.0f) return false; // entirely behind the camera
    if (crossesNear) {
        xMin = yMin = -1.0f;
        xMax = yMax = 1.0f;
    }
    if (xMax < -1.0f || xMin > 1.0f || yMax < -1.0f || yMin > 1.0f) return false;
    const std::uint32_t x0 = clusterTile(xMin, kPreviewLightClusterX);
    const std::uint32_t x1 = clusterTile(xMax, kPreviewLightClusterX);
    const std::uint32_t y0 = clusterTile(yMin, kPreviewLightClusterY);
    const std::uint32_t y1 = clusterTile(yMax, kPreviewLightClusterY);
    const std::uint32_t z0 = clusterSlice(wMin);
    const std::uint32_t z1 = clusterSlice(wMax);
    for (std::uint32_t z = z0; z <= z1; ++z)
        for (std::uint32_t y = y0; y <= y1; ++y) {
            std::uint32_t *row = masks + (z * kPreviewLightClusterY + y) * kPreviewLightClusterX;
            for (std::uint32_t x = x0; x <= x1; ++x) row[x] |= bit;
        }
    return true;
}

void recordLightClusters(VkCommandBuffer cmd, VkBuffer buffer,
                         const std::vector<std::shared_ptr<Light>> &lights,
                         const float *viewProjRows) {
    ClusterState &cs = g_cluster;
    if (cs.buffer != buffer) {
        cs = ClusterState{};
        cs.buffer = buffer;
    }
    cs.masks.assign(kPreviewLightClusterCount, 0u);

    ClusterHeader header{};
    header.grid[0] = kPreviewLightClusterX;
    header.grid[1] = kPreviewLightClusterY;
    header.grid[2] = kPreviewLightClusterZ;
    header.depth[0] = kPreviewLightClusterNear;
    header.depth[1] = clusterSliceScale();

    PreviewLightClusterStats stats;
    std::uint32_t globalMask = 0;
    if (!viewProjRows) {
        globalMask = 0xFFFFFFFFu;
    } else {
        std::memcpy(header.viewProj, viewProjRows, sizeof(header.viewProj));
        std::uint32_t gpu = 0;
        for (const auto &light : lights) {
            if (!light || !light->visible) continue;
            if (gpu >= kPreviewLightInfluenceMax) break;
            const std::uint32_t bit = 1u << gpu;
            ++gpu;
            const LightInfluence::Bound b = LightInfluence::bound(*light);
            if (!b.bounded) {
                globalMask |= bit;
                continue;
            }
            ++stats.boundedLights;
            // Margin: the shader's box test keeps 0.02 m outside the box, and
            // it absorbs float rounding at a tile edge.
            AABB box = LightInfluence::worldBox(b);
            box.min = box.min - Vec3(0.05f);
            box.max = box.max + Vec3(0.05f);
            binLight(box, viewProjRows, bit, cs.masks.data());
        }
    }
    header.grid[3] = globalMask;

    std::uint64_t total = 0;
    for (std::uint32_t mask : cs.masks) {
        if (!mask) continue;
        ++stats.occupiedClusters;
        const std::uint32_t n = static_cast<std::uint32_t>(std::popcount(mask));
        total += n;
        stats.maxLightsPerCluster = (std::max)(stats.maxLightsPerCluster, n);
    }
    stats.meanLightsPerOccupied =
        stats.occupiedClusters ? static_cast<double>(total) / stats.occupiedClusters : 0.0;
    stats.globalMask = globalMask;

    // A still camera with still lights produces identical masks: skip the
    // ~18 KB inline update. The header carries the matrix, so the hash covers it.
    std::uint64_t h = hashMix(1469598103934665603ull, &header, sizeof(header));
    h = hashMix(h, cs.masks.data(), cs.masks.size() * sizeof(std::uint32_t));
    stats.uploads = cs.stats.uploads;
    stats.uploaded = cs.written;
    if (cs.written && h == cs.lastHash) {
        cs.stats = stats;
        return;
    }

    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = kPreviewLightClusterOffset;
    barrier.size = kPreviewLightClusterBytes;
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    vkCmdUpdateBuffer(cmd, buffer, kPreviewLightClusterOffset, sizeof(header), &header);
    // vkCmdUpdateBuffer is limited to 65536 bytes per call; the masks are 18 KB.
    static_assert(4u * kPreviewLightClusterCount <= 65536u, "split the cluster upload");
    vkCmdUpdateBuffer(cmd, buffer, kPreviewLightClusterOffset + kPreviewLightClusterHeaderBytes,
                      4u * kPreviewLightClusterCount, cs.masks.data());
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0,
                         nullptr);
    cs.lastHash = h;
    cs.written = true;
    stats.uploaded = true;
    stats.uploads = cs.stats.uploads + 1;
    cs.stats = stats;
}

} // namespace

void recordPreviewLightInfluence(VkCommandBuffer cmd, VkBuffer buffer, const void *mapped,
                                 std::uint32_t slot,
                                 const std::vector<std::shared_ptr<Light>> &lights,
                                 const float *viewProjRows) {
    if (!cmd || !buffer) {
        return;
    }
    slot &= 1u;

    // Same filter and order as VulkanBackendAdapter::setLights (visible only),
    // capped at the preview light limit: entry i == sceneLights[i].
    InfluenceBlock block{};
    std::uint32_t count = 0;
    std::uint64_t setHash = 1469598103934665603ull;
    for (const auto &light : lights) {
        if (!light || !light->visible) continue;
        if (count >= kPreviewLightInfluenceMax) break;
        block.entries[count] = LightInfluence::pack(*light);
        const Light *identity = light.get();
        setHash = hashMix(setHash, &identity, sizeof(identity));
        ++count;
    }
    setHash = hashMix(setHash, &count, sizeof(count));

    RelevanceState &st = g_relevance;
    if (st.buffer != buffer || st.lightSetHash != setHash) {
        // Indices changed meaning (or a new buffer, zeroed at creation):
        // forget everything and treat every light as relevant until real
        // readbacks under the new set arrive.
        st = RelevanceState{};
        st.buffer = buffer;
        st.lightSetHash = setHash;
        st.lightCount = count;
    }

    // 1) Host read of this slot's readback word. The frame ring waited for this
    //    slot's previous submission before handing it out again, so the copy
    //    recorded there has completed.
    if (mapped && st.slotClean[slot]) {
        const auto *base = static_cast<const unsigned char *>(mapped) + kPreviewLightInfluenceOffset;
        std::uint32_t mask = 0;
        std::memcpy(&mask, base + 4u * (1u + slot), sizeof(mask));
        st.lastMask = mask;
        ++st.readbacks;
        std::uint32_t relevant = 0;
        for (std::uint32_t i = 0; i < kPreviewLightInfluenceMax; ++i) {
            if (mask & (1u << i)) {
                st.idle[i] = 0;
            } else if (st.idle[i] < 0xFFFFu) {
                ++st.idle[i];
            }
            if (st.idle[i] < kPreviewLightRelevanceHoldReadbacks) relevant |= (1u << i);
        }
        st.relevantMask = relevant;
    }

    // 2) GPU: live mask (written by earlier frames' fragments) -> slot word,
    //    then reset the live mask, then upload the entries.
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = kPreviewLightInfluenceOffset;
    barrier.size = kPreviewLightInfluenceBytes;
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_HOST_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);

    VkBufferCopy copy{};
    copy.srcOffset = kPreviewLightInfluenceOffset;
    copy.dstOffset = kPreviewLightInfluenceOffset + 4u * (1u + slot);
    copy.size = 4u;
    vkCmdCopyBuffer(cmd, buffer, buffer, 1, &copy);
    // The live word holds exactly the fragments recorded since the previous
    // frame's reset. Right after a light-set change that reset has not happened
    // under the new indices yet, so this copy is not trusted.
    st.slotClean[slot] = st.liveResetUnderSet;

    VkBufferMemoryBarrier copyDone = barrier;
    copyDone.offset = kPreviewLightInfluenceOffset;
    copyDone.size = 16u;
    copyDone.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    copyDone.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 1, &copyDone, 0, nullptr);
    vkCmdFillBuffer(cmd, buffer, kPreviewLightInfluenceOffset, 4u, 0u);
    vkCmdUpdateBuffer(cmd, buffer, kPreviewLightInfluenceOffset + 16u,
                      sizeof(block.entries), block.entries);

    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                         nullptr, 1, &barrier, 0, nullptr);

    st.liveResetUnderSet = true;
    st.lightCount = count;

    recordLightClusters(cmd, buffer, lights, viewProjRows);
}

PreviewLightClusterStats previewLightClusterStats() { return g_cluster.stats; }

PreviewLightRelevance previewLightRelevance() {
    PreviewLightRelevance r;
    r.known = g_relevance.readbacks > 0;
    r.lastMask = g_relevance.lastMask;
    r.lightCount = g_relevance.lightCount;
    r.readbacks = g_relevance.readbacks;
    r.relevantMask = r.known ? g_relevance.relevantMask : 0xFFFFFFFFu;
    return r;
}

bool previewLightRelevant(std::uint32_t gpuLightIndex) {
    if (gpuLightIndex >= kPreviewLightInfluenceMax) return true;
    if (g_relevance.readbacks == 0) return true;
    return (g_relevance.relevantMask & (1u << gpuLightIndex)) != 0u;
}

} // namespace RayFusion
