#pragma once

// Body proxy capsules (Input/BodyProxy.h) as ANALYTIC shadow occluders in the RayFusion
// raster (material_preview_frag.frag, evaluatePreviewShadow). The camera card that shows a
// tracked person is an unlit overlay with no geometry, so without these the person casts
// no shadow. Works the same with the RT shadow mask (Windows) and the shadow atlas
// (Android): the test multiplies the visibility those produce.
//
// Data lives in the scene globals SSBO (binding 6) right after its 144-byte header block:
//   uvec4 bodyCapsuleMeta    x = capsule count
//   vec4  bodyCapsules[2*N]  (a.xyz, radius), (b.xyz, 0)
// It is written with vkCmdUpdateBuffer inside the frame's command buffer, never through
// the mapped pointer: the mapped header is only rewritten after a full in-flight drain,
// and capsules move every frame.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <vector>

class Light;

namespace RayFusion {

inline constexpr std::uint32_t kPreviewSceneGlobalsBytes = 144u; // SceneGlobals ABI
inline constexpr std::uint32_t kBodyCapsuleShadowMax = 64u;
inline constexpr std::uint32_t kBodyCapsuleShadowBytes = 16u + kBodyCapsuleShadowMax * 32u;
// Light influence block (LightInfluence.h), right after the capsule block:
//   uvec4 lightRelevance   x = live mask (material_preview_frag atomicOr: bit i =
//                          a visible fragment received light i this frame),
//                          y/z = per frame-ring-slot readback copies, w = 0
//   vec4  lightInfluence[3 * kPreviewLightInfluenceMax]  LightInfluence::GpuEntry
// Written / reset / copied with transfer commands inside the frame's command
// buffer (recordPreviewLightInfluence); the host only READS the slot copy, after
// that slot's previous submission has completed.
inline constexpr std::uint32_t kPreviewLightInfluenceMax = 32u; // == kMaterialPreviewMaxSceneLights
inline constexpr std::uint32_t kPreviewLightInfluenceOffset =
    kPreviewSceneGlobalsBytes + kBodyCapsuleShadowBytes;
inline constexpr std::uint32_t kPreviewLightInfluenceBytes =
    16u + kPreviewLightInfluenceMax * 48u;
// Clustered light mask, after the influence block (sceneFlags bit10 = 1024):
//   vec4  clusterViewProj[4]   unjittered viewProj ROWS (clip = row_i . (P,1))
//   uvec4 clusterGrid          x, y, z cluster counts, w = mask of lights every cluster gets
//   vec4  clusterDepth         x = near w, y = slices / log2(far / near)
//   uint  clusterMasks[X*Y*Z]  bit i: light i's influence box overlaps the cluster
// Clusters are screen tiles x log-spaced clip-w slices. The fragment shader
// projects its world position with the same rows, so CPU binning and GPU
// lookup agree without any viewport / Y-flip convention.
inline constexpr std::uint32_t kPreviewLightClusterX = 16u;
inline constexpr std::uint32_t kPreviewLightClusterY = 9u;
inline constexpr std::uint32_t kPreviewLightClusterZ = 32u;
inline constexpr std::uint32_t kPreviewLightClusterCount =
    kPreviewLightClusterX * kPreviewLightClusterY * kPreviewLightClusterZ;
inline constexpr std::uint32_t kPreviewLightClusterOffset =
    kPreviewLightInfluenceOffset + kPreviewLightInfluenceBytes;
inline constexpr std::uint32_t kPreviewLightClusterHeaderBytes = 96u;
inline constexpr std::uint32_t kPreviewLightClusterBytes =
    kPreviewLightClusterHeaderBytes + 4u * kPreviewLightClusterCount;
inline constexpr float kPreviewLightClusterNear = 0.1f;
inline constexpr float kPreviewLightClusterFar = 2000.0f;
static_assert(kPreviewLightClusterOffset % 16u == 0u, "std430 vec4 alignment");
inline constexpr std::uint32_t kPreviewSceneGlobalsBufferBytes =
    kPreviewSceneGlobalsBytes + kBodyCapsuleShadowBytes + kPreviewLightInfluenceBytes +
    kPreviewLightClusterBytes;
static_assert(kPreviewLightInfluenceOffset % 16u == 0u, "std430 uvec4 alignment");

// Records the capsule upload (outside a render pass). `buffer` is the scene globals SSBO,
// created with TRANSFER_DST and kPreviewSceneGlobalsBufferBytes. Skips the upload while
// nothing is tracked and the GPU copy already says zero.
void recordBodyCapsuleShadows(VkCommandBuffer cmd, VkBuffer buffer);
// Capsules written by the last record (for IPC status / tests).
std::uint32_t bodyCapsuleShadowCount();

// ── Light influence + visible-relevance mask ────────────────────────────────
// Records, before the frame's render passes: (1) copy of the live relevance
// mask into this slot's readback word, (2) reset of the live mask, (3) upload
// of the influence entries of the uploaded (visible, first 32) lights. Reads
// this slot's readback word from `mapped` first (the frame ring guarantees the
// slot's previous submission completed before it is recorded again), so the
// mask is ~2 frames old. `slot` is the frame-ring slot (0/1).
// `viewProjRows` (16 floats, row-major, UNJITTERED) bins the lights into the
// clustered mask; null uploads a header whose global mask passes every light.
void recordPreviewLightInfluence(VkCommandBuffer cmd, VkBuffer buffer, const void* mapped,
                                 std::uint32_t slot,
                                 const std::vector<std::shared_ptr<Light>>& lights,
                                 const float* viewProjRows);

// Cluster statistics of the last upload (IPC / tests).
struct PreviewLightClusterStats {
    bool uploaded = false;          // block written at least once
    std::uint64_t uploads = 0;      // uploads (skipped when the masks did not change)
    std::uint32_t globalMask = 0;   // lights in every cluster (unbounded / directional)
    std::uint32_t boundedLights = 0;
    std::uint32_t occupiedClusters = 0;    // clusters with any bounded light
    std::uint32_t maxLightsPerCluster = 0; // bounded lights only
    double meanLightsPerOccupied = 0.0;
};
PreviewLightClusterStats previewLightClusterStats();

struct PreviewLightRelevance {
    bool known = false;            // false: every light counts as relevant
    std::uint32_t lastMask = 0;    // newest completed readback
    std::uint32_t lightCount = 0;  // uploaded lights the mask covers
    std::uint64_t readbacks = 0;   // completed readbacks since the light set changed
    std::uint32_t relevantMask = 0; // with hysteresis (what the shadow pass uses)
};
PreviewLightRelevance previewLightRelevance();
// Hysteresis-filtered: relevant if a visible fragment received the light in any
// of the last kPreviewLightRelevanceHoldReadbacks readbacks. Always true while
// unknown (no readback yet, light set changed, path that records no mask).
inline constexpr std::uint32_t kPreviewLightRelevanceHoldReadbacks = 12u;
bool previewLightRelevant(std::uint32_t gpuLightIndex);

} // namespace RayFusion
