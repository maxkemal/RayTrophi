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

namespace RayFusion {

inline constexpr std::uint32_t kPreviewSceneGlobalsBytes = 144u; // SceneGlobals ABI
inline constexpr std::uint32_t kBodyCapsuleShadowMax = 64u;
inline constexpr std::uint32_t kBodyCapsuleShadowBytes = 16u + kBodyCapsuleShadowMax * 32u;
inline constexpr std::uint32_t kPreviewSceneGlobalsBufferBytes =
    kPreviewSceneGlobalsBytes + kBodyCapsuleShadowBytes;

// Records the capsule upload (outside a render pass). `buffer` is the scene globals SSBO,
// created with TRANSFER_DST and kPreviewSceneGlobalsBufferBytes. Skips the upload while
// nothing is tracked and the GPU copy already says zero.
void recordBodyCapsuleShadows(VkCommandBuffer cmd, VkBuffer buffer);
// Capsules written by the last record (for IPC status / tests).
std::uint32_t bodyCapsuleShadowCount();

} // namespace RayFusion
