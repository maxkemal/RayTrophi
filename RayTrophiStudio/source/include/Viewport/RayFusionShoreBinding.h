#pragma once

#include <vulkan/vulkan.h>

namespace Backend {

// W4a-3 wet sand: material preview set binding 32 = the water shore field
// (Water::WaterVulkanRenderer::global()). The frame uniform turns the wet
// sand on ONLY when the set holds the live view: the binding is partially
// bound and an unwritten descriptor must never be read.
inline constexpr uint32_t kRayFusionShoreFieldBinding = 32;

// True when `set` needs binding 32 (re)written: a new set, or the water
// renderer's field view appeared / changed since the last write.
bool rayFusionShoreBindingStale(VkDevice device, VkDescriptorSet set, bool newSet);

// Writes binding 32 if the field exists (else leaves it unbound) and records
// what the set now holds. The caller drains in-flight frames first.
void writeRayFusionShoreBinding(VkDevice device, VkDescriptorSet set);

} // namespace Backend
