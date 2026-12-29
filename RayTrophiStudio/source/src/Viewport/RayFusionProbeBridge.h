#pragma once

#include "RayFusion/ProbeField.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace Backend {
class RayFusionBounceResources;

// A bounce light that went on, off or clearly changed strength and stayed there.
struct BounceLightChange {
    float position[3];
    float delta; // change of luminance * intensity
};
// Changes since the last call; found by prepareRayFusionBounce().
std::vector<BounceLightChange> takeBounceLightChanges(RayFusionBounceResources& bounce);

namespace ProbeTraceBridge {

struct AsyncBatchResult {
    std::vector<RayFusion::Ticket> tickets;
    std::vector<RayFusion::ProbeTexel> texels;
    bool ready = false;
    bool hadWork = false;
};

// Registers the live probe field buffers (texels + gridParams) owned by a
// VulkanBackendAdapter so RayFusionProbeTrace can bind them for multi-bounce
// feedback without changing VulkanBackend.h.
void setLiveFieldBuffers(const void* owner, VkBuffer texels, VkBuffer gridParams);
void clearLiveFieldBuffers(const void* owner);
void getLiveFieldBuffers(const void* owner, VkBuffer& outTexels, VkBuffer& outGridParams);

// Scoped async submit handshake between MaterialPreviewProbeField.cpp and
// VulkanBackendAdapter::traceRayFusionProbes() in RayFusionProbeTrace.cpp.
void beginAsyncSubmit(const void* owner, std::vector<RayFusion::Ticket> tickets);
void endAsyncSubmit(const void* owner);

// Non-blocking completion check, in-flight query, and stale-batch discard.
bool pollAsyncResult(const void* owner, AsyncBatchResult& out);
bool hasAsyncInFlight(const void* owner);
uint32_t asyncInFlightCount(const void* owner);
void discardAsyncInFlight(const void* owner);

} // namespace ProbeTraceBridge
} // namespace Backend
