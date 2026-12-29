#pragma once

#include <cstdint>
#include <memory>
#include <vulkan/vulkan.h>
#include "Backend/RestirGiTypes.h"

namespace VulkanRT {

class VulkanDevice;
struct ImageHandle;
struct BufferHandle;

// ReSTIR GI host controller: owns two 24-byte-per-pixel reservoir buffers,
// temporal and spatial reuse compute pipelines, and GPU timestamp queries.
// Runs before SVGF when enabled; when disabled it allocates nothing and does
// not dispatch so the output remains bit-for-bit identical.
class VulkanRestirGi {
public:
    static constexpr uint32_t kReservoirStrideBytes = 24u;

    VulkanRestirGi();
    ~VulkanRestirGi();

    void configure(const RestirGiSettings& settings);
    bool ensure(VulkanDevice& device,
                const ImageHandle& raw,
                const ImageHandle& albedo,
                const ImageHandle& normal,
                const ImageHandle& position,
                const ImageHandle& motion,
                const ImageHandle& record0,
                const ImageHandle& record1);
    void destroy(VulkanDevice& device);
    void invalidate();
    // A frame that accumulates over a still view traces no candidates; the
    // reservoirs stay valid for the next camera move.
    void hold(uint64_t rtDispatch);
    void setActiveExtent(uint32_t width, uint32_t height);

    bool wantsFrame(bool moving, bool denoiserActive, bool finalRender, bool debug) const;
    void dispatch(VulkanDevice& device,
                  VkCommandBuffer cmd,
                  uint32_t slot,
                  uint64_t epoch,
                  int sample,
                  uint64_t rtDispatch,
                  bool rtHistory,
                  uint32_t rtWriteSlot,
                  const float camera[4]);

    RestirGiStats stats(VulkanDevice& device, bool synchronize);
    const BufferHandle* reservoirBuffer(uint32_t index) const;
    bool isAvailable() const;
    bool hasValidHistory() const;

    // Lightweight singleton-free active instance registry so RtApiRestirGi can
    // read stats without adding extra methods to VulkanBackend.h.
    static void setActiveInstance(VulkanRestirGi* instance, VulkanDevice* device);
    static RestirGiStats queryActiveStats(bool synchronize);
    static bool queryActiveBuffers(VkBuffer& outA, VkBuffer& outB,
                                   bool& outActive, bool& outHistoryValid);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace VulkanRT
