#pragma once

// ===========================================================================
// Hierarchical-Z (Hi-Z) conservative depth pyramid for GPU occlusion culling
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 1 / N1).
//
// Built from the previous frame's D32_SFLOAT viewport depth buffer using
// MAX reduction (Standard-Z: 0 = near, 1 = far). Sampled by raster_cull.comp
// to reject instances whose conservative projected bounding box lies strictly
// behind existing opaque geometry.
// ===========================================================================

#include <cstdint>
#include <memory>
#include <string>

namespace VulkanRT {
class VulkanDevice;
}

namespace Backend {

class RasterHiZPyramid final {
public:
    RasterHiZPyramid();
    ~RasterHiZPyramid();
    RasterHiZPyramid(const RasterHiZPyramid&) = delete;
    RasterHiZPyramid& operator=(const RasterHiZPyramid&) = delete;

    // Allocates pipeline and power-of-2 R32_SFLOAT mip chain matching srcWidth x srcHeight.
    bool ensure(VulkanRT::VulkanDevice& device,
                const std::string& shaderDir,
                uint32_t srcWidth,
                uint32_t srcHeight);

    // Builds all mips from `depthImage` (expected in DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    // restored to DEPTH_STENCIL_ATTACHMENT_OPTIMAL before returning).
    void recordBuild(void* commandBuffer,
                     void* depthImage,
                     void* depthImageView,
                     uint32_t srcWidth,
                     uint32_t srcHeight);

    // Invalidates the cached pyramid (e.g. on resize, teleport, or scene change).
    void invalidate();

    bool isReady() const;
    bool isValid() const;

    void* imageView() const;   // Full mip-chain VkImageView (SHADER_READ_ONLY_OPTIMAL)
    void* sampler() const;     // Nearest clamp-to-edge VkSampler
    uint32_t mip0Width() const;
    uint32_t mip0Height() const;
    uint32_t mipLevels() const;

    void destroy();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Backend
