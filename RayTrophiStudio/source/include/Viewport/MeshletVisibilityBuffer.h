#pragma once

// ===========================================================================
// MeshletVisibilityBuffer: 64-bit (meshletId, triId) Visibility Buffer +
// single-pass zero-overdraw screen-space resolve
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 4B).
//
// Portable across Vulkan 1.2 (PC) and Vulkan 1.1 (Android): uses hardware
// depth-tested VK_FORMAT_R32G32_UINT without requiring 64-bit image atomics
// or shaderDrawParameters.
// ===========================================================================

#include <cstdint>
#include <memory>
#include <string>

namespace VulkanRT {
class VulkanDevice;
}

namespace Backend {

class MeshletMegaBuffer;

enum class VisBufferMode : uint32_t {
    Off       = 0u,
    Shaded    = 1u,
    Meshlets  = 2u,
    Triangles = 3u,
    Lod       = 4u
};

struct VisBufferStats {
    bool        ready         = false;
    bool        active        = false;
    std::string mode          = "off";
    uint32_t    width         = 0u;
    uint32_t    height        = 0u;
    uint32_t    pixels_shaded = 0u;
    uint32_t    lod0_pixels   = 0u;
    uint32_t    lod1_pixels   = 0u;
    float       coverage_pct  = 0.0f;
};

class MeshletVisibilityBuffer final {
public:
    MeshletVisibilityBuffer();
    ~MeshletVisibilityBuffer();
    MeshletVisibilityBuffer(const MeshletVisibilityBuffer&) = delete;
    MeshletVisibilityBuffer& operator=(const MeshletVisibilityBuffer&) = delete;

    void setMode(VisBufferMode mode);
    VisBufferMode mode() const;
    bool isEnabled() const;

    bool ensure(VulkanRT::VulkanDevice& device,
                const std::string& shaderDir,
                uint32_t width,
                uint32_t height,
                uint32_t depthVkFormat,
                void* depthImageView);

    // Records the R32G32_UINT visibility pass (depth-tested against depthImage)
    // followed by the screen-space zero-overdraw resolve pass into hdrColorImage.
    // Expects hdrColorImage in SHADER_READ_ONLY_OPTIMAL and restores it to
    // SHADER_READ_ONLY_OPTIMAL; depthImage in DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
    void recordPass(void* commandBuffer,
                    MeshletMegaBuffer& megaBuffer,
                    void* hdrColorImage,
                    void* hdrColorImageView,
                    const float viewProj16[16],
                    const float cameraPos3[3]);

    void noteInactive();
    VisBufferStats stats() const;
    void destroy();

    static VisBufferMode parseMode(const std::string& name, bool* ok = nullptr);
    static std::string modeName(VisBufferMode mode);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Backend
