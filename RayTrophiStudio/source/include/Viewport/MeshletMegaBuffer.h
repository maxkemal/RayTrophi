#pragma once

// ===========================================================================
// MeshletMegaBuffer: Fixed-VRAM unified geometry pool + GPU Meshlet/Cluster
// DAG culling + Multi-Draw Indirect (vkCmdDrawIndexedIndirectCount) engine
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 3B).
//
// DLL-ready PImpl boundary; portable across PC Vulkan 1.2+ (MDI count) and
// Android Vulkan 1.1 (automatic fallback).
// ===========================================================================

#include "Viewport/MeshletBuilder.h"

#include <cstdint>
#include <memory>
#include <string>

namespace VulkanRT {
class VulkanDevice;
}

namespace Backend {

struct MegaBufferStats {
    bool     ready               = false;
    bool     mdi_count_supported = false;
    bool     live_draw_enabled   = false;
    bool     live_draw_active    = false;
    uint32_t pool_budget_mb      = 0;
    float    used_vram_mb        = 0.0f;
    uint32_t resident_meshes     = 0;
    uint32_t resident_meshlets   = 0;
    uint32_t visible_meshlets    = 0;
    uint32_t lod0_drawn          = 0;
    uint32_t lod1_drawn          = 0;
    uint32_t lod_skipped         = 0;
    uint32_t frustum_culled      = 0;
    uint32_t cone_culled         = 0;
    uint32_t hiz_culled          = 0;
    uint32_t legacy_meshes_skipped = 0;
    uint64_t lru_evictions       = 0;
};

struct MegaBufferCullParams {
    float    planes[24]          = {};
    float    cameraPos[3]        = {};
    float    errorThresholdPx    = 1.5f;
    float    lodPixelScale       = 480.0f;
    bool     hiZEnabled          = false;
    float    hiZPrevViewProj[16] = {};
    float    hiZMip0Width        = 0.0f;
    float    hiZMip0Height       = 0.0f;
    float    hiZMaxMip           = 0.0f;
};

class MeshletMegaBuffer final {
public:
    MeshletMegaBuffer();
    ~MeshletMegaBuffer();
    MeshletMegaBuffer(const MeshletMegaBuffer&) = delete;
    MeshletMegaBuffer& operator=(const MeshletMegaBuffer&) = delete;

    // Allocates fixed-budget unified geometry buffers and meshlet_cull.spv pipeline.
    bool ensure(VulkanRT::VulkanDevice& device,
                const std::string& shaderDir,
                uint32_t poolBudgetMb = 128u);

    // Uploads a MeshletBuilder::DagOutput into the unified Mega-Buffer.
    // Performs LRU eviction of oldest resident meshes if the pool is full.
    bool uploadDag(const std::string& meshKey,
                   const MeshletBuilder::DagOutput& dag,
                   const float worldMatrix16[16],
                   uint64_t frameIndex);

    bool hasMesh(const std::string& meshKey) const;
    // Zero means raster-only. The token survives unrelated uploads and
    // changes on replacement even when the same pool offsets are recycled.
    uint64_t pageGeneration(const std::string& rasterKey) const;

    void setLiveDrawEnabled(bool enabled);
    bool isLiveDrawEnabled() const;
    void noteLiveFrameStats(uint32_t legacyMeshesSkipped, bool drewLive);
    void clearResident();

    // Records meshlet_cull.comp to emit DrawIndexedIndirect commands + counters.
    void recordCull(void* commandBuffer,
                    const MegaBufferCullParams& params,
                    void* hiZImageView = nullptr,
                    void* hiZSampler = nullptr);

    // Records a single vkCmdDrawIndexedIndirectCount (or fallback) over all
    // surviving meshlets. Caller must have bound its compatible raster pipeline.
    void recordDraw(void* commandBuffer);

    // Records a visibility-buffer indirect draw (vertex binding 0 = positions,
    // firstInstance = meshletId) for Faz 4B MeshletVisibilityBuffer.
    void recordVisDraw(void* commandBuffer);

    struct RawBuffers {
        void*    vertexBuf         = nullptr;
        void*    normalBuf         = nullptr;
        void*    uvBuf             = nullptr;
        void*    matIdBuf          = nullptr;
        void*    indexBuf          = nullptr;
        void*    meshletBuf        = nullptr;
        void*    instanceMatrixBuf = nullptr;
        void*    visCmdBuf         = nullptr;
        void*    counterBuf        = nullptr;
        uint32_t usedMeshlets      = 0u;
        bool     mdiCountSupported = false;
    };
    RawBuffers rawBuffers() const;

    // Reads the previous completed frame's meshlet culling counters.
    MegaBufferStats stats() const;

    void destroy();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Backend
