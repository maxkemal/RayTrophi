#pragma once

// Targeted invalidation for the raster shadow caster cache
// (MaterialPreviewShadow.cpp, prepareMaterialPreviewShadowFrame /
// recordMaterialPreviewShadowPass).
//
// markRasterShadowCacheDirty() means "anything may have changed": scene
// bounds and every mesh's caster entry are rebuilt by walking every raster
// instance, scatter included. A moving rigid object or a skinned NPC used to
// take that path every frame (RoadValley 2026-12-15: 1.4 ms per frame in
// shadow.atlas.caster_cache alone). A transform or geometry edit that knows
// which mesh it touched marks just that mesh here instead; the cache then
// refreshes only those entries and grows the scene bounds by their instances.
//
// Structural changes (meshes added/removed, instance layout rebuilt) must
// still call markRasterShadowCacheDirty(): a full rebuild also wins over any
// targeted marks taken in the same frame.
//
// Keyed by backend identity (the address of its m_rasterShadowCacheDirty
// member, identical for VulkanBackendAdapter and VulkanViewportBackend code)
// and by RasterMeshBuffer address. The pointers are only compared, never
// dereferenced.

#include <mutex>
#include <unordered_set>

namespace RayFusion {

class ShadowCasterDirty {
public:
    void markMesh(const void* mesh) {
        std::lock_guard<std::mutex> lock(mutex_);
        caster_.insert(mesh);
        bounds_.insert(mesh);
    }
    std::unordered_set<const void*> takeCasterMeshes() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::unordered_set<const void*> out;
        out.swap(caster_);
        return out;
    }
    std::unordered_set<const void*> takeBoundsMeshes() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::unordered_set<const void*> out;
        out.swap(bounds_);
        return out;
    }

private:
    std::mutex mutex_;
    std::unordered_set<const void*> caster_;
    std::unordered_set<const void*> bounds_;
};

// Defined in MaterialPreviewShadow.cpp.
ShadowCasterDirty& shadowCasterDirty(const void* backendKey);

} // namespace RayFusion
