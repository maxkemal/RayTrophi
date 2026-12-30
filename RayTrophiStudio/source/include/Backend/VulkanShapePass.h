#pragma once
#include "Backend/VulkanBackend.h"
#include "DNA/GeometryDetail.h"

namespace VulkanRT {
struct ShapeGpuCache;
struct ShapeBinding {
    std::weak_ptr<DNA::GeometryDetail> source;
    // Revision of the last successfully applied base, consumed by raster/shadow AS.
    // Zero until applied; changes on new base or weights, not a held pose.
    uint64_t applied = 0;
    bool corners = false;
    std::shared_ptr<ShapeGpuCache> gpu;
};
std::shared_ptr<ShapeBinding> bindShapes(const std::shared_ptr<DNA::GeometryDetail>& source,
                                         bool corners);
// Preparation may allocate/upload a static record on first use or edit;
// stable animation only stages the small per-shape weight list on the host.
bool prepareShapeBase(VulkanDevice& device,ShapeBinding& binding,
                      BufferHandle& positions,BufferHandle& normals,uint32_t count);
// Record into the same existing skinning batch command; finish only after
// successful submission. No extra fence on the steady animation path.
void recordShapeBases(VulkanDevice& device,VkCommandBuffer cmd,
                      const std::vector<ShapeBinding*>& shapes);
void finishShapeBases(const std::vector<ShapeBinding*>& shapes,bool submitted);
// Correctness fallback for unavailable pipelines/allocations/oversize data.
bool updateShapeBaseFallback(VulkanDevice& device,ShapeBinding& binding,
                             BufferHandle& positions,BufferHandle& normals,uint32_t count);
// Explicit retirement before old output buffers / descriptor pool destruction.
void releaseShapeBinding(ShapeBinding& binding);
void releaseShapeDeviceCaches(VulkanDevice& device);
}
