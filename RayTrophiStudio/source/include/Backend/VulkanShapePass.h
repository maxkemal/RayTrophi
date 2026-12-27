#pragma once
#include "Backend/VulkanBackend.h"
#include "DNA/GeometryDetail.h"

namespace VulkanRT {
struct ShapeBinding {
    std::weak_ptr<DNA::GeometryDetail> source;
    uint64_t applied = 0;
    bool corners = false;
};

std::shared_ptr<ShapeBinding> bindShapes(const std::shared_ptr<DNA::GeometryDetail>& source,
                                         bool corners);
void updateShapeBase(VulkanDevice& device, ShapeBinding& binding, BufferHandle& positions,
                     BufferHandle& normals, uint32_t count);
}
