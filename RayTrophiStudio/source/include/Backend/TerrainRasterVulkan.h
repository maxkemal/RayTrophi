#pragma once
#include "TerrainRasterDraw.h"
#include <vulkan/vulkan.h>

namespace TerrainRaster {
template<class Mesh, class Instances, class Matrix>
uint64_t cameraDraw(VkCommandBuffer cmd, const Mesh& mesh, const Instances& instances,
                    const Matrix& vp, unsigned width, unsigned height, bool depth,
                    Settings options, uint32_t first) {
    return submit(mesh, instances, vp, width, height, depth ? 1 : 0, options,
        [&](const Range& range, int base) {
            vkCmdDrawIndexed(cmd, range.count, 1, range.first, base, first);
        }).triangles;
}

template<class Mesh, class Instances, class Matrix, class Stats, class Light, class Record>
void shadowDraw(VkCommandBuffer cmd, const Mesh& mesh, const Instances& instances,
                const Matrix& vp, unsigned size, Settings options, uint32_t first,
                Stats& stats, Light* light, Record record) {
    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    const auto counts = submit(mesh, instances, vp, size, size, 2, options,
        [&](const Range& range, int base) {
            vkCmdDrawIndexed(cmd, range.count, 1, range.first, base, first);
            record(range.count/3);
        });
    stats.totalTriangles += counts.triangles;
    stats.totalDrawCalls += uint32_t(counts.draws);
    if (light) {
        light->triangles += counts.triangles;
        light->drawCalls += uint32_t(counts.draws);
    }
}
} // namespace TerrainRaster
