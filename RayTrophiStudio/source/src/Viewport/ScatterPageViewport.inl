// Full source attributes are mandatory for alpha-tested and wind vertices.
// A live material edit cannot inherit a stale opaque simplification.
namespace {
template<class Mesh, class Materials, class View>
bool allowScatterRegion(const RasterGpuCull::RegionDraw& draw, const Mesh& mesh,
                        const Materials& materials, const RasterMaterialPrograms& programs,
                        const View& view) {
    if (!rasterMeshHasExactCoverage(mesh.materialUsage,mesh.cpuMatIds,mesh.vertexCount,
          materials,view.materialPreviewBoundMaterialCount,programs,
          view.materialPreviewUsesExternalMaterials)) return false;
    const auto& ids = mesh.materialUsage.ids(mesh.cpuMatIds);
    if (ids.empty()) return false;
    for (uint32_t id : ids) {
        if (id >= view.materialPreviewBoundMaterialCount) return false;
        const auto& mat = materials[id];
        if (mat.transmission_tex || mat.transmission != 0.f) return false;
        const bool cutout = (mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0;
        if (!draw.exact && (cutout || id != draw.material)) return false;
        if (!cutout && (!(mat.opacity >= 1.f) || mat.opacity_tex)) return false;
    }
    return true;
}

// The original list is normally all zeros. A page miss or an overflow
// places the complete instance here and zeroes its regional commands.
template<class Mesh>
void drawPageFallback(VkCommandBuffer cmd, VkBuffer commands,
                      const RasterGpuCull::RegionDraw& draw, const Mesh& mesh) {
    const auto stride = RasterGpuCull::kCommandStride;
    const auto first = draw.commandOffset + uint64_t(draw.count)*stride;
    if (mesh.indexBuffer.buffer && mesh.indexCount) {
        vkCmdBindIndexBuffer(cmd,mesh.indexBuffer.buffer,0,VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirect(cmd,commands,first,draw.fallbackCount,stride);
    } else {
        vkCmdDrawIndirect(cmd,commands,first,draw.fallbackCount,stride);
    }
}
}
