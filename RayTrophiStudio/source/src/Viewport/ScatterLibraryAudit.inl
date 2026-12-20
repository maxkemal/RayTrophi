// Included within Backend in both Vulkan translation units. The diagnostic
// operates on actual raster vertex IDs and BLAS face IDs after registration.
namespace {
template<class MaterialAt>
void auditLibraryPrimitive(const char* path, const InstanceGroup& group, size_t index,
                           const TriangleMesh* mesh, size_t count, MaterialAt materialAt,
                           uint32_t first, int nonOpaque) {
    const auto& source=group.sources[index];
    if (source.asset_relative_path.empty()) return;
    const char* enabled=std::getenv("RAYTROPHI_SCATTER_LIBRARY_CHECK");
    if (!enabled || std::string(enabled)!="1") return;
    size_t part=0;
    while (part<source.flat_meshes.size() && source.flat_meshes[part].get()!=mesh) ++part;
    const auto& geom=*mesh->geometry;
    const auto* ids=geom.get_material_ids();
    uint64_t hash=1469598103934665603ull;
    bool ok=ids && count && count==geom.indices.size()/3 && part<source.flat_meshes.size();
    for (size_t i=0;ok && i<count;++i) {
        const uint32_t id=materialAt(i);
        if (id!=ids[geom.indices[i*3]] || (!i && id!=first)) ok=false;
        hash=(hash^id)*1099511628211ull;
    }
    SCENE_LOG_INFO(std::string("[ScatterLibraryCheck] path=")+path+
        " group="+std::to_string(group.id)+" source="+std::to_string(index)+
        " part="+std::to_string(part)+" parts="+std::to_string(source.flat_meshes.size())+
        " faces="+std::to_string(count)+" first="+std::to_string(first)+
        " hash="+std::to_string(hash)+" nonOpaque="+std::to_string(nonOpaque)+
        " origin="+std::to_string(source.asset_origin)+" valid="+std::to_string(ok));
}
} // namespace
