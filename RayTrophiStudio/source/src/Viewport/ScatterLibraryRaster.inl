// Inside serial raster assembly. Reuse welded upload without creating
// an unplaced instance of the prototype at the origin.
const auto worldGroupCount = groups.size();
std::unordered_set<const TriangleMesh*> stagedLibraryMeshes;
for (const auto& group : InstanceManager::getInstance().getGroups()) {
    if (group.instances.empty() || group.transient || group.raster_sphere_active ||
        (group.point_sphere_mode && !group.rendered_rt_excluded)) continue;
    for (const auto& source : group.sources) {
        if (source.asset_relative_path.empty() && source.asset_id.rfind("plant:", 0) != 0 &&
            source.asset_id.rfind("usd:", 0) != 0) {
            continue;
        }
        for (const auto& mesh : TreeCard::rasterParts(source, group)) {
            if (!mesh || !stagedLibraryMeshes.insert(mesh.get()).second) continue;
            const auto key = mesh->nodeName + "#mesh=" +
                std::to_string(reinterpret_cast<uintptr_t>(mesh.get()));
            if (groupByKey.find(key) == groupByKey.end()) processObj(mesh);
        }
    }
}
