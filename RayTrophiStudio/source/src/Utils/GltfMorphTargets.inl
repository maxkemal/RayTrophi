// Included in GltfDirectWriter.cpp, next to the flat primitive planner.
json GltfWriter::planMorphTargets(const FlatEntry& e) {
    const auto& g = *e.geom;
    json morphTargets = json::array();
    if (!e.vertexCount) return morphTargets;
    for (const DNA::MeshShape& shape : g.shapes) {
        std::vector<Vec3> positions(e.vertexCount, Vec3(0.0f));
        std::vector<Vec3> normals(e.vertexCount, Vec3(0.0f));
        bool hasNormal = false;
        rtimport::densifyMorphTarget(shape, e.vertexCount, positions, normals, hasNormal);
        json target = json::object();
        std::vector<float> positionFloats;
        positionFloats.reserve(positions.size() * 3);
        for (const Vec3& value : positions)
            positionFloats.insert(positionFloats.end(), {value.x, value.y, value.z});
        const uint64_t pOff = plan_.addOwned(floatsToBytes(positionFloats));
        const int accessor = addAccessor(
            addBufferView(pOff, positions.size() * sizeof(Vec3), kTargetArrayBuffer),
            kCompFloat, e.vertexCount, "VEC3");
        target["POSITION"] = accessor;
        for (int axis = 0; axis < 3; ++axis) {
            const auto bounds = std::minmax_element(positions.begin(), positions.end(),
                [axis](const Vec3& a, const Vec3& b) { return a[axis] < b[axis]; });
            gltf_["accessors"][accessor]["min"].push_back((*bounds.first)[axis]);
            gltf_["accessors"][accessor]["max"].push_back((*bounds.second)[axis]);
        }
        if (hasNormal) {
            std::vector<float> normalFloats;
            normalFloats.reserve(normals.size() * 3);
            for (const Vec3& value : normals)
                normalFloats.insert(normalFloats.end(), {value.x, value.y, value.z});
            const uint64_t nOff = plan_.addOwned(floatsToBytes(normalFloats));
            target["NORMAL"] = addAccessor(
                addBufferView(nOff, normals.size() * sizeof(Vec3), kTargetArrayBuffer),
                kCompFloat, e.vertexCount, "VEC3");
        }
        morphTargets.push_back(std::move(target));
    }
    return morphTargets;
}

static void writeMorphMetadata(json& meshJson, const std::vector<DNA::MeshShape>& shapes) {
    if (!shapes.empty()) {
        json weights = json::array();
        json names = json::array();
        for (const DNA::MeshShape& shape : shapes) {
            weights.push_back(shape.weight);
            names.push_back(shape.name);
        }
        meshJson["weights"] = std::move(weights);
        meshJson["extras"] = {{"targetNames", std::move(names)}};
    }
}
