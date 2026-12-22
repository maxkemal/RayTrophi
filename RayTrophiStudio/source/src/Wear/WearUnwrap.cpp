#include "WearInternal.h"

#include "UV/UvLayout.h"

#include <set>

namespace Wear {

bool unwrap(Mesh& mesh, std::vector<uint8_t>& fresh, std::string& error) {
    fresh.resize(mesh.materials.size(), 0);
    const float size = 10 / std::max(bounds(mesh).diagonal, 1e-6f); // the atlas library ignores very small triangles
    std::set<uint16_t> materials;
    for (uint32_t i : mesh.indices) materials.insert(mesh.materials[i]);
    Mesh out;
    std::vector<uint8_t> outFresh;
    for (const uint16_t material : materials) {
        UV::Layout layout;
        std::vector<uint32_t> local(mesh.materials.size(), UINT32_MAX), source;
        for (size_t t = 0; t < mesh.indices.size(); t += 3) {
            if (mesh.materials[mesh.indices[t]] != material) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = mesh.indices[t + k];
                if (local[v] == UINT32_MAX) {
                    local[v] = uint32_t(source.size());
                    source.push_back(v);
                    const V3 p = at(mesh.positions, v) * size;
                    layout.positions.emplace_back(p.x, p.y, p.z);
                    layout.coordinates.emplace_back(0.5f, 0.5f);
                }
                layout.indices.push_back(local[v]);
            }
        }
        if (!UV::atlas(layout, true, 1024, 6, error)) return false;
        const uint32_t first = uint32_t(out.materials.size());
        for (size_t v = 0; v < layout.coordinates.size(); ++v) {
            const uint32_t from = source[layout.source_vertices.empty() ? v : layout.source_vertices[v]];
            for (int k = 0; k < 3; ++k) {
                out.positions.push_back(mesh.positions[3 * size_t(from) + k]);
                out.normals.push_back(mesh.normals[3 * size_t(from) + k]);
            }
            out.uvs.push_back(layout.coordinates[v].u);
            out.uvs.push_back(layout.coordinates[v].v);
            out.materials.push_back(material);
            outFresh.push_back(fresh[from]);
        }
        for (uint32_t i : layout.indices) out.indices.push_back(first + i);
    }
    mesh = std::move(out);
    fresh = std::move(outFresh);
    return true;
}

} // namespace Wear
