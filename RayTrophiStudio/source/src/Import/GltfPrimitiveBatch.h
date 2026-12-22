#pragma once

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <vector>

namespace rtimport {
namespace {

class GltfPrimitiveBatch {
    using Mesh = std::shared_ptr<TriangleMesh>;
    struct Group {
        std::vector<Mesh> parts;
        size_t vertices = 0;
        size_t indices = 0;
    };
    std::vector<Group> groups;
    std::unordered_map<const cgltf_material*, size_t> byMaterial;

    template<typename Value>
    static void copyChannel(const Group& group, TriangleMesh& result, const char* key) {
        result.geometry->add_attribute<Value>(key);
        auto* destination = result.geometry->get_attribute_data_mut<Value>(key);
        for (const auto& part : group.parts) {
            const auto& geometry = *part->geometry;
            const auto* source = geometry.get_attribute_data<Value>(key);
            destination = std::copy_n(source, geometry.get_vertex_count(), destination);
        }
    }

    static Mesh combine(const Group& group) {
        const auto& first = group.parts.front();
        if (group.parts.size() == 1) {
            return first;
        }
        auto result = std::make_shared<TriangleMesh>();
        result->nodeName = first->nodeName;
        result->transform = first->transform;
        result->geometry->resize_vertices(group.vertices);
        for (const auto* key : {"P", "N", "P_orig", "N_orig"}) {
            copyChannel<Vec3>(group, *result, key);
        }
        copyChannel<Vec2>(group, *result, "uv");
        copyChannel<uint16_t>(group, *result, "materialID");
        auto& indices = result->geometry->indices;
        indices.reserve(group.indices);
        uint32_t base = 0;
        for (const auto& part : group.parts) {
            for (const auto index : part->geometry->indices) {
                indices.push_back(base + index);
            }
            base += static_cast<uint32_t>(part->geometry->get_vertex_count());
        }
        return result;
    }

public:
    static bool eligible(const cgltf_node& node) {
        if (node.skin || node.mesh->primitives_count < 2) {
            return false;
        }
        for (cgltf_size index = 0; index < node.mesh->primitives_count; ++index) {
            const auto& part = node.mesh->primitives[index];
            if (part.type != cgltf_primitive_type_triangles || part.targets_count ||
                part.mappings_count || part.extensions_count ||
                (part.material && part.material->alpha_mode != cgltf_alpha_mode_opaque)) {
                return false;
            }
            for (cgltf_size slot = 0; slot < part.attributes_count; ++slot) {
                const auto& attr = part.attributes[slot];
                if (attr.type != cgltf_attribute_type_position &&
                    attr.type != cgltf_attribute_type_normal &&
                    !(attr.type == cgltf_attribute_type_texcoord && attr.index == 0)) {
                    return false;
                }
            }
        }
        return true;
    }

    void append(const cgltf_material* material, const Mesh& mesh) {
        const auto& geometry = *mesh->geometry;
        const auto count = geometry.get_vertex_count();
        const auto limit = (std::numeric_limits<uint32_t>::max)();
        if (count > limit || geometry.indices.size() > limit ||
            std::any_of(geometry.indices.begin(), geometry.indices.end(),
                        [count](uint32_t index) { return index >= count; })) {
            groups.emplace_back();
            groups.back().parts.push_back(mesh);
            return;
        }
        const auto found = byMaterial.find(material);
        if (found == byMaterial.end() ||
            count > limit - groups[found->second].vertices ||
            geometry.indices.size() > limit - groups[found->second].indices) {
            byMaterial[material] = groups.size();
            groups.emplace_back();
        }
        auto& group = groups[byMaterial.at(material)];
        group.vertices += count;
        group.indices += geometry.indices.size();
        group.parts.push_back(mesh);
    }

    template<typename Publish>
    void finish(Publish publish) {
        for (auto& group : groups) {
            publish(combine(group));
            group.parts.clear();
        }
    }
};

}
}
