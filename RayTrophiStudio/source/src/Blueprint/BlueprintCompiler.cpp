#include "Blueprint/WorldBlueprint.h"
#include "Game/GameComponents.h"
#include "MeshEdit/FlatMeshValidator.h"
#include "Transform.h"
#include "TriangleMesh.h"

#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace Blueprint {
namespace {

using json = nlohmann::json;

// This TU builds without C++ exception handling: nlohmann's at()/get<> on a
// missing key or wrong type is abort(), not a catchable error. Documents arrive
// over IPC, so every member is looked up with find() and refused explicitly.
const json& member(const json& object, const char* key, const char* error) {
    const auto it = object.find(key);
    if (it == object.end()) {
        throw std::invalid_argument(error);
    }
    return *it;
}

float readCoordinate(const json& value) {
    if (!value.is_number()) {
        throw std::invalid_argument("mesh attributes must contain numeric coordinates");
    }
    const auto number = value.get<float>();
    if (!std::isfinite(number)) {
        throw std::invalid_argument("mesh attributes must contain finite coordinates");
    }
    return number;
}

Vec3 readVec3(const json& value, const char* error) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument(error);
    }
    return Vec3(readCoordinate(value[0]), readCoordinate(value[1]),
                readCoordinate(value[2]));
}

std::shared_ptr<TriangleMesh> compileMesh(const json& spec, const std::string& name) {
    if (!spec.is_object()) {
        throw std::invalid_argument("mesh must be an object");
    }
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        const auto& key = it.key();
        if (key != "name" && key != "positions" && key != "indices" &&
            key != "normals" && key != "uvs") {
            throw std::invalid_argument("unknown mesh field: " + key);
        }
    }

    const auto& positions = member(spec, "positions", "mesh requires positions");
    const auto& indices = member(spec, "indices", "mesh requires indices");
    if (!positions.is_array() || positions.size() < 3 || positions.size() > MaxVertices ||
        !indices.is_array() || indices.empty() || indices.size() > MaxIndices ||
        indices.size() % 3 != 0) {
        throw std::invalid_argument("invalid position or triangle index array size");
    }

    const auto suppliedNormals = spec.find("normals");
    const auto suppliedUvs = spec.find("uvs");
    for (const auto attr : {suppliedNormals, suppliedUvs}) {
        if (attr != spec.end() && (!attr->is_array() || attr->size() != positions.size())) {
            throw std::invalid_argument("normals and uvs must have one entry per position");
        }
    }

    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();
    auto& geometry = *mesh->geometry;
    geometry.add_attribute<Vec3>("P");
    geometry.add_attribute<Vec3>("P_orig");
    geometry.add_attribute<Vec3>("N");
    geometry.add_attribute<Vec3>("N_orig");
    geometry.add_attribute<Vec2>("uv");
    geometry.add_attribute<uint16_t>("materialID");
    geometry.resize_vertices(positions.size());

    auto* points = geometry.get_attribute_data_mut<Vec3>("P");
    auto* original = geometry.get_attribute_data_mut<Vec3>("P_orig");
    auto* normals = geometry.get_attribute_data_mut<Vec3>("N");
    auto* originalNormals = geometry.get_attribute_data_mut<Vec3>("N_orig");
    auto* uv = geometry.get_attribute_data_mut<Vec2>("uv");
    auto* materials = geometry.get_attribute_data_mut<uint16_t>("materialID");

    for (size_t i = 0; i < positions.size(); ++i) {
        points[i] = original[i] =
            readVec3(positions[i], "each position must contain three coordinates");
        normals[i] = Vec3(0, 0, 0);
        uv[i] = Vec2(0, 0);
        if (suppliedUvs != spec.end()) {
            const auto& value = (*suppliedUvs)[i];
            if (!value.is_array() || value.size() != 2) {
                throw std::invalid_argument("each uv must contain two coordinates");
            }
            uv[i] = Vec2(readCoordinate(value[0]), readCoordinate(value[1]));
        }
        materials[i] = 0;
    }

    geometry.indices.reserve(indices.size());
    for (const auto& index : indices) {
        if (!index.is_number_integer() ||
            (!index.is_number_unsigned() && index.get<int64_t>() < 0) ||
            index.get<uint64_t>() >= positions.size()) {
            throw std::invalid_argument("triangle index out of range");
        }
        geometry.indices.push_back(index.get<uint32_t>());
    }

    for (size_t i = 0; i < geometry.indices.size(); i += 3) {
        const auto a = geometry.indices[i];
        const auto b = geometry.indices[i + 1];
        const auto c = geometry.indices[i + 2];
        const Vec3 normal = (points[b] - points[a]).cross(points[c] - points[a]);
        const float length = normal.length();
        if (!std::isfinite(length) || length <= 0.0f) {
            throw std::invalid_argument("triangle must have finite, nonzero area");
        }
        const Vec3 unit = normal / length;
        normals[a] += unit;
        normals[b] += unit;
        normals[c] += unit;
    }

    for (size_t i = 0; i < positions.size(); ++i) {
        if (suppliedNormals != spec.end()) {
            const Vec3 normal =
                readVec3((*suppliedNormals)[i], "each normal must contain three coordinates");
            const float length = normal.length();
            if (!std::isfinite(length) || length <= 0.0f) {
                throw std::invalid_argument("normal must have finite, nonzero length");
            }
            normals[i] = originalNormals[i] = normal / length;
            continue;
        }
        const float length = normals[i].length();
        normals[i] = originalNormals[i] =
            length > 0.0f ? normals[i] / length : Vec3(0, 1, 0);
    }

    if (!MeshEdit::validateFlatMesh(*mesh).valid) {
        throw std::invalid_argument("flat mesh validation failed");
    }
    return mesh;
}

} // namespace

bool validMeshName(const std::string& name) {
    return !name.empty() && name.size() <= 255 &&
           name.find_first_of("\r\n") == std::string::npos &&
           name.find('\0') == std::string::npos;
}

CompiledDocument compileDocument(const json& document) {
    constexpr const char* versionError = "WorldBlueprint requires version 1 and meshes";
    if (!document.is_object()) {
        throw std::invalid_argument(versionError);
    }
    const auto& version = member(document, "version", versionError);
    if (!version.is_number_integer() || version != 1) {
        throw std::invalid_argument(versionError);
    }
    for (const auto& item : document.items()) {
        if (item.key() != "version" && item.key() != "meshes" && item.key() != "components") {
            throw std::invalid_argument("unknown WorldBlueprint field: " + item.key());
        }
    }
    const auto& specs = member(document, "meshes", versionError);
    if (!specs.is_array() || specs.size() > MaxMeshes) {
        throw std::invalid_argument("WorldBlueprint meshes must be an array of at most 512 meshes");
    }

    MeshList meshes;
    meshes.reserve(specs.size());
    std::unordered_set<std::string> uniqueNames;
    size_t totalIndices = 0;
    size_t totalPositions = 0;
    for (const auto& spec : specs) {
        if (!spec.is_object()) {
            throw std::invalid_argument("mesh must be an object");
        }
        const auto& nameValue = member(spec, "name", "mesh requires a name");
        if (!nameValue.is_string()) {
            throw std::invalid_argument("mesh name must be a string");
        }
        const auto& name = nameValue.get_ref<const std::string&>();
        if (!validMeshName(name)) {
            throw std::invalid_argument("mesh name is empty or invalid");
        }
        if (!uniqueNames.insert(name).second) {
            throw std::invalid_argument("duplicate mesh name: " + name);
        }
        totalIndices += member(spec, "indices", "mesh requires indices").size();
        totalPositions += member(spec, "positions", "mesh requires positions").size();
        if (totalIndices > MaxIndices || totalPositions > MaxVertices) {
            throw std::invalid_argument("WorldBlueprint geometry limit exceeded");
        }
        meshes.push_back(compileMesh(spec, name));
    }

    json components = json::object();
    if (document.contains("components")) {
        const auto& entries = member(document, "components", "components missing");
        if (!entries.is_array() || entries.size() > meshes.size()) {
            throw std::invalid_argument("components must be an array of at most one entry per mesh");
        }
        for (const auto& entry : entries) {
            if (!entry.is_object() || entry.size() != 2) {
                throw std::invalid_argument("each component entry requires entity and components");
            }
            constexpr const char* entryError = "each component entry requires entity and components";
            const auto& entityValue = member(entry, "entity", entryError);
            if (!entityValue.is_string()) {
                throw std::invalid_argument(entryError);
            }
            const auto& entity = entityValue.get_ref<const std::string&>();
            if (!uniqueNames.contains(entity) || components.contains(entity)) {
                throw std::invalid_argument("component entity must name a unique new mesh: " + entity);
            }
            components[entity] = member(entry, "components", entryError);
        }
        Game::EntityComponentRegistry detached;
        std::string error;
        if (!detached.configureFromJson(components, error)) {
            throw std::invalid_argument(error);
        }
        components = detached.toAuthoredJson();
    }
    return {std::move(meshes), std::move(components)};
}

} // namespace Blueprint
