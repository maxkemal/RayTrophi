#pragma once

#include "TriangleMesh.h"
#include "json.hpp"

#include <cstddef>
#include <string>
#include <string_view>

namespace PrefabSource {

inline bool validId(std::string_view id) {
    if (id.empty() || id.size() > 64 || id.front() < 'a' || id.front() > 'z') {
        return false;
    }
    for (const char c : id) {
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
            return false;
        }
    }
    return true;
}

// A logical object can hold several flat mesh records. Report a single
// source only while every record agrees.
inline void mergeId(std::string& sourceId, const TriangleMesh& mesh, bool firstMesh) {
    if (firstMesh) {
        sourceId = mesh.prefabSourceId;
    } else if (sourceId != mesh.prefabSourceId) {
        sourceId.clear();
    }
}

// Store sparse metadata alongside the RTP geometry stream. The ordinal
// identifies the exact mesh even when several meshes share an object name.
inline void saveMesh(nlohmann::json& records, std::size_t ordinal, const TriangleMesh& mesh) {
    if (!mesh.prefabSourceId.empty()) {
        records[std::to_string(ordinal)] = {
            {"name", mesh.nodeName},
            {"id", mesh.prefabSourceId},
        };
    }
}

inline void loadMesh(const nlohmann::json& records, std::size_t ordinal, TriangleMesh& mesh) {
    if (!records.is_object() || records.empty()) {
        return;
    }
    const auto record = records.find(std::to_string(ordinal));
    if (record == records.end() || !record->is_object()) {
        return;
    }
    const auto name = record->find("name");
    const auto id = record->find("id");
    if (name == record->end() || !name->is_string() || *name != mesh.nodeName ||
        id == record->end() || !id->is_string()) {
        return;
    }
    const auto& sourceId = id->get_ref<const std::string&>();
    if (validId(sourceId)) {
        mesh.prefabSourceId = sourceId;
    }
}

} // namespace PrefabSource
