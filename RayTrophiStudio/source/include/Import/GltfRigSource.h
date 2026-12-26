#pragma once
#include "Import/ImportedModel.h"
#include <unordered_map>

struct cgltf_data;
struct cgltf_node;

namespace rtimport {
// Keep the original indexed accessors alive alongside the engine's resolved node
// names and clips. No scene objects, decoded textures or material registrations.
struct GltfRigSource {
    ImportedModel model;
    std::shared_ptr<cgltf_data> document;
    std::unordered_map<const cgltf_node*, std::string> names;
};

bool readGltfRig(const std::string& path, GltfRigSource& out, std::string& error);
} // namespace rtimport
