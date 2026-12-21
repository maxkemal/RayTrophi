#pragma once

#include "json.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <string>

class TriangleMesh;

// Studio bakes a normal cutout material. Player resolves its name after RTP
// loading, without retaining material IDs across projects or running a generator.
namespace PlantCard {
using Mesh = std::shared_ptr<TriangleMesh>;
using Weak = std::weak_ptr<TriangleMesh>;
inline std::mutex mutex;
inline std::map<Weak, std::string, std::owner_less<Weak>> names;

inline std::string lookup(const Mesh& mesh) {
    std::lock_guard lock(mutex);
    const auto it = names.find(mesh);
    return it == names.end() ? std::string{} : it->second;
}

inline void bindName(const Mesh& mesh, const std::string& name) {
    std::lock_guard lock(mutex);
    if (names.size() % 64 == 0) {
        std::erase_if(names, [](const auto& entry) { return entry.first.expired(); });
    }
    if (name.starts_with("Plant_Card1_")) {
        names[mesh] = name;
    } else {
        names.erase(mesh);
    }
}

inline void restore(const Mesh& mesh, const nlohmann::json& plant) {
    const auto it = plant.find("card_material");
    bindName(mesh, it != plant.end() && it->is_string() ? it->get<std::string>() : "");
}
} // namespace PlantCard
