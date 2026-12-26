#pragma once

#include "json.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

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

// Cards of every live mesh, including the joined raster-only trees that no scene
// source points at.
inline std::vector<std::string> liveNames() {
    std::lock_guard lock(mutex);
    std::vector<std::string> out;
    for (const auto& [mesh, name] : names) {
        if (!mesh.expired()) {
            out.push_back(name);
        }
    }
    return out;
}

using Plan = std::shared_ptr<const std::vector<uint32_t>>;
inline std::map<Weak, Plan, std::owner_less<Weak>> plans;

inline Plan plan(const Mesh& mesh) {
    std::lock_guard lock(mutex);
    const auto it = plans.find(mesh);
    return it == plans.end() ? nullptr : it->second;
}

inline void setPlan(const Mesh& mesh, Plan value) {
    std::lock_guard lock(mutex);
    std::erase_if(plans, [](const auto& item) { return item.first.expired(); });
    if (value) {
        plans[mesh] = std::move(value);
    } else {
        plans.erase(mesh);
    }
}

inline Plan readPlan(const nlohmann::json& lod) {
    if (!lod.is_array() || lod.empty() || lod.size() > 4000000) {
        return nullptr;
    }
    auto words = std::make_shared<std::vector<uint32_t>>();
    words->reserve(lod.size());
    for (const auto& word : lod) {
        if (!word.is_number_unsigned() || word.get<uint64_t>() > UINT32_MAX) {
            return nullptr;
        }
        words->push_back(word.get<uint32_t>());
    }
    return words;
}

inline void restore(const Mesh& mesh, const nlohmann::json& plant) {
    const auto lod = plant.find("tree_lod");
    setPlan(mesh, lod != plant.end() ? readPlan(*lod) : nullptr);
    const auto it = plant.find("card_material");
    bindName(mesh, it != plant.end() && it->is_string() ? it->get<std::string>() : "");
}
} // namespace PlantCard
