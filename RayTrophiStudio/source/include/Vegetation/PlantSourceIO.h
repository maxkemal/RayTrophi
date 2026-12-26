#pragma once
// Portable baked scatter sources. The Player never parses or generates a recipe.
#include "InstanceManager.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "Vegetation/PlantCard.h"
#include "Vegetation/PlantWind.h"
#include "json.hpp"

#include <algorithm>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#ifndef RT_PLAYER
#include "Vegetation/VegetationScatter.h"
#endif

namespace PlantSourceIO {
using MeshPtr = std::shared_ptr<TriangleMesh>;

inline bool linked(const ScatterSource& source) {
    return source.asset_relative_path.empty() && source.asset_id.rfind("plant:", 0) == 0;
}

#ifdef RT_PLAYER
// The Player keeps no recipe, only whether a loaded plant is a flower.
inline std::mutex bloom_mutex;
inline std::set<PlantCard::Weak, std::owner_less<PlantCard::Weak>> blooms;

inline void markFlower(const MeshPtr& mesh) {
    std::lock_guard lock(bloom_mutex);
    std::erase_if(blooms, [](const auto& entry) { return entry.expired(); });
    blooms.insert(mesh);
}
#endif

inline bool flowerGenerator(const nlohmann::json& plant) {
    if (!plant.is_object()) {
        return false;
    }
    const auto it = plant.find("generator");
    return it != plant.end() && it->is_string() &&
           it->get_ref<const std::string&>().starts_with("flower-");
}

// Whether this baked plant came from a flower generator.
inline bool flowers(const MeshPtr& mesh) {
#ifndef RT_PLAYER
    return flowerGenerator(Vegetation::readBinding(mesh));
#else
    std::lock_guard lock(bloom_mutex);
    return blooms.contains(mesh);
#endif
}

// Each UUID shares one local-space snapshot across all groups. A world transform
// on the editable object must never move or scale the entire forest.
inline MeshPtr snapshot(const MeshPtr& source) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = source->nodeName;
    mesh->transform = std::make_shared<Transform>();
    mesh->geometry = std::make_shared<DNA::GeometryDetail>(*source->geometry);
    auto& geo = *mesh->geometry;
    const size_t count = geo.get_vertex_count();
    if (const auto* p = geo.get_positions_orig()) {
        std::copy_n(p, count, geo.get_positions_mut());
    }
    if (const auto* n = geo.get_normals_orig()) {
        std::copy_n(n, count, geo.get_normals_mut());
    }
#ifndef RT_PLAYER
    Vegetation::copyBinding(source, mesh);
#else
    PlantCard::bindName(mesh, PlantCard::lookup(source));
    PlantCard::setPlan(mesh, PlantCard::plan(source));
    if (flowers(source)) {
        markFlower(mesh);
    }
#endif
    return mesh;
}

inline void assign(ScatterSource& source, const MeshPtr& mesh) {
    source.bvh.reset();
    source.centered_triangles_ptr.reset();
    source.triangles.clear();
    source.flat_meshes = {mesh};
    source.name = mesh->nodeName;
    source.asset_origin = true;
    source.computeCenter();
}

// Own detached sources until the instance table is decoded. Geometry and
// instances are separate sections in the same synchronous project read.
class ReadScope {
    inline static thread_local ReadScope* current = nullptr;
    ReadScope* previous;
    std::unordered_map<std::string, MeshPtr> meshes;

public:
    ReadScope() : previous(current) {
        current = this;
    }
    ~ReadScope() {
        current = previous;
    }

    static bool capture(const nlohmann::json& records, size_t ordinal, const MeshPtr& mesh) {
        if (!current || records.empty()) {
            return false;
        }
        auto row = records.find(std::to_string(ordinal));
        if (row == records.end() || !row->contains("vegetation")) {
            return false;
        }
        const auto& plant = row->at("vegetation");
        if (!plant.contains("source_id") || !plant.at("source_id").is_string()) {
            return false;
        }
        auto key = "plant:" + plant.at("source_id").get<std::string>();
        PlantCard::restore(mesh, plant);
        PlantWind::restore(mesh, plant);
#ifdef RT_PLAYER
        if (flowerGenerator(plant)) {
            markFlower(mesh);
        }
#endif
        current->meshes.emplace(key, mesh);
        return row->contains("vegetation_detached") && row->at("vegetation_detached") == true;
    }

    void restore() {
        std::unordered_map<std::string, MeshPtr> local;
        for (auto& group : InstanceManager::getInstance().getGroups()) {
            for (auto& source : group.sources) {
                if (!linked(source)) {
                    continue;
                }
                auto it = meshes.find(source.asset_id);
                if (it == meshes.end()) {
                    // Never bind a different object just because the names match.
                    source.flat_meshes.clear();
                    source.triangles.clear();
                    source.computeCenter();
                    continue;
                }
                auto& copy = local[source.asset_id];
                if (!copy) {
                    copy = snapshot(it->second);
                }
                assign(source, copy);
            }
        }
    }
};
} // namespace PlantSourceIO
