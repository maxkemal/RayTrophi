#pragma once

#include "Fauna/BirdWorld.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include <cmath>
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace Fauna {

// Cache scene supports separately from scatter placement changes.
namespace detail {
struct BirdObstacleCache {
    const SceneData* scene = nullptr;
    uint64_t geometryGeneration = 0;
    std::vector<BirdPerch> perches;
    uint64_t revision = 0;
};

inline BirdObstacleCache& birdObstacleCache() {
    static BirdObstacleCache cache;
    return cache;
}

inline std::string lowerBirdObstacleName(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

inline bool hasBirdObstacleWord(const std::string& value,
                                std::initializer_list<const char*> words) {
    for (const char* word : words) {
        if (value.find(word) != std::string::npos) return true;
    }
    return false;
}
// Pick a real supporting face at the top of the mesh. A steep or missing
// support still blocks flight, but cannot receive a landing reservation.
inline void findBirdSupport(const TriangleMesh& mesh, BirdPerch& perch) {
    perch.slope_deg = 90.f;
    const auto& geometry = *mesh.geometry;
    const auto* points = geometry.get_positions_orig();
    const auto count = geometry.get_positions_orig_count();
    if (!points || !count) return;
    const auto& indices = geometry.indices;
    const auto point = [&](size_t index) {
        return mesh.transform ? mesh.transform->getMatrix().transform_point(points[index])
                              : points[index];
    };
    const auto center = perch.at;
    float best = -1e9f;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const auto a = indices[i], b = indices[i + 1], c = indices[i + 2];
        if (a >= count || b >= count || c >= count) continue;
        const auto x = point(a), y = point(b), z = point(c);
        const auto normal = (y - x).cross(z - x);
        const float area = normal.length();
        if (area < 1e-6f || std::abs(normal.y) < .883f * area) continue;
        const Vec3 at = (x + y + z) * (1.f / 3.f);
        if (at.y <= best || at.y < center.y - .15f) continue;
        best = at.y;
        perch.at = at;
        perch.slope_deg = std::acos((std::min)(1.f, std::abs(normal.y) / area)) * 57.29578f;
        if (perch.branch) {
            const float longest = (std::max)({(x - y).length(), (y - z).length(), (z - x).length()});
            perch.thickness_m = area / (std::max)(.001f, longest);
        }
    }
    perch.radius_m += std::hypot(perch.at.x - center.x, perch.at.z - center.z);
}
} // namespace detail

inline void gatherSceneObstaclePerches(const SceneData& scene, std::vector<BirdPerch>& out,
                                       uint64_t& revision) {
    auto& cache = detail::birdObstacleCache();
    const uint64_t generation = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (cache.scene == &scene && cache.geometryGeneration == generation) {
        out.insert(out.end(), cache.perches.begin(), cache.perches.end());
        revision ^= cache.revision;
        return;
    }

    cache = {};
    cache.scene = &scene;
    cache.geometryGeneration = generation;
    for (const auto& object : scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || mesh->transient || !mesh->visible || !mesh->geometry ||
            mesh->nodeName.empty()) {
            continue;
        }
        const std::string id = detail::lowerBirdObstacleName(mesh->nodeName);
        const bool tree = detail::hasBirdObstacleWord(
            id, {"tree", "oak", "pine", "fir", "willow", "birch", "branch", "plant",
                 "vegetation"});
        const bool rock = detail::hasBirdObstacleWord(
            id, {"rock", "boulder", "stone", "cliff", "outcrop"});
        const bool roof = detail::hasBirdObstacleWord(
            id, {"roof", "shed", "house", "cabin", "building", "shelter"});
        if (!tree && !rock && !roof) continue;

        AABB bounds;
        if (mesh->geometry->get_positions_orig_count() < mesh->num_vertices()) continue;
        if (!mesh->bounding_box(0.0f, 0.0f, bounds)) continue;
        const Vec3 extent = bounds.max - bounds.min;
        const float width = (std::max)(extent.x, extent.z);
        const float height = extent.y;
        if (!(height > 0.15f) || !(width > 0.05f) || height > 100.0f || width > 100.0f) {
            continue;
        }

        BirdPerch perch;
        perch.key.source = LiveWorld::sourceId("scene-obstacle:" + mesh->nodeName);
        perch.key.cell = LiveWorld::cellAt(
            (bounds.min.x + bounds.max.x) * 0.5f,
            (bounds.min.z + bounds.max.z) * 0.5f);
        perch.key.candidate = 0;
        perch.at = Vec3((bounds.min.x + bounds.max.x) * 0.5f,
                        bounds.max.y,
                        (bounds.min.z + bounds.max.z) * 0.5f);
        perch.active = true;
        perch.radius_m = (std::max)(0.05f, std::hypot(extent.x, extent.z) * 0.5f);
        perch.thickness_m = (std::max)(0.04f, (std::min)(0.25f, height * 0.02f));

        perch.branch = tree;
        perch.base_y = bounds.min.y;
        detail::findBirdSupport(*mesh, perch);
        cache.perches.push_back(perch);
    }
    cache.revision = LiveWorld::mix(generation ^ static_cast<uint64_t>(cache.perches.size()));
    out.insert(out.end(), cache.perches.begin(), cache.perches.end());
    revision ^= cache.revision;
}

} // namespace Fauna
