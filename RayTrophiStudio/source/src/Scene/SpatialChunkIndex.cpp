#include "Scene/SpatialChunkIndex.h"

#include "InstanceGroup.h"
#include "InstanceManager.h"
#include "TriangleMesh.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace Streaming {

namespace {

CellKey cellForXZ(float x, float z, float invCellSize) {
    return {
        static_cast<std::int32_t>(std::floor(x * invCellSize)),
        static_cast<std::int32_t>(std::floor(z * invCellSize)),
    };
}

void expandBounds(CellRecord& rec, float x, float y, float z, bool& initialized) {
    if (!initialized) {
        rec.minBounds[0] = rec.maxBounds[0] = x;
        rec.minBounds[1] = rec.maxBounds[1] = y;
        rec.minBounds[2] = rec.maxBounds[2] = z;
        initialized = true;
    } else {
        rec.minBounds[0] = (std::min)(rec.minBounds[0], x);
        rec.minBounds[1] = (std::min)(rec.minBounds[1], y);
        rec.minBounds[2] = (std::min)(rec.minBounds[2], z);
        rec.maxBounds[0] = (std::max)(rec.maxBounds[0], x);
        rec.maxBounds[1] = (std::max)(rec.maxBounds[1], y);
        rec.maxBounds[2] = (std::max)(rec.maxBounds[2], z);
    }
}

} // namespace

void SpatialChunkIndex::clear() {
    cells_.clear();
    totalFineBytes_ = 0;
    totalCoarseBytes_ = 0;
}

void SpatialChunkIndex::rebuild(const SceneData& scene, float cellSizeM) {
    clear();
    cellSizeM_ = (cellSizeM >= 8.0f && cellSizeM <= 1024.0f) ? cellSizeM : 64.0f;
    const float invCell = 1.0f / cellSizeM_;

    struct Acc {
        CellRecord rec;
        bool hasBounds = false;
    };
    std::unordered_map<std::uint64_t, Acc> map;

    auto getAcc = [&](float x, float z) -> Acc& {
        const CellKey k = cellForXZ(x, z, invCell);
        auto [it, inserted] = map.try_emplace(packCellKey(k));
        if (inserted) {
            it->second.rec.key = k;
        }
        return it->second;
    };

    // 1. Canonical flat TriangleMesh objects in scene.world.objects
    for (const auto& obj : scene.world.objects) {
        const auto meshPtr = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!meshPtr || !meshPtr->geometry) continue;
        const std::size_t vCount = meshPtr->geometry->get_vertex_count();
        if (vCount == 0) continue;
        AABB box;
        if (meshPtr->bounding_box(0.0f, 0.0f, box) && box.is_valid()) {
            const Vec3 c = (box.min + box.max) * 0.5f;
            Acc& acc = getAcc(c.x, c.z);
            expandBounds(acc.rec, box.min.x, box.min.y, box.min.z, acc.hasBounds);
            expandBounds(acc.rec, box.max.x, box.max.y, box.max.z, acc.hasBounds);
            ++acc.rec.meshObjectCount;
            const std::uint64_t tris = meshPtr->geometry->indices.empty()
                ? static_cast<std::uint64_t>(vCount / 3u)
                : static_cast<std::uint64_t>(meshPtr->geometry->indices.size() / 3u);
            acc.rec.triangleCount += tris;
            // Approximate GPU vertex+normal+uv+index footprint (~48 B/vert + 12 B/tri).
            const std::uint64_t fineB =
                static_cast<std::uint64_t>(vCount) * 48ull + tris * 12ull;
            acc.rec.estimatedFineBytes += fineB;
            acc.rec.estimatedCoarseBytes += (std::max)(fineB / 5ull, 512ull);
        }
    }

    // 2. Non-transient scatter InstanceGroups
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.transient || group.instances.empty()) continue;
        for (const auto& inst : group.instances) {
            if (inst.scale.x == 0.0f && inst.scale.y == 0.0f && inst.scale.z == 0.0f) continue;
            Acc& acc = getAcc(inst.position.x, inst.position.z);
            expandBounds(acc.rec, inst.position.x, inst.position.y, inst.position.z, acc.hasBounds);
            ++acc.rec.scatterInstanceCount;
            // Per-instance transform + prev transform + bounds (~144 B/instance).
            acc.rec.estimatedFineBytes += 144ull;
            acc.rec.estimatedCoarseBytes += 32ull;
        }
    }

    cells_.reserve(map.size());
    for (auto& [k, acc] : map) {
        CellRecord& r = acc.rec;
        r.center[0] = 0.5f * (r.minBounds[0] + r.maxBounds[0]);
        r.center[1] = 0.5f * (r.minBounds[1] + r.maxBounds[1]);
        r.center[2] = 0.5f * (r.minBounds[2] + r.maxBounds[2]);
        const float dx = r.maxBounds[0] - r.minBounds[0];
        const float dy = r.maxBounds[1] - r.minBounds[1];
        const float dz = r.maxBounds[2] - r.minBounds[2];
        r.radius = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
        totalFineBytes_ += r.estimatedFineBytes;
        totalCoarseBytes_ += r.estimatedCoarseBytes;
        cells_.push_back(r);
    }
}

} // namespace Streaming
