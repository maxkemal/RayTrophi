// Objects born or removed while the world runs, applied to the raster copy of the scene (package
// W2 of docs/dev/LIVING_WORLD_WORK_PACKAGES.md). A copy of an object costs one row in the instance
// table; its mesh is drawn, shadowed and traced from the source's buffers. RayFusion needs nothing
// extra: it follows the rows, and MeshTopologyEdits::sceneAs names meshes that came or went.
#include "Backend/VulkanViewportBackend.h"

#include "Backend/MeshTopologyEdits.h"
#include "Backend/ObjectRayVisibility.h"
#include "DNA/GeometryDetail.h"
#include "PerfProfile.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "RayFusionScatterRevision.h"
#include "Viewport/RasterInstanceUpload.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Backend {

void VulkanViewportBackend::collectRetiredSpawns(bool finish) {
    if (m_retiredSpawns.empty() || !m_device) return;
    const auto device = m_device->getDevice();
    std::erase_if(m_retiredSpawns, [&](RetiredSpawns& batch) {
        if (vkGetFenceStatus(device, batch.fence) != VK_SUCCESS) {
            if (!finish) return false;
            if (vkWaitForFences(device, 1, &batch.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
                return false;
        }
        for (auto& mesh : batch.meshes) destroyRasterMesh(mesh);
        vkDestroyFence(device, batch.fence, nullptr);
        return true;
    });
}

void VulkanViewportBackend::retireSpawnMeshes(const std::vector<std::string>& keys) {
    // Both frame-ring draws and asynchronous AS uploads use this queue.
    // A zero-command fence covers all earlier submissions, even on a resize
    // or when the viewport switches between synchronous and ring presentation.
    collectRetiredSpawns(false);
    RetiredSpawns batch;
    batch.meshes.reserve(keys.size());
    VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    const auto device = m_device->getDevice();
    const bool created = vkCreateFence(device, &info, nullptr, &batch.fence) == VK_SUCCESS;
    if (!created ||
        vkQueueSubmit(m_device->getComputeQueue(), 0, nullptr, batch.fence) != VK_SUCCESS) {
        if (created) vkDestroyFence(device, batch.fence, nullptr);
        drainInteractiveViewportInFlight("spawn_retirement_fence_failure");
        for (const auto& key : keys) destroyRasterMesh(m_rasterMeshes.at(key));
        return;
    }
    for (const auto& key : keys) batch.meshes.push_back(std::move(m_rasterMeshes.at(key)));
    m_retiredSpawns.push_back(std::move(batch));
}

bool VulkanViewportBackend::flatRasterMeshMatches(const RasterMeshBuffer& rmb,
                                                  const DNA::GeometryDetail& geometry) const {
    const size_t count = geometry.get_vertex_count();
    if (rmb.vertexCount != count || rmb.indexCount != geometry.indices.size() || rmb.hasSkinning ||
        rmb.cpuPositions.size() != count * 3 || rmb.cpuNormals.size() != count * 3 ||
        rmb.cpuUVs.size() != count * 2 || rmb.cpuMatIds.size() != count) {
        return false;
    }
    const Vec3* P = geometry.get_attribute_data<Vec3>("P_orig");
    if (!P) P = geometry.get_attribute_data<Vec3>("P");
    const Vec3* N = geometry.get_attribute_data<Vec3>("N_orig");
    if (!N) N = geometry.get_attribute_data<Vec3>("N");
    const Vec2* UV = geometry.get_attribute_data<Vec2>("uv");
    const uint16_t* M = geometry.get_attribute_data<uint16_t>("materialID");
    if (!P) return false;
    // Bits, not values: a NaN equals itself here, or it would ask for a full build every frame.
    const auto same = [](const float* mirror, std::initializer_list<float> now) {
        return std::memcmp(mirror, now.begin(), now.size() * sizeof(float)) == 0;
    };
    for (size_t v = 0; v < count; ++v) {
        const Vec3 n = N ? N[v] : Vec3(0.0f, 1.0f, 0.0f);
        const Vec2 uv = UV ? UV[v] : Vec2(0.0f, 0.0f);
        if (!same(&rmb.cpuPositions[v * 3], {P[v].x, P[v].y, P[v].z}) ||
            !same(&rmb.cpuNormals[v * 3], {n.x, n.y, n.z}) ||
            !same(&rmb.cpuUVs[v * 2], {uv.x, uv.y}) ||
            rmb.cpuMatIds[v] != (M ? static_cast<uint32_t>(M[v]) : 0u)) {
            return false;
        }
    }
    return true;
}

bool VulkanViewportBackend::applyRasterSpawns(const LiveWorld::SpawnChanges::Batch& batch) {
    RTPERF_FRAME_SCOPE("raster.spawns");
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!m_device || !m_device->isInitialized() || m_rasterMeshes.empty()) return false;

    // One look at the table: the rows of every source and of everything that left.
    std::unordered_map<std::string, std::vector<uint32_t>> rowsOf;
    for (const auto& birth : batch.births) {
        if (!birth.source.empty()) rowsOf[birth.source];
    }
    for (const std::string& node : batch.gone) rowsOf[node];
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_rasterInstances.size()); ++i) {
        const RasterInstance& row = m_rasterInstances[i];
        if (row.scatterGroupId >= 0 || row.freeRow) continue;
        if (const auto it = rowsOf.find(row.nodeName); it != rowsOf.end()) it->second.push_back(i);
    }

    // ── Births: which mesh does each new row show? Meshes that are new are uploaded here.
    std::unordered_map<std::string, std::vector<RasterInstance>> newRows; // by mesh key
    std::unordered_map<std::string, std::vector<RasterInstance>> bornRows; // by node, for copies of copies
    std::unordered_set<std::string> verified; // "source mesh key / ordinal" compared in full once
    size_t newMeshes = 0;
    for (const auto& birth : batch.births) {
        std::vector<RasterInstance> looks;
        if (const auto born = bornRows.find(birth.source); born != bornRows.end()) {
            looks = born->second;
        } else if (const auto rows = rowsOf.find(birth.source); rows != rowsOf.end()) {
            for (const uint32_t index : rows->second) looks.push_back(m_rasterInstances[index]);
        }
        std::vector<RasterInstance>& made = bornRows[birth.node];
        for (size_t ordinal = 0; ordinal < birth.meshes.size(); ++ordinal) {
            const auto& mesh = birth.meshes[ordinal];
            if (!mesh || !mesh->geometry) continue;
            RasterInstance row;
            bool found = false;
            for (auto it = looks.begin(); it != looks.end(); ++it) {
                const auto shown = m_rasterMeshes.find(it->meshKey);
                if (shown == m_rasterMeshes.end() ||
                    shown->second.vertexCount != mesh->geometry->get_vertex_count() ||
                    shown->second.indexCount != mesh->geometry->indices.size()) continue;
                const std::string pair = birth.source + '\n' + it->meshKey + '\n' + std::to_string(ordinal);
                if (!verified.count(pair)) {
                    if (!flatRasterMeshMatches(shown->second, *mesh->geometry)) continue;
                    verified.insert(pair);
                }
                row = *it;
                shown->second.spawnShared = true;
                found = true;
                looks.erase(it);
                break;
            }
            const Matrix4x4 transform =
                mesh->transform ? mesh->transform->getFinal() : Matrix4x4::identity();
            if (!found) {
                // Made while running, or its source changed shape in this very frame.
                row = {};
                row.meshKey = "[Raster-Solo]-" + birth.node + "#mesh=" +
                              std::to_string(reinterpret_cast<uintptr_t>(mesh.get()));
                RasterMeshBuffer fresh;
                fresh.spawnOwned = true;
                AABB box;
                if (!uploadFlatRasterMesh(fresh, *mesh->geometry, transform, box)) {
                    SCENE_LOG_WARN("[ViewportRaster] spawn '" + birth.node + "': mesh upload failed");
                    return false;
                }
                m_rasterMeshBBoxes[row.meshKey] = box;
                row.localBBox = box;
                MeshTopologyEdits::sceneAs.insert(row.meshKey);
                m_rasterMeshes[row.meshKey] = std::move(fresh);
                ++newMeshes;
            }
            row.nodeName = birth.node;
            row.transform = transform;
            row.mask = mesh->visible ? RayVisibility::maskForNode(birth.node) : 0;
            row.freeRow = false;
            updateRasterInstanceWorldBBox(row);
            made.push_back(row);
            newRows[row.meshKey].push_back(std::move(row));
        }
    }

    // ── Births take over free rows. Rows freed below are not among them: a row that changes its
    //    object within one frame would show the jump as motion.
    std::unordered_set<std::string> touched;
    bool grown = false;
    for (auto& [key, rows] : newRows) {
        RasterMeshBuffer& mesh = m_rasterMeshes.at(key);
        touched.insert(key);
        size_t next = 0;
        for (const uint32_t index : mesh.instanceIndices) {
            if (next == rows.size()) break;
            if (m_rasterInstances[index].freeRow) m_rasterInstances[index] = std::move(rows[next++]);
        }
        if (next == rows.size()) continue;
        grown = true;
        // A mesh of one object keeps one row: its next life has another mesh.
        const size_t spare = mesh.spawnOwned && !mesh.spawnShared
            ? 0 : LiveWorld::spareRows(mesh.instanceIndices.size(), rows.size() - next);
        RasterInstance empty = rows[next];
        empty.nodeName.clear();
        empty.mask = 0;
        empty.freeRow = true;
        for (; next < rows.size(); ++next) {
            mesh.instanceIndices.push_back(static_cast<uint32_t>(m_rasterInstances.size()));
            m_rasterInstances.push_back(std::move(rows[next]));
        }
        for (size_t i = 0; i < spare; ++i) {
            mesh.instanceIndices.push_back(static_cast<uint32_t>(m_rasterInstances.size()));
            m_rasterInstances.push_back(empty);
        }
    }

    // ── Removals: the row stays, hidden from every pass and from RayFusion.
    for (const std::string& node : batch.gone) {
        for (const uint32_t index : rowsOf[node]) {
            RasterInstance& row = m_rasterInstances[index];
            row.nodeName.clear();
            row.mask = 0;
            row.freeRow = true;
            touched.insert(row.meshKey);
        }
    }

    // An empty owned mesh still costs one indirect draw. Retire it in the removal
    // batch. Shared meshes keep their masked slots for reuse by later births.
    std::vector<std::string> dead;
    for (const auto& [key, mesh] : m_rasterMeshes) {
        if (mesh.spawnOwned && std::all_of(mesh.instanceIndices.begin(), mesh.instanceIndices.end(),
                [&](uint32_t i) { return m_rasterInstances[i].freeRow; })) dead.push_back(key);
    }
    if (!dead.empty()) {
        retireSpawnMeshes(dead);
        const std::unordered_set<std::string> gone(dead.begin(), dead.end());
        std::erase_if(m_rasterInstances, [&](const RasterInstance& row) { return gone.count(row.meshKey) != 0; });
        for (const std::string& key : dead) {
            m_rasterMeshes.erase(key);
            m_rasterMeshBBoxes.erase(key);
            touched.erase(key);
            MeshTopologyEdits::sceneAs.insert(key);
        }
        for (auto& entry : m_rasterMeshes) entry.second.instanceIndices.clear();
        for (uint32_t i = 0; i < static_cast<uint32_t>(m_rasterInstances.size()); ++i) {
            const auto mesh = m_rasterMeshes.find(m_rasterInstances[i].meshKey);
            if (mesh != m_rasterMeshes.end()) mesh->second.instanceIndices.push_back(i);
        }
        m_rasterCullBindingsDirty = true;
        RayFusionScatter::invalidate(); // scatter rows moved
        grown = true;
    }

    if (grown) {
        refreshRasterInstanceLayout();
        markRasterShadowCacheDirty();
    } else {
        for (const std::string& key : touched) uploadRasterInstanceBuffer(m_rasterMeshes.at(key));
    }
    // The wind tables hold the place of every plant.
    if (!grown && std::any_of(touched.begin(), touched.end(), [&](const std::string& key) {
            return m_rasterMeshes.at(key).scatterGroupId != -1; })) {
        drainInteractiveViewportInFlight("spawned_plant");
        m_rasterCullBindingsDirty = true;
    }
    invalidateTargetedTransformIndex();
    m_interactiveViewport.dirty = true;
    m_lastCameraHash = 0;
    if (grown || newMeshes || !batch.gone.empty()) {
        SCENE_LOG_INFO("[ViewportRaster] spawns: +" + std::to_string(batch.births.size()) + " -" +
                       std::to_string(batch.gone.size()) + " objects, +" + std::to_string(newMeshes) +
                       " meshes, source " + (batch.births.empty() ? std::string("-") : batch.births.front().source) +
                       ", table " + std::to_string(m_rasterInstances.size()) + " rows");
    }
    return true;
}

} // namespace Backend
