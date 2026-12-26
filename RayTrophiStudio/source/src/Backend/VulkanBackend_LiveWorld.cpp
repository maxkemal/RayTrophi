// What the living world changes in the Vulkan copies of the scene while it runs (packages P2 and
// W3 of docs/dev/LIVING_WORLD_WORK_PACKAGES.md): plants that disappear and return, and objects
// born or removed in the ray traced copy. The raster half of the latter is Viewport/RasterSpawns.
#include "Backend/VulkanBackend.h"

#include "Backend/MeshTopologyEdits.h"
#include "Backend/ObjectRayVisibility.h"
#include "DNA/GeometryDetail.h"
#include "InstanceManager.h"
#include "PerfProfile.h"
#include "../Viewport/RayFusionScatterRevision.h"
#include "Transform.h"
#include "TriangleMesh.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Backend {

// VulkanBackend.cpp: geometry table (binding 4) and instance table (binding 5) of the RT shaders.
void refreshVulkanRtLookupBindings(VulkanRT::VulkanDevice* device,
                                   const std::vector<VulkanRT::TLASInstance>& instances);

namespace {

using GroupsById = std::unordered_map<int, const InstanceGroup*>;

GroupsById groupsById() {
    GroupsById groups;
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (!group.instances.empty()) groups.emplace(group.id, &group);
    }
    return groups;
}

// The plants to look at again since `cursor` (V1). It only selects rows: what a plant shows is
// still read from the InstanceManager, so a replayed or outdated entry cannot write a wrong mask.
struct EditedPlants {
    std::unordered_map<int, std::vector<size_t>> slots; // sorted
    bool all = true;

    explicit EditedPlants(Vegetation::ScatterCursor& cursor) {
        all = InstanceManager::getInstance().scatterEdits().read(
            cursor, [&](const Vegetation::ScatterEdit& e) { slots[e.group_id].push_back(e.index); });
        for (auto& [group, list] : slots) std::sort(list.begin(), list.end());
    }
    bool contains(int group, size_t slot) const {
        if (all) return true;
        const auto it = slots.find(group);
        return it != slots.end() && std::binary_search(it->second.begin(), it->second.end(), slot);
    }
};

bool hasNoSize(const InstanceTransform& t) {
    return t.scale.x == 0.0f && t.scale.y == 0.0f && t.scale.z == 0.0f;
}

template<class T>
bool sameAttribute(const DNA::GeometryDetail& a, const DNA::GeometryDetail& b, const char* name) {
    const T* x = a.get_attribute_data<T>(name);
    const T* y = b.get_attribute_data<T>(name);
    // Bits, not values: a NaN equals itself here.
    return (!x && !y) || (x && y && std::memcmp(x, y, a.get_vertex_count() * sizeof(T)) == 0);
}

// Everything the RT build of a mesh reads in its bind space. A copy that differs gets its own.
bool sameRtGeometry(const TriangleMesh& a, const TriangleMesh& b) {
    if (&a == &b) return true;
    if (!a.geometry || !b.geometry ||
        a.geometry->get_vertex_count() != b.geometry->get_vertex_count() ||
        a.geometry->indices != b.geometry->indices || a.material_attribs != b.material_attribs) return false;
    const auto &x = *a.geometry, &y = *b.geometry;
    return sameAttribute<Vec3>(x, y, "P_orig") && sameAttribute<Vec3>(x, y, "N_orig") &&
           (x.get_attribute_data<Vec3>("P_orig") || sameAttribute<Vec3>(x, y, "P")) &&
           (x.get_attribute_data<Vec3>("N_orig") || sameAttribute<Vec3>(x, y, "N")) &&
           sameAttribute<Vec2>(x, y, "uv") && sameAttribute<uint16_t>(x, y, "materialID");
}

std::string directMeshKey(const std::string& node, const TriangleMesh* mesh) {
    return "[DirectMesh]-" + node + "-" + std::to_string(reinterpret_cast<uintptr_t>(mesh));
}

} // namespace

bool VulkanBackendAdapter::applyRasterScatterVisibility() {
    RTPERF_SCOPE("raster.scatter_visibility");
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!m_device || !m_device->isInitialized() || m_rasterMeshes.empty()) return false;
    const auto& manager = InstanceManager::getInstance();
    const GroupsById groups = groupsById();
    Vegetation::ScatterCursor cursor = m_rasterScatterCursor;
    const EditedPlants edited(cursor);
    std::unordered_set<std::string> touched;
    for (RasterInstance& row : m_rasterInstances) {
        if (row.scatterGroupId < 0 || row.simPoolSlot ||
            !edited.contains(row.scatterGroupId, row.scatterInstanceIndex)) continue;
        const auto group = groups.find(row.scatterGroupId);
        // The table is older than the scatter: it has to be laid out again.
        if (group == groups.end() || row.scatterInstanceIndex >= group->second->instances.size()) return false;
        const bool shown = !hasNoSize(group->second->instances[row.scatterInstanceIndex]) &&
                           manager.isScatterVisible(*group->second, row.scatterInstanceIndex);
        const uint8_t mask = shown ? row.shownMask : 0;
        if (mask == row.mask) continue;
        RayFusionScatter::changed(row);
        row.mask = mask;
        touched.insert(row.meshKey);
    }
    m_rasterScatterCursor = cursor;
    if (touched.empty()) return true;
    if (!(m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf && m_rasterGlobalInstBuf->isReady())) {
        m_device->waitIdle();
    }
    for (const std::string& key : touched) {
        const auto mesh = m_rasterMeshes.find(key);
        if (mesh != m_rasterMeshes.end()) uploadRasterInstanceBuffer(mesh->second);
    }
    m_interactiveViewport.dirty = true;
    m_lastCameraHash = 0;
    return true;
}

bool VulkanBackendAdapter::syncRtScatterMirror() {
    const auto& manager = InstanceManager::getInstance();
    const GroupsById groups = groupsById();
    // Behind the wind every transform is old, not only those of the edited plants.
    EditedPlants edited(m_rtScatterCursor);
    edited.all |= m_gpuInstanceCpuMirrorStale;
    bool changed = false;
    for (auto& row : m_vkInstances) {
        if (row.scatterGroupId < 0 || row.scatterInstanceIndex == UINT32_MAX ||
            !edited.contains(row.scatterGroupId, row.scatterInstanceIndex)) continue;
        const auto group = groups.find(row.scatterGroupId);
        if (group == groups.end() || row.scatterInstanceIndex >= group->second->instances.size()) continue;
        const InstanceTransform& plant = group->second->instances[row.scatterInstanceIndex];
        // createTLAS() parks a transform that cannot be inverted; the mask must not show it there.
        const uint8_t mask = hasNoSize(plant) || !manager.isScatterVisible(*group->second, row.scatterInstanceIndex)
            ? 0 : group->second->transient ? 0x04 : 0xFF;
        changed |= mask != row.mask;
        row.mask = mask;
        // Wind moves plants on the GPU and leaves this copy behind.
        if (m_gpuInstanceCpuMirrorStale && mask) row.transform = plant.toMatrix() * row.scatterSourceTransform;
    }
    m_gpuInstanceCpuMirrorStale = false;
    m_gpuInstanceUpdatePending = false; // its rows are those of the old table
    return changed;
}

void VulkanBackendAdapter::rebuildInstanceSyncCache() {
    m_instance_sync_cache.clear();
    for (size_t i = 0; i < m_instanceSources.size(); ++i) {
        if (m_instanceSources[i]) m_instance_sync_cache.push_back({static_cast<int>(i), m_instanceSources[i]});
    }
    m_topology_dirty = false;
    invalidateTargetedTransformIndex();
}

void VulkanBackendAdapter::publishRtInstances(bool newMeshes) {
    refreshMaterialStateFieldInstances();
    auto merged = m_vkInstances;
    merged.insert(merged.end(), m_hairVkInstances.begin(), m_hairVkInstances.end());
    m_device->updateTLAS(merged);
    if (newMeshes) m_motionHistory.invalidate();
    refreshVulkanRtLookupBindings(m_device.get(), m_vkInstances);
    resetAccumulation();
}

bool VulkanBackendAdapter::applyRtScatterVisibility() {
    RTPERF_SCOPE("accel.vulkan_rt.scatter_visibility");
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!m_device || !m_device->isInitialized() || !m_device->hasHardwareRT() || m_vkInstances.empty()) return false;
    const bool wasStale = m_gpuInstanceCpuMirrorStale;
    if (!syncRtScatterMirror() && !wasStale) return true;
    m_device->waitIdle();
    publishRtInstances(false);
    return true;
}

// Gives `mesh` a BLAS of its own: a slot whose object left, or a new one in front of the hair,
// which owns the tail of the list.
uint32_t VulkanBackendAdapter::uploadSpawnedBlas(TriangleMesh* mesh, const std::string& key) {
    auto& list = m_device->m_blasList;
    m_meshRegistry.erase(key);
    const uint32_t tail = uploadTriangleMeshIndexed(mesh, key, /*useOriginalSpace=*/true);
    if (tail == UINT32_MAX || size_t(tail) + 1 != list.size()) return UINT32_MAX;
    uint32_t slot = tail;
    if (!m_rtFreeBlas.empty()) {
        slot = m_rtFreeBlas.back();
        m_rtFreeBlas.pop_back();
        VulkanRT::AccelStructHandle old = list[slot];
        list[slot] = list.back();
        list.pop_back();
        // Normals, uvs, indices and the rest are views into vertexBuffer.
        if (old.accel) m_device->fpDestroyAccelerationStructureKHR(m_device->m_device, old.accel, nullptr);
        if (old.buffer.buffer) m_device->destroyBuffer(old.buffer);
        if (old.vertexBuffer.buffer) m_device->destroyBuffer(old.vertexBuffer);
        if (old.skinScratchBuffer.buffer) m_device->destroyBuffer(old.skinScratchBuffer);
    } else if (!m_hairVkInstances.empty()) {
        for (const auto& hair : m_hairVkInstances) slot = (std::min)(slot, hair.blasIndex);
        std::rotate(list.begin() + slot, list.begin() + tail, list.end());
        for (auto& hair : m_hairVkInstances) ++hair.blasIndex;
        m_meshBlasCount = slot + 1u;
    } else {
        m_meshBlasCount = static_cast<uint32_t>(list.size());
    }
    if (slot != tail) {
        const auto move = [&](auto& map) {
            auto entry = map.extract(tail);
            map.erase(slot);
            if (entry) entry.key() = slot, map.insert(std::move(entry));
        };
        move(m_blasMaterialIds);
        move(m_soloBlasIndexedMesh);
        move(m_blasBuiltNonOpaque);
        move(m_blasMaterialBounds);
        m_meshRegistry[key] = slot;
    }
    if (m_blasRefitMirrorIndex == slot) m_blasRefitMirrorIndex = UINT32_MAX;
    m_rtSpawnedBlas.insert(slot);
    return slot;
}

bool VulkanBackendAdapter::rtBlasServesOthers(uint32_t blasIndex) {
    if (!m_rtSharedBlas.count(blasIndex)) return false;
    const auto users = std::count_if(m_vkInstances.begin(), m_vkInstances.end(), [&](const auto& row) {
        return row.blasIndex == blasIndex && !row.freeRow && row.scatterGroupId < 0;
    });
    if (users > 1) return true;
    m_rtSharedBlas.erase(blasIndex);
    return false;
}

bool VulkanBackendAdapter::applyRtSpawns(const LiveWorld::SpawnChanges::Batch& batch,
                                         const std::vector<std::shared_ptr<Hittable>>& objects) {
    RTPERF_SCOPE("accel.vulkan_rt.spawns");
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!m_device || !m_device->isInitialized() || !m_device->hasHardwareRT() || m_vkInstances.empty() ||
        m_instanceSources.size() != m_vkInstances.size() || !MeshTopologyEdits::rt.empty()) return false;
    m_device->waitIdle();
    syncRtScatterMirror();

    // One look at the table: the rows of every source and of everything that left.
    struct Look { uint32_t row; std::shared_ptr<TriangleMesh> mesh; };
    std::unordered_map<std::string, std::vector<Look>> looksOf;
    for (const auto& birth : batch.births) {
        if (!birth.source.empty()) looksOf[birth.source];
    }
    for (const std::string& node : batch.gone) looksOf[node];
    std::vector<uint32_t> freeRows;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_vkInstances.size()); ++i) {
        if (m_vkInstances[i].freeRow) freeRows.push_back(i);
        if (!m_instanceSources[i]) continue;
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(m_instanceSources[i]);
        if (!mesh) continue;
        if (const auto it = looksOf.find(mesh->nodeName); it != looksOf.end()) it->second.push_back({i, std::move(mesh)});
    }

    // ── Births. A copy costs one row; it is traced from the buffers of its source.
    size_t newMeshes = 0;
    std::unordered_map<std::string, std::unordered_set<uint64_t>> verified; // rows compared in full once
    for (const auto& birth : batch.births) {
        const auto found = looksOf.find(birth.source);
        std::vector<Look> looks = found != looksOf.end() ? found->second : std::vector<Look>{};
        std::vector<Look> made;
        for (size_t ordinal = 0; ordinal < birth.meshes.size(); ++ordinal) {
            const auto& mesh = birth.meshes[ordinal];
            if (!mesh || !mesh->geometry || mesh->geometry->indices.empty()) continue;
            VulkanRT::TLASInstance row;
            bool shared = false;
            for (auto it = looks.begin(); it != looks.end(); ++it) {
                auto& known = verified[birth.source];
                const uint64_t pair = (uint64_t(it->row) << 32) | uint32_t(ordinal);
                if (!known.count(pair)) {
                    if (!sameRtGeometry(*it->mesh, *mesh)) continue;
                    known.insert(pair);
                }
                row = m_vkInstances[it->row];
                m_rtSharedBlas.insert(row.blasIndex);
                shared = true;
                looks.erase(it);
                break;
            }
            if (!shared) {
                row.blasIndex = uploadSpawnedBlas(mesh.get(), directMeshKey(birth.node, mesh.get()));
                if (row.blasIndex == UINT32_MAX) {
                    SCENE_LOG_WARN("[Vulkan] spawn '" + birth.node + "': mesh upload failed");
                    return false;
                }
                const auto ids = m_blasMaterialIds.find(row.blasIndex);
                row.materialIndex = ids != m_blasMaterialIds.end() && !ids->second.empty() ? ids->second.front() : 0u;
                ++newMeshes;
            }
            row.transform = mesh->transform ? mesh->transform->getFinal() : Matrix4x4::identity();
            row.mask = mesh->visible ? RayVisibility::maskForNode(birth.node) : 0;
            row.freeRow = false;
            uint32_t index = static_cast<uint32_t>(m_vkInstances.size());
            if (freeRows.empty()) {
                m_vkInstances.push_back(row);
                m_instanceSources.push_back(mesh);
            } else {
                index = freeRows.back();
                freeRows.pop_back();
                m_vkInstances[index] = row;
                m_instanceSources[index] = mesh;
            }
            made.push_back({index, mesh});
        }
        looksOf[birth.node] = std::move(made); // copies of copies, and a birth that leaves again
    }

    // ── Removals. The row stays, masked from every ray, until the next birth takes it: water and
    //    particle spheres remember their place in this table.
    std::unordered_set<uint32_t> left;
    for (const std::string& node : batch.gone) {
        for (const Look& look : looksOf[node]) {
            auto& row = m_vkInstances[look.row];
            left.insert(row.blasIndex);
            m_meshRegistry.erase(directMeshKey(node, look.mesh.get()));
            const auto refit = m_soloBlasIndexedMesh.find(row.blasIndex);
            if (refit != m_soloBlasIndexedMesh.end() && refit->second.mesh == look.mesh.get()) {
                m_soloBlasIndexedMesh.erase(refit); // a plain pointer to a mesh that goes away
            }
            row.mask = 0;
            row.freeRow = true;
            m_instanceSources[look.row] = nullptr;
        }
    }
    if (!left.empty()) {
        for (const auto& row : m_vkInstances) {
            if (!row.freeRow) left.erase(row.blasIndex);
        }
        for (const uint32_t blas : left) {
            m_rtSharedBlas.erase(blas);
            // Its buffers stay until the next new mesh needs the slot.
            if (m_rtSpawnedBlas.erase(blas)) m_rtFreeBlas.push_back(blas);
        }
    }

    m_lastObjects = objects;
    rebuildInstanceSyncCache();
    publishRtInstances(newMeshes != 0);
    SCENE_LOG_INFO("[Vulkan] spawns: +" + std::to_string(batch.births.size()) + " -" +
                   std::to_string(batch.gone.size()) + " objects, +" + std::to_string(newMeshes) +
                   " meshes, table " + std::to_string(m_vkInstances.size()) + " rows");
    return true;
}

} // namespace Backend
