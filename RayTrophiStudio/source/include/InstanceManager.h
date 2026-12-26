/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          InstanceManager.h
* Author:        Kemal DemirtaÅŸ
* Date:          June 2024
* License:       [License Information - e.g. Proprietary / MIT / etc.]
* =========================================================================
*/
#pragma once

#include "FoliageWindSystem.h"
#include "InstanceGroup.h"
#include "Vegetation/ScatterVisibility.h"
#include <vector>
#include <memory>
#include <functional>
#include <istream>
#include <ostream>
#include <json.hpp>
#include <simdjson.h>
class OptixWrapper;
struct SceneData;
namespace Backend {
class IBackend;
}

// ═══════════════════════════════════════════════════════════════════════════════
// INSTANCE MANAGER - Central manager for all instance groups
// ═══════════════════════════════════════════════════════════════════════════════

class InstanceManager {
public:
    static InstanceManager& getInstance() {
        static InstanceManager instance;
        return instance;
    }
    
    // ─────────────────────────────────────────────────────────────────────────
    // GROUP MANAGEMENT
    // ─────────────────────────────────────────────────────────────────────────
    
    // Create a new instance group from selected mesh
    int createGroup(const std::string& name, const std::string& source_node_name,
                    const std::vector<std::shared_ptr<Triangle>>& source_triangles);
    
    // Delete an instance group
    void deleteGroup(int group_id);
    
    // Get group by ID (nullptr if not found)
    InstanceGroup* getGroup(int group_id);
    const InstanceGroup* getGroup(int group_id) const;
    
    // Get all groups
    std::vector<InstanceGroup>& getGroups() { return groups; }
    const std::vector<InstanceGroup>& getGroups() const { return groups; }
    
    // Find group by name
    InstanceGroup* findGroupByName(const std::string& name);
    
    // ─────────────────────────────────────────────────────────────────────────
    // BRUSH OPERATIONS
    // ─────────────────────────────────────────────────────────────────────────
    
    // Paint instances at a location (returns number added)
    // If 'scene' is provided and the group's target_type == MESH, points will be
    // projected onto the target mesh surface using scene->world.objects.
    int paintInstances(int group_id, const Vec3& center, const Vec3& normal,
                       float brush_radius, float density_multiplier = 1.0f,
                       struct SceneData* scene = nullptr);
    
    // Erase instances in radius (returns number removed)
    int eraseInstances(int group_id, const Vec3& center, float brush_radius);
    
    // Erase ALL groups' instances in radius
    int eraseAllGroupsInRadius(const Vec3& center, float brush_radius);
    
    // ─────────────────────────────────────────────────────────────────────────
    // GPU SYNCHRONIZATION
    // ─────────────────────────────────────────────────────────────────────────
    
    // Before scene/draw preparation. A true result requires a scatter topology refresh.
    bool updateScatterVisibility(const LiveWorld::ChangeLedger& ledger, double now,
                                 bool jumped = false) {
        return visibility.update(groups, ledger, now, jumped);
    }

    // Separate ScatterCursor per raster, RT and habitat consumer.
    const Vegetation::ScatterJournal& scatterEdits() const {
        return visibility.journal();
    }

    uint64_t scatterVisibilityGeneration(uint64_t source) const {
        return visibility.generation(source);
    }

    bool isScatterVisible(const InstanceGroup& group, size_t index) const {
        return visibility.visible(group, index);
    }

    // Update Wind Animation for all groups
    FoliageWindUpdateStats updateWind(float time, SceneData& scene, Backend::IBackend* backend = nullptr);
    
    // Sync all dirty groups to GPU
    void syncToGPU(OptixWrapper* optix);
    
    // Force rebuild of all TLAS instances
    void rebuildAllTLAS(OptixWrapper* optix);
    
    // Mark all groups as needing GPU sync
    void markAllDirty();
    
    // ─────────────────────────────────────────────────────────────────────────
    // STATISTICS
    // ─────────────────────────────────────────────────────────────────────────
    
    size_t getTotalInstanceCount() const;
    size_t getTotalTriangleCount() const;
    size_t getGroupCount() const { return groups.size(); }
    
    // ─────────────────────────────────────────────────────────────────────────
    // CLEANUP
    // ─────────────────────────────────────────────────────────────────────────
    
    void clearAll();
    
    // ─────────────────────────────────────────────────────────────────────────
    // SERIALIZATION
    // ─────────────────────────────────────────────────────────────────────────

    nlohmann::json serialize(std::ostream* binaryOut = nullptr);
    void deserialize(const nlohmann::json& j, SceneData& scene);
    void deserializeFast(simdjson::dom::element el, SceneData& scene);
    void deserializeBinaryInstances(simdjson::dom::element el, std::istream& binaryIn);
    void rebuildSceneObjects(SceneData& scene);
    
private:
    InstanceManager() = default;
    ~InstanceManager() = default;
    InstanceManager(const InstanceManager&) = delete;
    InstanceManager& operator=(const InstanceManager&) = delete;
    
    std::vector<InstanceGroup> groups;
    Vegetation::ScatterVisibility visibility;
    int next_group_id = 1;
    
    // Poisson disk sampling for even distribution
    std::vector<Vec3> generatePoissonPoints(const Vec3& center, float radius, float min_distance,
                                            uint32_t seed, LiveWorld::EntityKey stroke,
                                            int max_attempts = 30);
};

