/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          MaterialManager.h
* Author:        Kemal DemirtaÅŸ
* Date:          June 2024
* License:       [License Information - e.g. Proprietary / MIT / etc.]
* =========================================================================
*/
#ifndef MATERIAL_MANAGER_H
#define MATERIAL_MANAGER_H

#include <vector>
#include <cstdint>
#include <unordered_map>
#include <string>
#include <memory>
#include <mutex>
#include "Material.h"
#include "json.hpp"

// Serialization version - increment when format changes
// v1: Initial material serialization
// v2: PrincipledBSDF selected UV set
// v3: PrincipledBSDF UV transform block (scale/offset/rotation/tiling/wrap)
static constexpr int MATERIAL_SERIALIZATION_VERSION = 3;

/**
 * @brief Centralized material management for memory optimization.
 * 
 * This class replaces per-triangle material pointers with material IDs,
 * reducing memory usage from ~72 bytes (shared_ptr + GpuMaterial ptr + string)
 * to 2 bytes (uint16_t ID) per triangle.
 */
class MaterialManager {
public:
    static constexpr uint16_t INVALID_MATERIAL_ID = 0xFFFF;
    static constexpr size_t MAX_MATERIALS = 65535;

    static MaterialManager& getInstance() {
        static MaterialManager instance;
        return instance;
    }

    // Prevent copying
    MaterialManager(const MaterialManager&) = delete;
    MaterialManager& operator=(const MaterialManager&) = delete;

    /**
     * @brief Register a material and get its ID
     * @param name Material name (for lookup)
     * @param mat Material shared pointer
     * @return Material ID (0-65534), or INVALID_MATERIAL_ID if full
     */
    uint16_t addMaterial(const std::string& name, std::shared_ptr<Material> mat);
    /// Create a distinct asset, assigning a deterministic unique name and
    /// keeping Material::materialName and the registry key identical.
    uint16_t addUniqueMaterial(const std::string& baseName, std::shared_ptr<Material> mat);

    /**
     * @brief Get material ID by name
     * @param name Material name
     * @return Material ID, or INVALID_MATERIAL_ID if not found
     */
    uint16_t getMaterialID(const std::string& name) const;

    /**
     * @brief Get material by ID
     * @param id Material ID
     * @return Raw pointer to material (not owning), nullptr if invalid
     */
    Material* getMaterial(uint16_t id) const;

    /**
     * @brief Get shared_ptr to material by ID
     * @param id Material ID
     * @return Shared pointer to material
     */
    std::shared_ptr<Material> getMaterialShared(uint16_t id) const;

    /**
     * @brief Get or create material ID
     * @param name Material name
     * @param mat Material to add if not exists
     * @return Material ID
     */
    uint16_t getOrCreateMaterialID(const std::string& name,
                                   std::shared_ptr<Material> mat,
                                   bool refreshImportedMaps = false);

    /**
     * @brief Check if material exists
     * @param name Material name
     * @return true if exists
     */
    bool hasMaterial(const std::string& name) const;

    /**
     * @brief Get total material count
     */
    size_t getMaterialCount() const { return materials.size(); }

    /**
     * @brief Clear all materials (use with caution)
     */
    void clear();
    // Replace retired slots in place. Never renumber IDs stored in scene DNA.
    bool retireUnused(const std::vector<uint16_t>& ids, uint64_t expectedGeneration);

    /**
     * @brief Monotonic id of the current registry population.
     *
     * Bumped by clear() -- which deserialize() also calls, so it covers every
     * project open as well as New Project. A material ID only means anything
     * within one generation; anything that CACHES resolved IDs across a scene
     * change (foliage asset geometry, for one) must record the generation it
     * resolved under and reload when it no longer matches. Without that the
     * stale IDs still index a live table, so the failure is silent.
     */
    uint64_t generation() const {
        std::lock_guard<std::mutex> lock(mutex);
        return registry_generation;
    }

    /**
     * @brief Serialize all materials to JSON
     * @param sceneDir Directory to save material data (for relative texture paths)
     * @return JSON object containing all materials
     */
    nlohmann::json serialize(const std::string& sceneDir) const;
    
    /**
     * @brief Deserialize materials from JSON
     * @param data JSON object containing material data
     * @param sceneDir Directory where material data is stored (for resolving texture paths)
     */
    void deserialize(const nlohmann::json& data, const std::string& sceneDir);
    
    /**
     * @brief Get all materials (for serialization/debugging)
     */
    const std::vector<std::shared_ptr<Material>>& getAllMaterials() const { return materials; }
    
    /**
     * @brief Get material name by ID
     * @param id Material ID
     * @return Material name, or empty string if not found
     */
    std::string getMaterialName(uint16_t id) const;
    
    /**
     * @brief Sync gpuMaterial pointers for all PrincipledBSDF materials
     * This should be called after deserialize to ensure GPU rendering works correctly.
     */
    void syncAllGpuMaterials();

private:
    MaterialManager() = default;
    
    // Internal version without lock - called from deserialize which already holds mutex
    void syncAllGpuMaterials_internal();

    std::vector<std::shared_ptr<Material>> materials;
    std::unordered_map<std::string, uint16_t> nameToID;
    uint64_t registry_generation = 1;
    mutable std::mutex mutex;
};

#endif // MATERIAL_MANAGER_H

