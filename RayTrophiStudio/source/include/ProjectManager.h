/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          ProjectManager.h
* Author:        Kemal DemirtaÅŸ
* Date:          June 2024
* License:       [License Information - e.g. Proprietary / MIT / etc.]
* =========================================================================
*/
#pragma once

#include "ProjectData.h"
#include "scene_data.h"
#include "Camera.h"
#include "Light.h"
#include "json.hpp"
#include <string>
#include <vector>
#include <functional>
#include <fstream>
#include <istream>
#include <unordered_map>
#include <atomic>
#include <mutex>

// TextureType enum forward declaration (defined in Texture.h)
enum class TextureType;

// Forward declarations
class Renderer;
namespace raytrophi::templates { struct TemplateRecipeStage; }
class OptixWrapper;
namespace Backend { class IBackend; }

// ============================================================================
// RayTrophi Project Manager
// Handles .rtp package creation, loading, and asset management
// ============================================================================

class ProjectManager {
public:
    // Singleton access
    static ProjectManager& getInstance() {
        static ProjectManager instance;
        return instance;
    }
    
    // ========================================================================
    // Project Lifecycle
    // ========================================================================
    
    // Create a new empty project.
    // defer_backend_reset: when true, skip the early renderer.rebuildBackendGeometry()
    // call on the render backend. The caller (openProject) is responsible for driving
    // the full rebuild after the new scene finishes loading, so the early empty-scene
    // rebuild is wasted work for foliage-heavy projects.
    void newProject(SceneData& scene, Renderer& renderer, bool defer_backend_reset = false);
    
    // Save current project to .rtp file (NEW: includes geometry, lights, cameras)
    // Returns true on success
    bool saveProject(const std::string& filepath, SceneData& scene, RenderSettings& settings, Renderer& renderer,
                     std::function<void(int, const std::string&)> progress_callback = nullptr);
    
    // Save without dialog if path already known
    bool saveProject(SceneData& scene, RenderSettings& settings, Renderer& renderer,
                     std::function<void(int, const std::string&)> progress_callback = nullptr);

    // Writes a recovery COPY (autosave). The project's identity - current
    // path, name, recent list, modified flag - and every texture's save-dirty
    // flag are left exactly as they were, so a Ctrl+S issued while it runs, or
    // after it, still targets the user's file with the user's pending edits.
    bool saveProjectCopy(const std::string& filepath, SceneData& scene, RenderSettings& settings,
                         Renderer& renderer);

    // Write a staged recipe to a new RTP without reading the live scene's authored state.
    bool writeGeneratedProject(const std::filesystem::path &path,
                               const raytrophi::templates::TemplateRecipeStage &staged,
                               nlohmann::json metadata, nlohmann::json shared,
                               std::string &error);

    // Every save variant is serialized on one mutex: a background Ctrl+S and
    // a background autosave share the texture-reuse index and the scene.
    bool isSaveInProgress() const { return save_in_progress_.load(std::memory_order_acquire); }
    
    // Synchronize ProjectData with live SceneData (Captures moves, deletes, etc.)
    void syncProjectToScene(SceneData& scene);
    
    // The async Player reader receives a scene already reset on the render thread.
    // All other callers retain the normal reset after validating the package.
    enum class SceneReset { OnOpen, AlreadyResetOnMainThread };
    bool openProject(const std::string& filepath, SceneData& scene, 
                     RenderSettings& settings, Renderer& renderer, Backend::IBackend* backend,
                     std::function<void(int, const std::string&)> progress_callback = nullptr,
                     SceneReset reset = SceneReset::OnOpen);
    
    // ========================================================================
    // Asset Import (adds to current project, doesn't clear scene)
    // ========================================================================
    
    // Import a 3D model file into the project
    // Copies file to package, loads geometry, adds to scene
    bool importModel(const std::string& filepath, SceneData& scene,
                     Renderer& renderer, Backend::IBackend* backend,
                     std::function<void(int, const std::string&)> progress_callback = nullptr,
                     bool rebuild = true);
    
    // Import a texture file into the project
    bool importTexture(const std::string& filepath);
    
    // ========================================================================
    // Procedural Object Management
    // ========================================================================
    
    // Add a procedural object (Cube, Plane, etc.)
    uint64_t addProceduralObject(ProceduralMeshType type, const std::string& name,
                                 const Matrix4x4& transform, SceneData& scene,
                                 Renderer& renderer, Backend::IBackend* backend);
    
    // Remove procedural object by ID
    bool removeProceduralObject(uint64_t id, SceneData& scene);
    
    // ========================================================================
    // Accessors
    // ========================================================================
    
    ProjectData& getProjectData() { return g_project; }
    const ProjectData& getProjectData() const { return g_project; }
    
    bool hasUnsavedChanges() const { return g_project.is_modified; }
    std::string getProjectName() const { return g_project.project_name; }
    std::string getCurrentFilePath() const { return g_project.current_file_path; }
    
    // Mark project as modified (triggers "unsaved changes" prompt)
    void markModified() { g_project.is_modified = true; }
    
    // ========================================================================
    // Package Utilities
    // ========================================================================
    
    // Extract a file from current .rtp package to memory
    std::vector<uint8_t> extractFileFromPackage(const std::string& internal_path);
    
    // Check if a file exists in current package
    bool fileExistsInPackage(const std::string& internal_path);
    
private:
    ProjectManager() = default;
    ~ProjectManager() = default;
    ProjectManager(const ProjectManager&) = delete;
    ProjectManager& operator=(const ProjectManager&) = delete;
    
    // Internal helpers
    std::string generatePackagePath(const std::string& original_path, const std::string& folder, uint64_t id);
    bool writeZipPackage(const std::string& filepath);
    bool readZipPackage(const std::string& filepath);
    
    // ========================================================================
    // Geometry Serialization (Self-Contained Project)
    // ========================================================================
    
    // Write all scene geometry to binary file
    bool writeGeometryBinary(std::ofstream& out,
                             const std::vector<std::shared_ptr<Hittable>>& objects,
                             nlohmann::json& prefabSources);
    
    // Read geometry from binary file and recreate scene objects
    bool readGeometryBinary(std::istream& in, SceneData& scene,
                            const nlohmann::json& prefabSources);
    
    // ========================================================================
    // Component Serialization
    // ========================================================================
    
    // Serialize lights to JSON
    nlohmann::json serializeLights(const std::vector<std::shared_ptr<Light>>& lights);
    void deserializeLights(const nlohmann::json& j, std::vector<std::shared_ptr<Light>>& lights);
    
    // Serialize cameras to JSON
    nlohmann::json serializeCameras(const std::vector<std::shared_ptr<Camera>>& cameras, size_t active_index);
    void deserializeCameras(const nlohmann::json& j, SceneData& scene);
    
    // Serialize render settings
    nlohmann::json serializeRenderSettings(const RenderSettings& settings);
    void deserializeRenderSettings(const nlohmann::json& j, RenderSettings& settings);
    
    // Serialize VDB Volumes
    nlohmann::json serializeVDBVolumes(const std::vector<std::shared_ptr<VDBVolume>>& vdb_volumes);
    void deserializeVDBVolumes(const nlohmann::json& j, SceneData& scene);

    // Serialize textures (with embed option). `extra_textures` carries textures that no
    // material slot references — today the material node graphs' Image Texture nodes,
    // whose texture only reaches a slot through a manipulation node and would otherwise
    // never be written into the project at all.
    nlohmann::json serializeTextures(std::ofstream& bin_out, bool embed_textures,
                                     const std::vector<std::shared_ptr<Texture>>& extra_textures = {});
    void deserializeTextures(const nlohmann::json& j, std::istream& bin_in, const std::string& project_dir);

    // Serialize Gas Volumes
    nlohmann::json serializeGasVolumes(const std::vector<std::shared_ptr<GasVolume>>& gas_volumes);
    void deserializeGasVolumes(const nlohmann::json& j, SceneData& scene);

    // Serialize Force Fields
    nlohmann::json serializeForceFields(const Physics::ForceFieldManager& ffm);
    void deserializeForceFields(const nlohmann::json& j, SceneData& scene);

    // Serialize particle simulation descriptors
    nlohmann::json serializeParticleSimulation(const SceneData& scene);
    void deserializeParticleSimulation(const nlohmann::json& j, SceneData& scene);

    // Serialize rigid body descriptors
    nlohmann::json serializeRigidBodies(const SceneData& scene);
    void deserializeRigidBodies(const nlohmann::json& j, SceneData& scene);
    
    // Temporary storage for package contents during editing
    struct PackageFile {
        std::string path;
        std::vector<uint8_t> data;
    };
    std::vector<PackageFile> m_package_files;
    
    // ========================================================================
    // Embedded Texture Cache - stores texture binary data in memory
    // Avoids writing temp files to disk when loading embedded textures
    // ========================================================================
public:
    struct EmbeddedTextureData {
        std::vector<char> data;
        TextureType type;
    };
    std::unordered_map<std::string, EmbeddedTextureData> m_embedded_texture_cache;
    // Maps original embedded name (e.g. "embedded_0") -> resolved local disk path
    // Populated during deserializeTextures for ProjectLocal-saved textures
    std::unordered_map<std::string, std::string> m_texture_path_remap;

    // Get embedded texture data by name (returns nullptr if not found)
    const EmbeddedTextureData* getEmbeddedTexture(const std::string& name) const {
        auto it = m_embedded_texture_cache.find(name);
        return (it != m_embedded_texture_cache.end()) ? &it->second : nullptr;
    }

    // Get remapped disk path for an originally-embedded texture (returns nullptr if not found)
    const std::string* getTexturePathRemap(const std::string& original_name) const {
        auto it = m_texture_path_remap.find(original_name);
        return (it != m_texture_path_remap.end()) ? &it->second : nullptr;
    }

    // Clear embedded texture cache (call on new/open project)
    void clearEmbeddedTextureCache() {
        m_embedded_texture_cache.clear();
        m_texture_path_remap.clear();
    }
    
private:
    
public:
    // ========================================================================
    // Project Save Settings
    // ========================================================================
    enum class TextureStorageMode {
        Embedded = 0,
        ProjectLocal = 1,
        KeepOriginalPaths = 2
    };

    struct SaveSettings {
        TextureStorageMode texture_storage_mode = TextureStorageMode::Embedded;
        bool embed_missing_only = false;   // Embed all textures, not just missing ones
        bool save_geometry = true;         // Save scene geometry (for self-contained)
    };
    SaveSettings save_settings;

private:
    bool saveProjectImpl(const std::string& filepath, SceneData& scene, RenderSettings& settings,
                         Renderer& renderer,
                         std::function<void(int, const std::string&)> progress_callback,
                         bool as_copy);

    std::mutex save_mutex_;
    std::atomic<bool> save_in_progress_{false};
    // Valid only while save_mutex_ is held.
    // ★★★ active_save_as_copy_ keeps texture save-dirty flags: the flag means
    //   "differs from the USER's project file", and the save path reuses the
    //   previous .bin bytes of any texture that is not dirty. A copy clearing
    //   it would let the next Ctrl+S copy the pre-edit bytes back out of the
    //   user's .bin - a painted texture lost with no error.
    bool active_save_as_copy_ = false;
    std::string active_save_path_;
};

// Convenience macro
#define g_ProjectManager ProjectManager::getInstance()

