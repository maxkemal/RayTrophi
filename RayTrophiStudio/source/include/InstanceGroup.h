/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          InstanceGroup.h
* Author:        Kemal DemirtaÅŸ
* Date:          June 2024
* License:       [License Information - e.g. Proprietary / MIT / etc.]
* =========================================================================
*/
#pragma once

#include "Vec3.h"
#include "LiveWorld/EntityKey.h"
#include "Matrix4x4.h"
#include "AABB.h"
#include "Viewport/LocalShadowInvalidation.h"
#include "Viewport/ScatterShadowPolicy.h"
#include "Viewport/ScatterLod.h"
#include <vector>
#include <string>
#include <memory>
#include <cstdint>

class Triangle;
class TriangleMesh;
class Hittable; // Forward declaration
struct TerrainObject;

// ═══════════════════════════════════════════════════════════════════════════════
// INSTANCE GROUP - Represents a group of instanced objects (e.g., grass, trees)
// ═══════════════════════════════════════════════════════════════════════════════

struct InstanceTransform {
    Vec3 position;
    Vec3 rotation;  // Euler angles (degrees)
    Vec3 scale;
    
    InstanceTransform() : position(0), rotation(0), scale(1) {}
    InstanceTransform(const Vec3& pos, const Vec3& rot, const Vec3& scl)
        : position(pos), rotation(rot), scale(scl) {}
    
    // Convert to 4x4 matrix
    Matrix4x4 toMatrix() const;

    // ★ EXACT inverse of toMatrix(). It lives beside it ON PURPOSE: toMatrix uses
    // a Y*X*Z Euler order and scales the matrix ROWS, which is neither what
    // Matrix4x4::decompose() assumes (Z*Y*X, column scaling) nor what
    // Quaternion::toEuler() returns (radians, a third order). Reconstructing this
    // triple anywhere else means re-deriving that convention from the entries,
    // and a wrong Euler order does not fail — it produces a plausible pose.
    static InstanceTransform fromMatrix(const Matrix4x4& m);
    
    // Multi-Source Support
    int source_index = 0;
    // Optional object-space linear correction for authored affine transforms.
    // Identity for procedural scatter. Position and interactive TRS remain editable.
    std::shared_ptr<const Matrix4x4> local_correction;
};

// ═══════════════════════════════════════════════════════════════════════════════
// SCATTER SOURCE - A single mesh that can be scattered with a weight
// ═══════════════════════════════════════════════════════════════════════════════

struct ScatterSource {
    std::string name;                               // Source name (mesh node name)
    // Optional portable Asset Library identity. Empty means this source came
    // from a scene object (legacy/current manual scatter workflow).
    std::string asset_id;
    std::string asset_relative_path;
    bool asset_origin = false; // sidecar placementPivot.mode, derived on library load
    // Canonical source geometry. Flat scene objects stay O(mesh-count) here;
    // `triangles` is retained only for legacy triangle-soup projects.
    std::vector<std::shared_ptr<TriangleMesh>> flat_meshes;
    std::vector<std::shared_ptr<Triangle>> triangles;
    Vec3 mesh_center;                               // Pre-computed center
    float weight = 1.0f;                            // Selection probability weight (0.0 - 1.0)
    
    // Runtime Instancing Data
    std::shared_ptr<Hittable> bvh; 
    std::shared_ptr<std::vector<std::shared_ptr<Triangle>>> centered_triangles_ptr;
    AABB local_bbox;
    bool has_local_bbox = false;
    float base_radius = 0.0f;                       // Widest reach of the lowest part, at scale 1
    
    // Per-Source Appearance Settings
    struct SourceSettings {
        float scale_min = 0.8f;
        float scale_max = 1.2f;
        float rotation_random_y = 360.0f;
        float rotation_random_xz = 5.0f;
        float y_offset_min = 0.0f;
        float y_offset_max = 0.0f;
        bool align_to_normal = true;
        float normal_influence = 0.8f;
        float wind_strength_scale = 1.0f;
        float wind_speed_scale = 1.0f;
        float wind_turbulence_scale = 1.0f;
        float wind_bend_limit_scale = 1.0f;
        float wind_phase_offset = 0.0f;
    };
    SourceSettings settings;

    ScatterSource() = default;
    ScatterSource(const std::string& n, const std::vector<std::shared_ptr<Triangle>>& tris);
    ScatterSource(const std::string& n, const std::vector<std::shared_ptr<TriangleMesh>>& meshes);

    void computeCenter();                           // Calculate mesh center from triangles
    size_t sourceTriangleCount() const;
};

// ═══════════════════════════════════════════════════════════════════════════════
// MESH SURFACE SAMPLER - Area-weighted uniform sampling on arbitrary mesh
// ═══════════════════════════════════════════════════════════════════════════════
// Usage:
//   MeshSurfaceSampler mss;
//   mss.build(triangles);
//   auto s = mss.sample(seed, candidate);   // s.position, s.normal
// ─────────────────────────────────────────────────────────────────────────────
// normal_influence in BrushSettings controls orientation:
//   0.0 = always world-up  (buildings, large rocks)
//   1.0 = full face normal (foliage, grass, ivy)
//   0.x = blend            (medium rocks, props)
// ═══════════════════════════════════════════════════════════════════════════════

struct MeshSurfaceSampler {
    struct Sample {
        Vec3 position;
        Vec3 normal;    // Face normal, flipped to face upward hemisphere
        std::shared_ptr<Triangle> triangle;  // Winning triangle (Faz 8b Field bridge: lets
                                              // callers barycentric-sample a named mask attribute
                                              // at this exact sample point via bary_u/v/w below)
        float bary_u = 0.0f, bary_v = 0.0f, bary_w = 0.0f;
    };

    // Build area-weighted CDF from triangle list. Call once before sampling.
    void build(const std::vector<std::shared_ptr<Triangle>>& triangles);

    // Draw a uniformly-distributed random sample from the surface.
    Sample sample(uint32_t seed, uint32_t candidate) const;

    bool  isValid()    const { return !cdf.empty() && source_tris != nullptr; }
    float totalArea()  const { return total_area; }

private:
    std::vector<float>                                  cdf;         // Normalised cumulative area [0..1]
    float                                               total_area = 0.f;
    const std::vector<std::shared_ptr<Triangle>>*       source_tris = nullptr;
};

// ═══════════════════════════════════════════════════════════════════════════════
// EXTENDED INSTANCE TRANSFORM - Includes source index for multi-source
// ═══════════════════════════════════════════════════════════════════════════════

struct InstanceTransformEx : public InstanceTransform {
    int source_index = 0;                           // Which source mesh this instance uses
    
    InstanceTransformEx() = default;
    InstanceTransformEx(const Vec3& pos, const Vec3& rot, const Vec3& scl, int src = 0)
        : InstanceTransform(pos, rot, scl), source_index(src) {}
};

// Moving a group preserves its source. Duplicating it creates a new ledger namespace.
struct ScatterIdentity {
    std::string id;
    uint64_t next_brush = 0;
    std::vector<LiveWorld::EntityKey> keys;

    ScatterIdentity();
    ScatterIdentity(const ScatterIdentity& other);
    ScatterIdentity& operator=(const ScatterIdentity& other);
    ScatterIdentity(ScatterIdentity&&) noexcept = default;
    ScatterIdentity& operator=(ScatterIdentity&&) noexcept = default;

    uint64_t source() const { return LiveWorld::sourceId(id); }
    uint64_t brush() const { return LiveWorld::sourceId(id + "#brush"); }
    uint64_t firstCandidate() const;
};

struct InstanceGroup {
    // Identity
    std::string name;                               // Group name (e.g., "Forest_01")
    int id = -1;                                    // Unique group ID

    // Transient groups are runtime-only render bridges (e.g. particle systems
    // mirroring their live SoA into instances each step). They are consumed by
    // the RT backends exactly like foliage groups, but are NEVER serialized and
    // are hidden from the foliage UI / brush tools. The owning system rebuilds
    // their instances every frame, so persisting them would be meaningless.
    bool transient = false;

    // SurfaceSDF fluids use particle spheres only as a Solid/Matcap
    // compatibility preview. Raster may draw them, while RayFusion and the
    // full Rendered backend must omit the pool from their acceleration
    // structures and use the SurfaceSDF volume instead.
    bool rendered_rt_excluded = false;
    // RayFusion-only AS inclusion override (never affects Rendered RT!):
    // 0 = auto (shortest groups excluded whole when over 65536 TLAS cap),
    // 1 = force include in RayFusion AS,
    // 2 = force exclude from RayFusion AS.
    uint8_t rayfusion_as_mode = 0;
    bool raster_sphere_candidate = false; // Runtime-only built-in domain spheres.
    bool raster_sphere_active = false;    // Geometry replacement, never RT exclusion.
    
    // Multi-Source Meshes (NEW)
    std::vector<ScatterSource> sources;             // Multiple source meshes with weights
    
    // Legacy single-source (backward compatibility)
    std::string source_node_name;                   // Primary source node name
    std::vector<std::shared_ptr<Triangle>> source_triangles;  // Primary source triangles (Keep for now)
    
    // Instancing Support
    std::shared_ptr<Hittable> source_bvh; // CPU BVH for raytracing source
    std::shared_ptr<std::vector<std::shared_ptr<Triangle>>> source_triangles_ptr; // Shared ptr for passing to HittableInstance
    
    // Instances
    std::vector<InstanceTransform> instances;   // All instance transforms
    // Optional runtime sample identities, aligned with instances (0 = slack).
    std::vector<uint64_t> point_sphere_ids;
    ScatterIdentity scatter; // keys aligned with instances for persistent groups

    // Point-sphere render mode (foam / fluid splat). When true, the OptiX
    // backend does NOT emit one TLAS instance per InstanceTransform; instead it
    // partitions the instances by source_index (foam type) and builds ONE
    // analytic sphere GAS per source — the whole set is 3 TLAS instances, not N.
    // instances[i].position = sphere centre (world), scale.x*0.5 = radius,
    // source_index = which source/material (sphere GAS) it belongs to. Vulkan
    // consumes the same groups through one combined procedural-sphere BLAS;
    // the CPU reference keeps the InstanceTransform path.
    bool point_sphere_mode = false;
    // Render refinement shared by Vulkan RT and RayFusion. One physical carrier
    // remains one solver particle; procedural sphere paths derive this many
    // volume-preserving visual children. OptiX keeps the parent sphere until its
    // CPU reference path is introduced.
    uint8_t point_sphere_visual_children = 1;
    float point_sphere_visual_size_variation = 0.0f;
    float point_sphere_visual_spread_radius = 0.0f;

    // Targeting: allow scattering on TERRAIN (default) or on a specific MESH node
    enum class TargetType {
        TERRAIN = 0,
        MESH = 1
    };

    TargetType target_type = TargetType::TERRAIN;
    std::string target_node_name; // If target_type == MESH, the scene node name to sample surface from
    std::string mesh_fingerprint; // Optional mesh fingerprint for determinism checks
    
    // GPU State
    int blas_id = -1;                           // GPU BLAS index
    std::vector<int> tlas_instance_ids;         // TLAS instance IDs for each instance
    bool gpu_dirty = true;                      // Needs GPU sync
    // Monotonic transform generation for RT backends. Unlike gpu_dirty this is
    // never consumed/cleared by another backend, so Vulkan can cheaply skip
    // unchanged biome groups during TLAS transform synchronization.
    uint64_t transform_revision = 1;
    void markTransformsDirty() {
        ++transform_revision;
        if (transform_revision == 0) transform_revision = 1;
        gpu_dirty = true;
    }
    
    // Brush Settings (stored per-group for different foliage types)
    struct BrushSettings {
        float density = 1.0f;                   // Instances per m² (used for brush)
        int target_count = 1000;                // Total count for procedural scatter
        int seed = 1234;                        // Random seed for reproducibility
        float min_distance = 0.5f;              // Minimum distance between instances
        
        // Splat Map Settings
        int splat_map_channel = -1;             // -1 = None, 0=R, 1=G, 2=B, 3=A
        int exclusion_channel = -1;             // Channel to exclude (mask out)
        float exclusion_threshold = 0.5f;       // Value above which placement is prevented (For painting/spawning)
        float slope_max = 45.0f;                // Max slope angle
        // Absolute-metre altitude band. Default must not gate anything:
        // altitude selection belongs to the biome/density masks, and a fixed
        // +/-10 m band (tuned for the old 10 m-relief toy terrains) silently
        // emptied every layer above 10 m on real-scale 1000 m terrains.
        float height_min = -100000.0f;
        float height_max = 100000.0f;
        float curvature_min = -2.0f;            // Threshold between Ridge and Flat
        float curvature_max = 2.0f;             // Threshold between Flat and Gully
        int curvature_step = 1;                 // Feature Scale (Step size for Laplacian)
        
        // Advanced Curvature Filtering
        bool allow_ridges = true;               // Allow points with curv < curvature_min
        bool allow_flats = true;                // Allow points between [min, max]
        bool allow_gullies = true;              // Allow points with curv > curvature_max
        
        float slope_direction_angle = 0.0f;     // Preferred direction (degrees, 0 = North/Z+)
        float slope_direction_influence = 0.0f; // 0 = Ignore direction, 1 = Strict placement only in direction

        // Terrain-border keep-out band in meters. Procedural edge falloff pins
        // the outermost heightmap rows to the falloff target (usually 0) with a
        // zero-gradient lip, so samples landing there pass the slope test and
        // form a line of instances at the terrain rim. <0 = auto (two heightmap
        // cells), 0 = disabled, >0 = explicit meters from the terrain border.
        float edge_margin = -1.0f;
        
        // Global overrides (if needed, but per-source is preferred)
        bool use_global_settings = false;       // If true, overrides source settings
        float scale_min = 0.8f;
        float scale_max = 1.2f;
        float rotation_random_y = 360.0f;       // Random Y rotation (degrees)
        float rotation_random_xz = 15.0f;       // Random tilt (degrees)
        float y_offset_min = 0.0f;
        float y_offset_max = 0.0f;
        bool align_to_normal = true;            // Align Y-axis to surface normal
        float normal_influence = 1.0f;          // 0=world up, 1=full surface normal

        // Faz 8b Field bridge: gate/scale MESH-target placement by per-vertex float
        // attributes on the target TriangleMesh (same "mask" Fields the Geo-DAG Mask
        // nodes / Noise Displace / Scatter Instances node write — see GeometryNodesV2.h).
        // Split into independent DENSITY and SCALE roles (Blender vertex-group-per-slot
        // style) instead of one attribute driving both — e.g. density from a paint mask,
        // size falloff from a separate "edge distance" mask. Each is empty = off (no
        // behavior change from before these fields existed). Sampled barycentrically at
        // the brush hit point in paintInstances.
        std::string density_mask_attribute;     // empty = off; gates whether an instance is placed
        std::string exclusion_mask_attribute;   // empty = off; values >= exclusion_threshold reject placement
        std::string scale_mask_attribute;        // empty = off; independent of density_mask_attribute
        float scale_mask_influence = 1.0f;       // 0 = scale mask ignored; 1 = scale fully follows it
    };
    BrushSettings brush_settings;

    // Wind Animation Settings
    struct WindSettings {
        bool enabled = false;
        float speed = 1.0f;             // Global speed multiplier
        float strength = 0.1f;          // Max shear amount
        Vec3 direction = Vec3(1,0,0);   // Primary wind direction
        float turbulence = 1.5f;        // Noise frequency/randomness
        float wave_size = 50.0f;        // Distance between wind waves
        bool use_source_profiles = true;
        bool allow_gpu_deform = true;
        float gpu_deform_max_distance = 35.0f; // CUDA only if the whole group stays near camera
        int gpu_deform_max_instances = 32;     // CUDA budget for hero foliage groups
        // ★★ ATMOSPHERE (Faz 2). On: direction comes from the world climate's
        //   wind, and speed/strength become RESPONSES to its m/s -- speed and
        //   strength above are then the group's response at the reference
        //   wind (kFoliageReferenceWindMps): speed x v/v_ref (sway frequency
        //   follows the wind), strength x (v/v_ref)^2 (bending follows the
        //   drag, which is quadratic). Calm world = still foliage. Off
        //   (default): the values above as authored. Default off because an
        //   ON group in a calm world stops swaying, and that must be a choice.
        bool inherit_atmosphere = false;
        // Wind LOD (CPU deformation only; same idea as Unreal's WPO disable
        // distance). Plants farther than lod_distance from the active camera, or
        // whose projected height is under lod_min_screen_size, fade their wind
        // amplitude to 0 over lod_fade metres, settle to the rest pose, and are
        // then not rewritten at all (no transform change = no shadow/BLAS dirt).
        // lod_distance <= 0 disables the distance gate; lod_min_screen_size <= 0
        // disables the screen-size gate. Deliberately NOT a frustum test: a plant
        // behind the camera still casts a visible shadow and would pop on a turn.
        float lod_distance = 35.0f;            // m, full amplitude inside
        float lod_fade = 10.0f;                // m, amplitude 1 -> 0 band beyond lod_distance
        float lod_min_screen_size = 0.01f;     // fraction of screen height; 0 = off
        // Local-light shadow cache policy, stored as LocalShadowInvalidation::Mode
        // (0 = never authored). Read it through
        // InstanceGroup::localShadowInvalidation(), never directly.
        std::uint8_t local_shadow_invalidation = 0;
        // ★★ Hierarchical GPU wind response (bushes/trees, foliage_wind.glsl).
        //   Multipliers on the physical defaults, 1 = as tuned:
        //   trunk_bend      trunk spring equilibrium (how far the crown's
        //                   load bends the trunk)
        //   branch_bend     branch rotation about its baked pivot
        //   leaf_flutter    leaf flutter about its stem
        //   sway_frequency  trunk natural frequency AND branch/leaf rhythm
        //   Grass (plants under 1.2 m) keeps the analytic path and ignores them.
        float trunk_bend = 1.0f;
        float branch_bend = 1.0f;
        float leaf_flutter = 1.0f;
        float sway_frequency = 1.0f;
    };
    // Wind at which an inheriting group moves exactly as its authored
    // speed/strength say. A breeze (Beaufort 3), where the authored defaults
    // (strength 0.1, speed 1) read as ordinary foliage motion.
    static constexpr float kFoliageReferenceWindMps = 5.0f;
    WindSettings wind_settings;
    // Resolved local-light shadow cache policy: the ONE place where the stored
    // value (possibly never authored) meets the wind default. Wind-animated
    // foliage resolves to rigid, so a swaying meadow does not redraw cached
    // point/spot shadow faces every frame.
    LocalShadowInvalidation::Mode localShadowInvalidation() const {
        return LocalShadowInvalidation::resolve(
            LocalShadowInvalidation::fromStored(wind_settings.local_shadow_invalidation),
            !transient && wind_settings.enabled);
    }

    // Per-source LOD chain (thinned LOD1/LOD2 + proxy card), chosen on the GPU
    // by projected screen size. Read it through ScatterLod::resolve(), never
    // directly: that is the one place where the stored mode meets its defaults.
    ScatterLod::Settings lod;

    // Per-group shadow policy (none/near/all, distance_m, lod_bias). Read it
    // through ScatterShadowPolicy::resolve(), never directly.
    ScatterShadowPolicy::Settings shadow;

    // Backup of original transforms (Rest Pose) to prevent drift
    std::vector<InstanceTransform> initial_instances;

    // Runtime Link to Scene Objects (for fast updates)
    // Used by FoliageWindSystem to push changes to HittableInstances in scene.world
    std::vector<std::weak_ptr<Hittable>> active_hittables;

    
    // Statistics
    size_t getInstanceCount() const { return instances.size(); }
    size_t getTriangleCount() const {
        if (!sources.empty()) {
            size_t total = 0;
            for (const auto& inst : instances) {
                int src_idx = inst.source_index;
                if (src_idx < 0 || src_idx >= static_cast<int>(sources.size())) {
                    src_idx = 0;
                }

                const auto& source = sources[static_cast<size_t>(src_idx)];
                if (source.centered_triangles_ptr) {
                    total += source.centered_triangles_ptr->size();
                } else {
                    total += source.sourceTriangleCount();
                }
            }
            return total;
        }

        const size_t source_count = source_triangles_ptr
            ? source_triangles_ptr->size()
            : source_triangles.size();
        return source_count * instances.size();
    }
    
    // Operations
    void addInstance(const InstanceTransform& transform);
    void addInstances(const std::vector<InstanceTransform>& transforms);
    void removeInstancesInRadius(const Vec3& center, float radius);
    void clearInstances();
    void swapPlacements(std::vector<InstanceTransform>& live, std::vector<InstanceTransform>& rest,
                        std::vector<LiveWorld::EntityKey>& keys);

    // Procedural CDF-based fill scatter over an explicit MESH surface (Target Count instances,
    // area-weighted uniform sampling) — the non-brush counterpart to paintInstances, sharing the
    // SAME Placement Rules (slope/height/min-distance) AND the Faz 8b Field bridge
    // (density_mask_attribute gates placement, scale_mask_attribute scales instances), so a
    // Geo-DAG/sculpt-exported mask behaves identically whether painted by hand or filled by this
    // button. Does NOT clear existing instances first (caller's choice). Returns spawned count.
    int scatterFillMesh(const std::vector<std::shared_ptr<Triangle>>& surfaceTriangles);

    // Procedural whole-terrain fill for terrain foliage nodes. Mirrors the
    // proven legacy Scatter UI contract: named fields, splat/exclusion masks,
    // slope/height/curvature rules and deterministic seed contract.
    // Does NOT clear existing instances first (caller's choice).
    int scatterFillTerrain(TerrainObject* terrain);
    int compactTerrain(TerrainObject* terrain, const std::vector<uint32_t>* decisions,
                       uint32_t& acceptedBeforeSpacing);
    InstanceTransform candidateTransform(const Vec3& position, const Vec3& normal,
                                         uint32_t candidate) const;

    // Generate random transform based on brush settings
    InstanceTransform generateRandomTransform(const Vec3& position, const Vec3& normal) const;
};

