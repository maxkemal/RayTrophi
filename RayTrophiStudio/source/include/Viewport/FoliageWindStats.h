#pragma once

// Readback types of the hierarchical foliage wind (IBackend -> RtApi -> IPC).
// Plain values only: no Vulkan, no pointers into backend state.

#include <cstdint>
#include <string>
#include <vector>

namespace Backend {

struct FoliageWindSourceStats {
    std::string group;        // InstanceGroup name
    int group_id = -1;
    int source = 0;           // source index in the group
    std::string mode;         // topology | mixed | synthetic | trunk_only
    uint32_t meshes = 0, vertices = 0, islands = 0;
    uint32_t leaf_islands = 0, wood_islands = 0;
    uint32_t branches = 0, synthetic_branches = 0;
    uint32_t trunk_vertices = 0, branch_vertices = 0, leaf_vertices = 0;
    uint32_t lod_records = 0; // LOD levels that got per-vertex data
    float height = 0, trunk_radius = 0, canopy_factor = 1;
    double build_ms = 0;
    bool cached = false;      // skeleton reused from an earlier rebuild
};

struct FoliageWindStats {
    bool gpu_wind = false;        // FoliageWindSystem raster GPU wind switch
    bool active = false;          // tables uploaded to the cull module
    uint32_t plants = 0;          // hierarchical plants (spring state)
    uint32_t grass_instances = 0; // analytic-path instances
    uint32_t groups = 0;
    uint32_t records = 0;         // baked records in the static table
    uint32_t header_only_records = 0;
    uint64_t static_bytes = 0;
    std::vector<FoliageWindSourceStats> sources;
};

struct FoliageWindProbe {
    uint32_t plant = 0;
    int group_id = -1;
    uint32_t instance = 0;        // scatter instance index in the group
    float theta[2]{};             // world tilt vector, rad (xz)
    float omega[2]{};             // rad/s
    float load = 0, phase = 0, gust = 0, cross_gust = 0;
    float force_dir[2]{};
    float last_time = 0;
    bool initialized = false;
    float height = 0;             // world height used by the spring
    float natural_hz = 0;
    float compliance = 0;         // rad at load 1 (incl. canopy factor)
};

} // namespace Backend
