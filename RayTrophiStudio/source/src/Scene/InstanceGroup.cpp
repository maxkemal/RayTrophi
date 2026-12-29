#include "InstanceGroup.h"
#include "WeightedTerrainMask.h"
#include "Triangle.h"
#include "GpuFoliageScatter.h"
#include "TriangleMesh.h"
#include "HittableInstance.h" // Added for wind update
#include "TerrainSystem.h"
#include "Texture.h"
#include "Transform.h"
#include <cmath>
#include <random>
#include <bit>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <cmath>
#include <chrono>
#include "globals.h" // For SCENE_LOG_INFO

// ═══════════════════════════════════════════════════════════════════════════════
// SCATTER SOURCE
// ═══════════════════════════════════════════════════════════════════════════════

ScatterSource::ScatterSource(const std::string& n, const std::vector<std::shared_ptr<Triangle>>& tris)
    : name(n), triangles(tris) {
    computeCenter();
}

ScatterSource::ScatterSource(
    const std::string& n,
    const std::vector<std::shared_ptr<TriangleMesh>>& meshes)
    : name(n), flat_meshes(meshes) {
    computeCenter();
}

void ScatterSource::computeCenter() {
    mesh_center = Vec3(0, 0, 0);
    has_local_bbox = false;
    base_radius = 0.0f;

    if (!flat_meshes.empty()) {
        Vec3 bboxMin(1e9f, 1e9f, 1e9f);
        Vec3 bboxMax(-1e9f, -1e9f, -1e9f);
        bool hasBounds = false;
        for (const auto& mesh : flat_meshes) {
            if (!mesh || !mesh->geometry) continue;
            const Vec3* positions = mesh->geometry->get_positions_orig();
            if (!positions) positions = mesh->geometry->get_positions();
            if (!positions) continue;
            if (mesh->transform) mesh->transform->updateFinal();
            const Matrix4x4 sourceWorld = mesh->transform ?
                mesh->transform->getFinal() : Matrix4x4::identity();
            const size_t vertexCount = mesh->geometry->get_vertex_count();
            for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
                const Vec3 world = sourceWorld.transform_point(positions[vertex]);
                bboxMin = Vec3::min(bboxMin, world);
                bboxMax = Vec3::max(bboxMax, world);
                hasBounds = true;
            }
        }
        if (hasBounds) {
            mesh_center = (bboxMin + bboxMax) * 0.5f;
            mesh_center.y = bboxMin.y;
            if (asset_origin) mesh_center = Vec3(0.0f);
            local_bbox = AABB(bboxMin, bboxMax);
            has_local_bbox = true;

            // The part that touches the ground: up to 4 % of the height above the pivot.
            // The outermost 10 % is ignored, so one low leaf does not bury a plant.
            const float band = mesh_center.y + 0.04f * (std::max)(0.0f, bboxMax.y - mesh_center.y);
            std::vector<float> reach;
            for (const auto& mesh : flat_meshes) {
                if (!mesh || !mesh->geometry) continue;
                const Vec3* positions = mesh->geometry->get_positions_orig();
                if (!positions) positions = mesh->geometry->get_positions();
                if (!positions) continue;
                const Matrix4x4 sourceWorld = mesh->transform ?
                    mesh->transform->getFinal() : Matrix4x4::identity();
                const size_t vertexCount = mesh->geometry->get_vertex_count();
                for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
                    const Vec3 world = sourceWorld.transform_point(positions[vertex]);
                    if (world.y <= band) {
                        reach.push_back(std::hypot(world.x - mesh_center.x, world.z - mesh_center.z));
                    }
                }
            }
            if (!reach.empty()) {
                const auto nth = reach.begin() + static_cast<std::ptrdiff_t>((reach.size() - 1) * 9 / 10);
                std::nth_element(reach.begin(), nth, reach.end());
                base_radius = *nth;
            }
        }
        return;
    }

    int vertex_count = 0;
    Vec3 bboxMin(1e9f, 1e9f, 1e9f);
    Vec3 bboxMax(-1e9f, -1e9f, -1e9f);
    
    for (const auto& tri : triangles) {
        mesh_center = mesh_center + tri->getV0();
        mesh_center = mesh_center + tri->getV1();
        mesh_center = mesh_center + tri->getV2();
        bboxMin = Vec3::min(bboxMin, Vec3::min(tri->getV0(), Vec3::min(tri->getV1(), tri->getV2())));
        bboxMax = Vec3::max(bboxMax, Vec3::max(tri->getV0(), Vec3::max(tri->getV1(), tri->getV2())));
        vertex_count += 3;
    }
    
    if (vertex_count > 0) {
        mesh_center = mesh_center / (float)vertex_count;
        local_bbox = AABB(bboxMin, bboxMax);
        has_local_bbox = true;
    }
}

size_t ScatterSource::sourceTriangleCount() const {
    if (!flat_meshes.empty()) {
        size_t total = 0;
        for (const auto& mesh : flat_meshes) {
            if (mesh) total += mesh->num_triangles();
        }
        return total;
    }
    return triangles.size();
}

// ═══════════════════════════════════════════════════════════════════════════════
// INSTANCE TRANSFORM
// ═══════════════════════════════════════════════════════════════════════════════

Matrix4x4 InstanceTransform::toMatrix() const {
    Matrix4x4 result;
    
    // Build TRS matrix: Translation * Rotation * Scale
    float cx = cosf(rotation.x * 3.14159f / 180.0f);
    float sx = sinf(rotation.x * 3.14159f / 180.0f);
    float cy = cosf(rotation.y * 3.14159f / 180.0f);
    float sy = sinf(rotation.y * 3.14159f / 180.0f);
    float cz = cosf(rotation.z * 3.14159f / 180.0f);
    float sz = sinf(rotation.z * 3.14159f / 180.0f);
    
    // Rotation matrix (Y * X * Z order - typical for games)
    result.m[0][0] = (cy * cz + sy * sx * sz) * scale.x;
    result.m[0][1] = (cz * sy * sx - cy * sz) * scale.x;
    result.m[0][2] = (cx * sy) * scale.x;
    result.m[0][3] = position.x;
    
    result.m[1][0] = (cx * sz) * scale.y;
    result.m[1][1] = (cx * cz) * scale.y;
    result.m[1][2] = (-sx) * scale.y;
    result.m[1][3] = position.y;
    
    result.m[2][0] = (cy * sx * sz - cz * sy) * scale.z;
    result.m[2][1] = (cy * cz * sx + sy * sz) * scale.z;
    result.m[2][2] = (cx * cy) * scale.z;
    result.m[2][3] = position.z;
    
    result.m[3][0] = 0.0f;
    result.m[3][1] = 0.0f;
    result.m[3][2] = 0.0f;
    result.m[3][3] = 1.0f;
    return local_correction ? result * *local_correction : result;
}

// ═══════════════════════════════════════════════════════════════════════════════
// INSTANCE GROUP
// ═══════════════════════════════════════════════════════════════════════════════

// Inverse of toMatrix(). Read that function first: rows are scaled (row r by
// scale.<r>, so the row LENGTHS are the scale) and the rotation basis is
// Y * X * Z, i.e.
//     R[1][2] = -sin(x)
//     R[1][0] =  cos(x) sin(z)      R[1][1] = cos(x) cos(z)
//     R[0][2] =  cos(x) sin(y)      R[2][2] = cos(x) cos(y)
// which is what the extraction below undoes, term for term.
InstanceTransform InstanceTransform::fromMatrix(const Matrix4x4& m) {
    InstanceTransform out;
    out.position = Vec3(m.m[0][3], m.m[1][3], m.m[2][3]);

    float sX = std::sqrt(m.m[0][0]*m.m[0][0] + m.m[0][1]*m.m[0][1] + m.m[0][2]*m.m[0][2]);
    float sY = std::sqrt(m.m[1][0]*m.m[1][0] + m.m[1][1]*m.m[1][1] + m.m[1][2]*m.m[1][2]);
    float sZ = std::sqrt(m.m[2][0]*m.m[2][0] + m.m[2][1]*m.m[2][1] + m.m[2][2]*m.m[2][2]);
    out.scale = Vec3(sX, sY, sZ);

    const float eps = 1e-8f;
    if (sX < eps) sX = eps;
    if (sY < eps) sY = eps;
    if (sZ < eps) sZ = eps;

    // Unscaled rotation basis.
    const float r02 = m.m[0][2] / sX;
    const float r10 = m.m[1][0] / sY;
    const float r11 = m.m[1][1] / sY;
    const float r12 = m.m[1][2] / sY;
    const float r20 = m.m[2][0] / sZ;
    const float r22 = m.m[2][2] / sZ;
    const float r00 = m.m[0][0] / sX;

    const float rad2deg = 180.0f / 3.14159265358979f;
    const float sinX = std::max(-1.0f, std::min(1.0f, -r12));
    const float rx = std::asin(sinX);
    const float cosX = std::cos(rx);

    float ry, rz;
    if (std::fabs(cosX) > 1e-5f) {
        rz = std::atan2(r10, r11);
        ry = std::atan2(r02, r22);
    } else {
        // Gimbal lock: cos(x) == 0 collapses Y and Z onto one axis. Pin Z and
        // read Y from the terms that survive with sin(z)=0, cos(z)=1.
        rz = 0.0f;
        ry = std::atan2(-r20, r00);
    }

    out.rotation = Vec3(rx * rad2deg, ry * rad2deg, rz * rad2deg);
    return out;
}

// ══════════════════════════════════════════════════════════════════════════════
// INSTANCE GROUP
// ══════════════════════════════════════════════════════════════════════════════
// Entropy is used only to mint a persistent authoring ID, never for placement.
ScatterIdentity::ScatterIdentity() {
    std::random_device entropy;
    id = "scatter:";
    for (int i = 0; i < 4; ++i) {
        const uint32_t word = entropy();
        for (int shift = 0; shift < 32; shift += 4) {
            id += "0123456789abcdef"[(word >> shift) & 15u];
        }
    }
}

ScatterIdentity::ScatterIdentity(const ScatterIdentity& other) : ScatterIdentity() {
    next_brush = other.next_brush;
    keys = other.keys;
    const auto oldBrush = other.brush();
    const auto newBrush = brush();
    const auto newSource = source();
    for (auto& key : keys) {
        key.source = key.source == oldBrush ? newBrush : newSource;
    }
}

ScatterIdentity& ScatterIdentity::operator=(const ScatterIdentity& other) {
    if (this != &other) *this = ScatterIdentity(other);
    return *this;
}

uint64_t ScatterIdentity::firstCandidate() const {
    const auto fill = source();
    uint64_t first = 0;
    for (const auto& key : keys) {
        if (key.source == fill) first = (std::max)(first, uint64_t(key.candidate) + 1);
    }
    return first;
}

void InstanceGroup::addInstance(const InstanceTransform& transform) {
    if (!transient) {
        if (scatter.next_brush > UINT32_MAX) return;
        const auto& p = transform.position;
        scatter.keys.push_back({scatter.brush(), LiveWorld::cellAt(p.x, p.z),
                                static_cast<uint32_t>(scatter.next_brush++)});
    }
    instances.push_back(transform);
    initial_instances.push_back(transform); // Store Rest Pose
    markTransformsDirty();
}

void InstanceGroup::addInstances(const std::vector<InstanceTransform>& transforms) {
    if (transforms.empty()) return;
    instances.reserve(instances.size() + transforms.size());
    initial_instances.reserve(initial_instances.size() + transforms.size());
    if (!transient) {
        if (scatter.next_brush + transforms.size() > uint64_t(UINT32_MAX) + 1) return;
        scatter.keys.reserve(instances.size() + transforms.size());
        const auto brush = scatter.brush();
        for (const auto& t : transforms) {
            const auto& p = t.position;
            scatter.keys.push_back({brush, LiveWorld::cellAt(p.x, p.z),
                                    static_cast<uint32_t>(scatter.next_brush++)});
        }
    }
    instances.insert(instances.end(), transforms.begin(), transforms.end());
    initial_instances.insert(initial_instances.end(), transforms.begin(), transforms.end());
    markTransformsDirty();
}

void InstanceGroup::removeInstancesInRadius(const Vec3& center, float radius) {
    float radius_sq = radius * radius;
    
    // Synchronized compaction to keep instances and initial_instances in sync
    size_t write_idx = 0;
    const bool hasKeys = scatter.keys.size() == instances.size();
    bool has_initial = initial_instances.size() == instances.size();

    for (size_t read_idx = 0; read_idx < instances.size(); ++read_idx) {
        const auto& t = instances[read_idx];
        float dx = t.position.x - center.x;
        float dz = t.position.z - center.z;
        
        // Condition to KEEP: 2D Distance >= Radius (Outside circle)
        // Note: Using 2D check ensures instances with Y-offsets or on slopes are captured correctly.
        if ((dx*dx + dz*dz) >= radius_sq) {
            if (write_idx != read_idx) {
                instances[write_idx] = instances[read_idx];
                if (hasKeys) scatter.keys[write_idx] = scatter.keys[read_idx];
                if (has_initial) initial_instances[write_idx] = initial_instances[read_idx];
            }
            write_idx++;
        }
    }
    
    if (write_idx < instances.size()) {
        instances.resize(write_idx);
        if (hasKeys) scatter.keys.resize(write_idx);
        if (has_initial) initial_instances.resize(write_idx);
        markTransformsDirty();
    }
}

// Refill, undo and redo exchange the same three arrays. The brush high-water
// mark belongs to the group and must never rewind with a history entry.
void InstanceGroup::swapPlacements(std::vector<InstanceTransform>& live,
                                   std::vector<InstanceTransform>& rest,
                                   std::vector<LiveWorld::EntityKey>& keys) {
    instances.swap(live);
    initial_instances.swap(rest);
    scatter.keys.swap(keys);
    tlas_instance_ids.clear();
    markTransformsDirty();
}

void InstanceGroup::clearInstances() {
    scatter.keys.clear();
    instances.clear();
    initial_instances.clear();
    tlas_instance_ids.clear();
    markTransformsDirty();
}

// ═══════════════════════════════════════════════════════════════════════════════
// MESH SURFACE SAMPLER
// ═══════════════════════════════════════════════════════════════════════════════

void MeshSurfaceSampler::build(const std::vector<std::shared_ptr<Triangle>>& triangles) {
    source_tris = &triangles;
    cdf.clear();
    total_area = 0.f;
    if (triangles.empty()) return;

    cdf.reserve(triangles.size());
    for (const auto& tri : triangles) {
        if (!tri) { cdf.push_back(total_area); continue; }
        Vec3 e1 = tri->getV1() - tri->getV0();
        Vec3 e2 = tri->getV2() - tri->getV0();
        float area = e1.cross(e2).length() * 0.5f;
        total_area += area;
        cdf.push_back(total_area);
    }

    // Normalise to [0..1] so binary search works with uniform(0,1)
    if (total_area > 0.f)
        for (auto& v : cdf) v /= total_area;
}

MeshSurfaceSampler::Sample MeshSurfaceSampler::sample(uint32_t seed, uint32_t candidate) const {
    Sample s;
    if (!source_tris || cdf.empty()) return s;

    // Stream 1 selects a face, streams 2 and 3 locate the sample on it.
    const float r = FoliageGPU::candidateRandom01(seed, candidate, 1);
    int idx = (int)(std::lower_bound(cdf.begin(), cdf.end(), r) - cdf.begin());
    idx = std::clamp(idx, 0, (int)source_tris->size() - 1);

    const auto& tri = (*source_tris)[idx];
    if (!tri) return s;

    // Uniform random point on triangle (Osada et al. 2002)
    //   P = (1-√r1)*v0 + √r1*(1-r2)*v1 + √r1*r2*v2
    float r1 = sqrtf(FoliageGPU::candidateRandom01(seed, candidate, 2));
    float r2 = FoliageGPU::candidateRandom01(seed, candidate, 3);
    float u = 1.f - r1;
    float v = r1 * (1.f - r2);
    float w = r1 * r2;

    Vec3 v0 = tri->getV0();
    Vec3 v1 = tri->getV1();
    Vec3 v2 = tri->getV2();

    s.position = v0 * u + v1 * v + v2 * w;
    s.triangle = tri;
    s.bary_u = u; s.bary_v = v; s.bary_w = w;

    // Face normal
    Vec3 fn = (v1 - v0).cross(v2 - v0);
    float len = fn.length();
    s.normal = (len > 1e-6f) ? fn / len : Vec3(0, 1, 0);

    // Always point toward the upper hemisphere so scatter placement is consistent
    if (s.normal.y < 0.f) s.normal = -s.normal;

    return s;
}

namespace {
    // Faz 8b Field bridge: barycentric-sample a named per-vertex float attribute on a
    // triangle's parent flat mesh. Empty name / non-flat facade (no parentMesh) / attribute
    // not found all resolve to 1.0 (unmasked) - same "missing = no-op" contract as the brush's
    // paintInstances sampler and ScatterInstancesNode.
    float sampleTriangleFieldAttribute(const std::shared_ptr<Triangle>& tri, float bu, float bv, float bw,
                                        const std::string& attrName, float missingValue = 1.0f) {
        if (attrName.empty() || !tri || !tri->parentMesh || !tri->parentMesh->geometry) return missingValue;
        const auto& mgeom = *tri->parentMesh->geometry;
        const float* attr = mgeom.get_attribute_data<float>(attrName);
        const int faceIdx = tri->getFaceIndex();
        if (!attr || faceIdx < 0 || static_cast<size_t>(faceIdx) * 3 + 2 >= mgeom.indices.size()) return missingValue;
        const uint32_t i0 = mgeom.indices[static_cast<size_t>(faceIdx) * 3 + 0];
        const uint32_t i1 = mgeom.indices[static_cast<size_t>(faceIdx) * 3 + 1];
        const uint32_t i2 = mgeom.indices[static_cast<size_t>(faceIdx) * 3 + 2];
        return bu * attr[i0] + bv * attr[i1] + bw * attr[i2];
    }
}

int InstanceGroup::scatterFillMesh(const std::vector<std::shared_ptr<Triangle>>& surfaceTriangles) {
    if (surfaceTriangles.empty()) return 0;

    MeshSurfaceSampler mss;
    mss.build(surfaceTriangles);
    if (!mss.isValid()) return 0;

    const uint32_t seed = brush_settings.seed;
    const int count = brush_settings.target_count;
    if (count <= 0) return 0;
    const auto source = scatter.source();
    const uint64_t first = scatter.firstCandidate();
    const uint64_t end = (std::min)(first + uint64_t(count) * 50, uint64_t(UINT32_MAX) + 1);
    int spawned = 0;

    const float min_dist_sq = brush_settings.min_distance * brush_settings.min_distance;
    const bool check_overlap = brush_settings.min_distance > 0.01f;
    const float cell_size = brush_settings.min_distance > 0.1f ? brush_settings.min_distance : 1.0f;
    std::map<std::pair<int, int>, std::vector<Vec3>> grid;

    for (uint64_t i = first; spawned < count && i < end; ++i) {
        const auto candidate = static_cast<uint32_t>(i);
        const auto s = mss.sample(seed, candidate);
        if (!s.triangle) continue;

        const float slope_deg = acosf(std::clamp(s.normal.y, -1.0f, 1.0f)) * 57.2958f;
        if (slope_deg > brush_settings.slope_max) continue;
        if (s.position.y < brush_settings.height_min || s.position.y > brush_settings.height_max) continue;

        if (!brush_settings.density_mask_attribute.empty()) {
            const float dval = sampleTriangleFieldAttribute(s.triangle, s.bary_u, s.bary_v, s.bary_w,
                                                              brush_settings.density_mask_attribute);
            if (FoliageGPU::candidateRandom01(seed, candidate, 0) > dval) continue;   // rejection sampling — mask = density
        }
        if (!brush_settings.exclusion_mask_attribute.empty()) {
            const float eval = sampleTriangleFieldAttribute(s.triangle, s.bary_u, s.bary_v, s.bary_w,
                                                              brush_settings.exclusion_mask_attribute, -1.0f);
            if (eval >= 0.0f && eval >= brush_settings.exclusion_threshold) continue;
        }

        if (check_overlap) {
            const int cx = static_cast<int>(std::floor(s.position.x / cell_size));
            const int cz = static_cast<int>(std::floor(s.position.z / cell_size));
            bool collision = false;
            for (int ddx = -1; ddx <= 1 && !collision; ++ddx)
                for (int ddz = -1; ddz <= 1 && !collision; ++ddz) {
                    auto git = grid.find({ cx + ddx, cz + ddz });
                    if (git == grid.end()) continue;
                    for (const auto& gp : git->second) {
                        if ((gp - s.position).length_squared() < min_dist_sq) { collision = true; break; }
                    }
                }
            if (collision) continue;
            grid[{cx, cz}].push_back(s.position);
        }

        InstanceTransform inst = candidateTransform(s.position, s.normal, candidate);
        if (!brush_settings.scale_mask_attribute.empty() && brush_settings.scale_mask_influence > 0.0f) {
            const float sval = sampleTriangleFieldAttribute(s.triangle, s.bary_u, s.bary_v, s.bary_w,
                                                              brush_settings.scale_mask_attribute);
            const float f = 1.0f - brush_settings.scale_mask_influence * (1.0f - sval);
            inst.scale = inst.scale * f;
        }
        scatter.keys.push_back({source, LiveWorld::cellAt(s.position.x, s.position.z), candidate});
        instances.push_back(inst);
        initial_instances.push_back(inst);
        ++spawned;
    }
    if (spawned > 0) markTransformsDirty();
    return spawned;
}

int InstanceGroup::scatterFillTerrain(TerrainObject* terrain) {
    if (!terrain || terrain->heightmap.width < 3 || terrain->heightmap.height < 3 ||
        terrain->heightmap.data.empty() || brush_settings.target_count <= 0) return 0;

    const auto& hm = terrain->heightmap;
    if (hm.data.size() < size_t(hm.width) * hm.height ||
        brush_settings.curvature_step > ((std::min)(hm.width, hm.height) - 1) / 2) return 0;

    // Weighted proposals change candidate UVs. Keep selection and all
    // rejection tests on the same portable path until compute uses that CDF.
    if (!brush_settings.density_mask_attribute.empty() || brush_settings.splat_map_channel >= 0) {
        uint32_t accepted = 0;
        return compactTerrain(terrain, nullptr, accepted);
    }

    // Evaluate the large terrain/mask candidate set on Vulkan compute. A false
    // completion flag keeps the established CPU implementation as fallback.
    bool gpuCompleted = false;
    const int gpuSpawned = FoliageGPU::scatterFillTerrainGPU(*this, terrain, gpuCompleted);
    if (gpuCompleted) return gpuSpawned;
    uint32_t accepted = 0;
    return compactTerrain(terrain, nullptr, accepted);
}

// Only the rejection mask differs by backend. Use the same world transform,
// spacing order, initial cell and appearance for every surviving candidate.
int InstanceGroup::compactTerrain(TerrainObject* terrain, const std::vector<uint32_t>* decisions,
                                  uint32_t& acceptedBeforeSpacing) {
    const uint32_t seed = brush_settings.seed;
    const auto source = scatter.source();
    const uint64_t first = scatter.firstCandidate();

    const int width = terrain->heightmap.width;
    const int height = terrain->heightmap.height;
    const float terrainScale = terrain->heightmap.scale_xz;
    const float cellX = terrainScale / static_cast<float>((std::max)(1, width - 1));
    const float cellZ = terrainScale / static_cast<float>((std::max)(1, height - 1));
    auto sampleNamedField = [&](const std::string& fieldName, float u, float v,
                                float missing = 1.0f) -> float {
        if (fieldName.empty()) return 1.0f;
        const auto it = terrain->analysisFields.find(fieldName);
        const size_t expected = static_cast<size_t>(width) * height;
        if (it == terrain->analysisFields.end() || !it->second || it->second->size() != expected) {
            return missing;
        }
        const auto& field = *it->second;
        const float gx = std::clamp(u, 0.0f, 1.0f) * (width - 1);
        const float gz = std::clamp(v, 0.0f, 1.0f) * (height - 1);
        const int x0 = static_cast<int>(gx), z0 = static_cast<int>(gz);
        const int x1 = (std::min)(x0 + 1, width - 1);
        const int z1 = (std::min)(z0 + 1, height - 1);
        const float ax = gx - x0, az = gz - z0;
        auto at = [&](int x, int z) { return field[static_cast<size_t>(z) * width + x]; };
        const float a = at(x0, z0) * (1.0f - ax) + at(x1, z0) * ax;
        const float b = at(x0, z1) * (1.0f - ax) + at(x1, z1) * ax;
        return a * (1.0f - az) + b * az;
    };

    auto sampleSplat = [&](int channel, float u, float v) -> float {
        if (channel < 0 || channel > 3 || !terrain->splatMap ||
            !terrain->splatMap->is_loaded() || terrain->splatMap->pixels.empty()) return -1.0f;
        const int texW = terrain->splatMap->width;
        const int texH = terrain->splatMap->height;
        if (texW <= 0 || texH <= 0 ||
            terrain->splatMap->pixels.size() < size_t(texW) * texH) return -1.0f;
        const int x = std::clamp(static_cast<int>(u * (texW - 1)), 0, texW - 1);
        const int y = std::clamp(static_cast<int>((1.0f - v) * (texH - 1)), 0, texH - 1);
        const size_t pixelIndex = static_cast<size_t>(y) * texW + x;
        if (pixelIndex >= terrain->splatMap->pixels.size()) return -1.0f;
        const auto& pixel = terrain->splatMap->pixels[pixelIndex];
        if (channel == 0) return pixel.r / 255.0f;
        if (channel == 1) return pixel.g / 255.0f;
        if (channel == 2) return pixel.b / 255.0f;
        return pixel.a / 255.0f;
    };

    FoliageGPU::MaskProposal proposal;
    if (!decisions) {
        const auto& bs = brush_settings;
        const std::vector<float>* density = nullptr;
        if (!bs.density_mask_attribute.empty()) {
            auto it = terrain->analysisFields.find(bs.density_mask_attribute);
            if (it == terrain->analysisFields.end() || !it->second ||
                it->second->size() != size_t(width) * height) {
                return 0;
            }
            density = it->second.get();
        }
        const bool painted = bs.splat_map_channel >= 0;
        if (painted && sampleSplat(bs.splat_map_channel, 0.5f, 0.5f) < 0.f) {
            return 0;
        }
        proposal.build(density, width, height,
            painted ? int(terrain->splatMap->width) : 0,
            painted ? int(terrain->splatMap->height) : 0,
            [&](float u, float v) { return sampleSplat(bs.splat_map_channel, u, v); });
        if (proposal.enabled() && proposal.empty()) {
            return 0;
        }
    }

    // Border keep-out: procedural edge falloff leaves a flat lip at the
    // outermost rows (height = falloff target, gradient ~0), which passes the
    // slope filter and lines the terrain rim with instances at that height.
    const float edgeMarginMeters = brush_settings.edge_margin < 0.0f
        ? 2.0f * (std::max)(cellX, cellZ)
        : brush_settings.edge_margin;
    const float edgeMarginUV = terrainScale > 1e-6f
        ? std::clamp(edgeMarginMeters / terrainScale, 0.0f, 0.49f) : 0.0f;

    const float minDistanceSq = brush_settings.min_distance * brush_settings.min_distance;
    const bool checkOverlap = brush_settings.min_distance > 0.01f;
    const float cellSize = brush_settings.min_distance > 0.1f ? brush_settings.min_distance : 1.0f;
    // A tree map made every accepted/rejected overlap probe O(log N) and became
    // dominant on biome-sized fills. Pack the signed cell pair into one stable
    // 64-bit key so the same 3x3 lookup is average O(1).
    auto cellKey = [](int x, int z) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32u) |
               static_cast<uint32_t>(z);
    };
    std::unordered_map<uint64_t, std::vector<Vec3>> occupied;
    const int target = brush_settings.target_count;
    const uint64_t limit = decisions ? decisions->size() : FoliageGPU::terrainCandidateCount(target);
    const uint64_t end = (std::min)(first + limit, uint64_t(UINT32_MAX) + 1);
    int spawned = 0;
    if (checkOverlap) occupied.reserve(static_cast<size_t>(target));

    // This is a batch operation. Avoid geometric vector growth and one dirty
    // revision increment per instance; publish a single revision on completion.
    scatter.keys.reserve(instances.size() + static_cast<size_t>(target));
    instances.reserve(instances.size() + static_cast<size_t>(target));
    initial_instances.reserve(initial_instances.size() + static_cast<size_t>(target));

    const bool hasTerrainTransform = terrain->transform != nullptr;
    Matrix4x4 terrainFinal;
    Matrix4x4 terrainNormal;
    if (hasTerrainTransform) {
        terrain->transform->updateFinal();
        terrainFinal = terrain->transform->final;
        terrainNormal = terrain->transform->getNormalTransform();
    }

    for (uint64_t i = first; spawned < target && i < end; ++i) {
        const auto candidate = static_cast<uint32_t>(i);
        if (decisions && !((*decisions)[i - first] & 0x80000000u)) continue;
        float u = FoliageGPU::candidateRandom01(seed, candidate, 2);
        float v = FoliageGPU::candidateRandom01(seed, candidate, 3);

        if (!decisions) {
            const float bound = proposal.sample(seed, candidate, u, v);
            if (!(bound > 0.f)) {
                continue;
            }
            if (u < edgeMarginUV || u > 1.0f - edgeMarginUV ||
                v < edgeMarginUV || v > 1.0f - edgeMarginUV) continue;

            const auto& bs = brush_settings;
            const float density = sampleNamedField(bs.density_mask_attribute, u, v);
            float weight = std::clamp(density, 0.0f, 1.0f);
            const float splat = sampleSplat(bs.splat_map_channel, u, v);
            if (splat >= 0.0f) weight *= splat < 0.2f ? 0.0f : splat;
            if (!(weight > 0.f) ||
                FoliageGPU::candidateRandom01(seed, candidate, 0) * bound > weight) {
                continue;
            }

            if (!bs.exclusion_mask_attribute.empty()) {
                const float value = sampleNamedField(bs.exclusion_mask_attribute, u, v, -1.0f);
                if (value >= 0.0f && value >= bs.exclusion_threshold) continue;
            }
            const float excluded = sampleSplat(bs.exclusion_channel, u, v);
            if (excluded >= 0.0f && excluded >= bs.exclusion_threshold) continue;
        }

        const float gx = u * (width - 1);
        const float gz = v * (height - 1);
        const int x0 = static_cast<int>(gx), z0 = static_cast<int>(gz);
        const int x1 = (std::min)(x0 + 1, width - 1);
        const int z1 = (std::min)(z0 + 1, height - 1);
        const float fx = gx - x0, fz = gz - z0;
        const auto normalizedHeight = [&](int x, int z) {
            return terrain->heightmap.data[static_cast<size_t>(z) * width + x];
        };
        const float a = normalizedHeight(x0, z0) * (1.0f - fx) + normalizedHeight(x1, z0) * fx;
        const float b = normalizedHeight(x0, z1) * (1.0f - fx) + normalizedHeight(x1, z1) * fx;
        const float localHeight = (a * (1.0f - fz) + b * fz) * terrain->heightmap.scale_y;
        if (!decisions && (localHeight < brush_settings.height_min ||
                           localHeight > brush_settings.height_max)) continue;

        int step = (std::max)(1, brush_settings.curvature_step);
        if (width <= step * 2 || height <= step * 2) continue;
        const int sx = std::clamp(static_cast<int>(gx + 0.5f), step, width - 1 - step);
        const int sz = std::clamp(static_cast<int>(gz + 0.5f), step, height - 1 - step);
        const float hl = normalizedHeight(sx - step, sz);
        const float hr = normalizedHeight(sx + step, sz);
        const float hu = normalizedHeight(sx, sz - step);
        const float hd = normalizedHeight(sx, sz + step);
        const float hc = normalizedHeight(sx, sz);
        const float dx = ((hr - hl) * terrain->heightmap.scale_y) / (2.0f * cellX * step);
        const float dz = ((hd - hu) * terrain->heightmap.scale_y) / (2.0f * cellZ * step);
        if (!decisions) {
            const float slopeDegrees = std::atan(std::sqrt(dx * dx + dz * dz)) * 57.2958f;
            if (slopeDegrees > brush_settings.slope_max) continue;

            if (brush_settings.slope_direction_influence > 0.01f && slopeDegrees > 2.0f) {
                float aspect = std::atan2(-dx, -dz) * 57.2958f;
                if (aspect < 0.0f) aspect += 360.0f;
                float difference = std::fabs(aspect - brush_settings.slope_direction_angle);
                if (difference > 180.0f) difference = 360.0f - difference;
                const float directionalWeight = (std::max)(0.0f, std::cos(difference * 0.0174533f));
                const float influence = std::clamp(brush_settings.slope_direction_influence, 0.f, 1.f);
                const float probability = (1.0f - influence) + influence * directionalWeight;
                if (FoliageGPU::candidateRandom01(seed, candidate, 4) > probability) continue;
            }

            const float curvature = ((hl + hr + hu + hd) - 4.0f * hc) /
                static_cast<float>(step * step) * 1000.0f;
            const bool ridge = curvature < brush_settings.curvature_min;
            const bool gully = curvature > brush_settings.curvature_max;
            if ((ridge && !brush_settings.allow_ridges) ||
                (gully && !brush_settings.allow_gullies) ||
                (!ridge && !gully && !brush_settings.allow_flats)) continue;
        }
        ++acceptedBeforeSpacing;

        Vec3 worldPosition(u * terrainScale, localHeight, v * terrainScale);
        Vec3 worldNormal(-dx, 1.0f, -dz);
        worldNormal = worldNormal.normalize();
        if (hasTerrainTransform) {
            worldPosition = terrainFinal.transform_point(worldPosition);
            worldNormal = terrainNormal.transform_vector(worldNormal).normalize();
        }

        if (checkOverlap) {
            const int cellKeyX = static_cast<int>(std::floor(worldPosition.x / cellSize));
            const int cellKeyZ = static_cast<int>(std::floor(worldPosition.z / cellSize));
            bool collision = false;
            for (int ox = -1; ox <= 1 && !collision; ++ox) {
                for (int oz = -1; oz <= 1 && !collision; ++oz) {
                    const auto it = occupied.find(cellKey(cellKeyX + ox, cellKeyZ + oz));
                    if (it == occupied.end()) continue;
                    for (const Vec3& point : it->second) {
                        if ((point - worldPosition).length_squared() < minDistanceSq) {
                            collision = true;
                            break;
                        }
                    }
                }
            }
            if (collision) continue;
            occupied[cellKey(cellKeyX, cellKeyZ)].push_back(worldPosition);
        }

        InstanceTransform instance = candidateTransform(worldPosition, worldNormal, candidate);
        const float scaleField = std::clamp(
            sampleNamedField(brush_settings.scale_mask_attribute, u, v), 0.0f, 1.0f);
        if (!brush_settings.scale_mask_attribute.empty() &&
            brush_settings.scale_mask_influence > 0.0f) {
            const float factor = 1.0f - brush_settings.scale_mask_influence * (1.0f - scaleField);
            instance.scale = instance.scale * factor;
        }
        const auto cell = LiveWorld::cellAt(worldPosition.x, worldPosition.z);
        scatter.keys.push_back({source, cell, candidate});
        instances.push_back(instance);
        initial_instances.push_back(instance);
        ++spawned;
    }
    if (spawned > 0) markTransformsDirty();
    return spawned;
}

InstanceTransform InstanceGroup::generateRandomTransform(const Vec3& position, const Vec3& normal) const {
    // A brush stroke may prepare an entire batch before addInstances assigns IDs.
    const auto x = std::bit_cast<uint32_t>(position.x);
    const auto z = std::bit_cast<uint32_t>(position.z);
    const auto salt = FoliageGPU::hash32(x) ^ z ^ static_cast<uint32_t>(scatter.next_brush);
    return candidateTransform(position, normal, salt);
}

InstanceTransform InstanceGroup::candidateTransform(const Vec3& position, const Vec3& normal,
                                                    uint32_t candidate) const {
    const auto draw = [&](uint32_t stream) {
        return FoliageGPU::candidateRandom01(brush_settings.seed, candidate, stream);
    };
    InstanceTransform t;
    t.position = position;

    // 1. SELECT SOURCE FIRST
    if (!sources.empty()) {
        if (sources.size() == 1) {
            t.source_index = 0;
        } else {
            float total_weight = 0.0f;
            for (const auto& src : sources) total_weight += src.weight;
            
            if (total_weight <= 0.001f) {
                const int count = static_cast<int>(sources.size());
                t.source_index = (std::min)(count - 1, static_cast<int>(draw(5) * count));
            } else {
                const float r = draw(5) * total_weight;
                float current_w = 0.0f;
                int selected_idx = 0;
                for (int i = 0; i < (int)sources.size(); ++i) {
                    current_w += sources[i].weight;
                    if (r <= current_w) {
                        selected_idx = i;
                        break;
                    }
                }
                t.source_index = selected_idx;
            }
        }
    } else {
        t.source_index = 0;
    }
    
    // 2. DETERMINE SETTINGS (Global or Local)
    float scale_min, scale_max;
    float rot_y, rot_xz;
    float y_off_min, y_off_max;
    bool align;
    float normal_inf;
    
    // Use local settings if available and not overridden
    if (!brush_settings.use_global_settings && !sources.empty() && t.source_index < sources.size()) {
        const auto& set = sources[t.source_index].settings;
        scale_min = set.scale_min;
        scale_max = set.scale_max;
        rot_y = set.rotation_random_y;
        rot_xz = set.rotation_random_xz;
        y_off_min = set.y_offset_min;
        y_off_max = set.y_offset_max;
        align = set.align_to_normal;
        normal_inf = set.normal_influence;
    } else {
        // Fallback to global brush settings
        scale_min = brush_settings.scale_min;
        scale_max = brush_settings.scale_max;
        rot_y = brush_settings.rotation_random_y;
        rot_xz = brush_settings.rotation_random_xz;
        y_off_min = brush_settings.y_offset_min;
        y_off_max = brush_settings.y_offset_max;
        align = brush_settings.align_to_normal;
        normal_inf = brush_settings.normal_influence;
    }
    
    const float scale = scale_min + (scale_max - scale_min) * draw(6);
    t.scale = Vec3(scale, scale, scale);
    t.rotation.y = rot_y * draw(7);
    if (rot_xz > 0.0f) {
        t.rotation.x = (2.0f * draw(8) - 1.0f) * rot_xz;
        t.rotation.z = (2.0f * draw(9) - 1.0f) * rot_xz;
    }
    t.position.y += y_off_min + (y_off_max - y_off_min) * draw(10);

    if (normal.length() > 0.01f) {
        const Vec3 n = normal.normalize();
        Vec3 up(0, 1, 0);
        if (align) {
            const float influence = std::clamp(normal_inf, 0.0f, 1.0f);
            up = (up * (1.0f - influence) + n * influence).normalize();
            // toMatrix applies the yaw last, so the tilt is solved in the yawed frame.
            const float yaw = t.rotation.y * 3.14159265f / 180.0f;
            const float ux = cosf(yaw) * up.x - sinf(yaw) * up.z;
            const float uz = sinf(yaw) * up.x + cosf(yaw) * up.z;
            t.rotation.x += atan2f(uz, up.y) * 180.0f / 3.14159265f;
            t.rotation.z += asinf(std::clamp(-ux, -1.0f, 1.0f)) * 180.0f / 3.14159265f;
        }
        // The slope left under the base lifts its downhill edge off the ground: sink it by that much,
        // plus a share of the base radius. A plant grows out of the soil, it does not rest on it.
        if (t.source_index >= 0 && t.source_index < static_cast<int>(sources.size())) {
            const auto& src = sources[t.source_index];
            const float c = std::clamp(up.x * n.x + up.y * n.y + up.z * n.z, 0.2f, 1.0f);
            const float gap = src.base_radius * (sqrtf(1.0f - c * c) / c + 0.3f);
            const float height = src.has_local_bbox ? src.local_bbox.max.y - src.mesh_center.y : 0.0f;
            t.position.y -= (std::min)(gap, 0.25f * (std::max)(0.0f, height)) * scale;
        }
    }

    return t;
}

