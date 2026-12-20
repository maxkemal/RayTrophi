#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Fluid/MatterGrainColliderBvh.h"
#include "../../RayTrophiStudio/source/src/Physics/Fluid/MatterGrainTopology.h"
#include "Fluid/MatterGrain.h"
#include "SurfaceMeshCache.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>

int main() {
    using namespace RayTrophiSim;
    using namespace RayTrophiSim::Fluid;
    SurfaceMeshTriangle a, b, c, disconnected;
    a.p0 = Vec3(0, 0, 0);
    a.p1 = Vec3(1, 0, 0);
    a.p2 = Vec3(1, 0, 1);
    b.p0 = a.p0;
    b.p1 = a.p2;
    b.p2 = Vec3(0, 0, 1);
    c.p0 = a.p0;
    c.p1 = a.p1;
    c.p2 = Vec3(0, 1, 0);
    disconnected.p0 = Vec3(2, 0, 0);
    disconnected.p1 = Vec3(3, 0, 0);
    disconnected.p2 = Vec3(3, 0, 1);
    MatterGrainColliderBvh result;
    std::string error;
    assert(buildMatterGrainColliderBvh({a, b, c, disconnected}, result, error));
    assert(result.surface_patches[0] == result.surface_patches[1]);
    assert(result.surface_patches[0] != result.surface_patches[2]);
    assert(result.surface_patches[0] != result.surface_patches[3]);
    const auto before = result.vertices.size();
    auto bad = a;
    bad.p0.x = std::numeric_limits<float>::quiet_NaN();
    assert(!buildMatterGrainColliderBvh({bad}, result, error));
    assert(result.vertices.size() == before);
    std::vector<SurfaceMeshTriangle> many;
    for (int i = 0; i < 100; ++i) {
        auto triangle = a;
        const Vec3 shift(float(i * 2), 0, 0);
        triangle.p0 = triangle.p0 + shift;
        triangle.p1 = triangle.p1 + shift;
        triangle.p2 = triangle.p2 + shift;
        many.push_back(triangle);
    }
    assert(buildMatterGrainColliderBvh(many, result, error));
    auto ids = result.source_faces;
    std::sort(ids.begin(), ids.end());
    for (uint32_t i = 0; i < ids.size(); ++i) {
        assert(ids[i] == i);
    }
    assert(result.nodes.size() < 2 * many.size());
    for (const auto& node : result.nodes) {
        if (node.first & 0x80000000u) {
            assert(node.second <= 4);
            assert((node.first & 0x7fffffffu) + node.second <= many.size());
        } else {
            assert(node.first < result.nodes.size() && node.second < result.nodes.size());
        }
    }
    // Moving collider: node bounds cover the sweep end - v * dt .. end, and
    // the velocities follow the reordered faces.
    std::vector<Vec3> velocity(3 * many.size(), Vec3(0.0f));
    for (std::size_t f = 0; f < many.size(); ++f) {
        for (int k = 0; k < 3; ++k) velocity[3 * f + k] = Vec3(0.0f, float(f), 0.0f);
    }
    assert(buildMatterGrainColliderBvh(many, result, error, &velocity, .5f));
    assert(result.velocities.size() == result.vertices.size());
    for (std::size_t slot = 0; slot < result.source_faces.size(); ++slot) {
        assert(result.velocities[3 * slot].y == float(result.source_faces[slot]));
    }
    // The root holds the deepest start: face 99 began at y = -49.5.
    assert(result.nodes[0].low[1] <= -49.5f + 1e-4f);
    assert(matterGrainColliderFingerprint(many, &velocity) != matterGrainColliderFingerprint(many));
    const auto originalKey = matterGrainColliderFingerprint(many, &velocity);
    auto edited = many;
    edited[42].p1.z += .001f;
    assert(originalKey != matterGrainColliderFingerprint(edited, &velocity));
    auto newSpeed = velocity;
    newSpeed[7].x = .001f;
    assert(originalKey != matterGrainColliderFingerprint(many, &newSpeed));
    std::vector<Vec3> short_velocity(3);
    assert(!buildMatterGrainColliderBvh(many, result, error, &short_velocity, .5f));
    // Closed shells are one-sided: an outward tetrahedron is flagged closed,
    // its mirror (inward winding) also carries the inward bit, an open sheet
    // carries neither; the patch id below the flags is unchanged.
    const Vec3 o(0, 0, 0), x(1, 0, 0), y(0, 1, 0), z(0, 0, 1);
    auto tri = [](Vec3 p0, Vec3 p1, Vec3 p2) {
        SurfaceMeshTriangle t; t.p0 = p0; t.p1 = p1; t.p2 = p2; return t;
    };
    const std::vector<SurfaceMeshTriangle> outward{
        tri(o, y, x), tri(o, x, z), tri(o, z, y), tri(x, y, z)};
    assert(buildMatterGrainColliderBvh(outward, result, error));
    assert(result.closed_faces == 4);
    for (auto patch : result.surface_patches) {
        assert((patch & kMatterGrainPatchClosed) != 0u);
        assert((patch & kMatterGrainPatchInward) == 0u);
    }
    std::vector<SurfaceMeshTriangle> inward;
    for (const auto& t : outward) inward.push_back(tri(t.p0, t.p2, t.p1));
    assert(buildMatterGrainColliderBvh(inward, result, error));
    for (auto patch : result.surface_patches) {
        assert((patch & kMatterGrainPatchClosed) != 0u && (patch & kMatterGrainPatchInward) != 0u);
    }
    const std::vector<SurfaceMeshTriangle> open(outward.begin(), outward.begin() + 3);
    // Separate object ranges can form a single closed shell. A topology edit
    // to the last range must clear stale one-sided bits on the first range.
    MatterGrainColliderBvh part, lid;
    assert(buildGrainObjectTree(open, part, error));
    assert(buildGrainObjectTree({outward.back()}, lid, error));
    const auto shells = grainReferenceShells(outward);
    assignGrainShells(part, 0, shells);
    assignGrainShells(lid, 3, shells);
    assert(part.closed_faces == 3 && lid.closed_faces == 1);
    assignGrainShells(part, 0, grainReferenceShells(open));
    assert(part.closed_faces == 0);
    for (auto patch : part.surface_patches) {
        assert(patch < kMatterGrainPatchClosed);
    }
    assert(buildMatterGrainColliderBvh(open, result, error));
    assert(result.closed_faces == 0);
    for (auto patch : result.surface_patches) assert(patch < kMatterGrainPatchClosed);
    // A moving tetrahedron interleaved with fixed faces. Keep the extent
    // constant so a new position tests reuse independently of weld tolerance.
    auto mixed = many;
    for (const auto& face : outward) {
        const Vec3 offset(10, 2, 0);
        mixed.insert(mixed.begin() + 1,
            tri(face.p0 + offset, face.p1 + offset, face.p2 + offset));
    }
    std::vector<Vec3> speeds(mixed.size() * 3, Vec3(0.0f));
    std::fill(speeds.begin() + 3, speeds.begin() + 15, Vec3(2, 0, 0));
    MatterGrainColliderUpdate cold, warm, changed;
    assert(prepareMatterGrainColliders(mixed, &speeds, .5f, nullptr, cold, error));
    assert(!cold.partial && cold.fixed && cold.data.closed_faces == 4);
    assert(cold.data.nodes.size() < 2 * mixed.size());
    assert(cold.data.velocities.size() == 3 * mixed.size());
    for (std::size_t i = 0; i < many.size(); ++i) {
        assert(cold.data.velocities[i * 3].x == 0);
    }
    for (std::size_t f = 1; f <= 4; ++f) {
        mixed[f].p0.x += 1;
        mixed[f].p1.x += 1;
        mixed[f].p2.x += 1;
    }
    assert(prepareMatterGrainColliders(mixed, &speeds, .5f, cold.fixed, warm, error));
    assert(warm.partial && warm.fixed == cold.fixed && warm.data.closed_faces == 4);
    assert(warm.data.vertices.size() == 12 && warm.data.nodes.size() == 1);
    assert(warm.data.nodes[0].low[0] == 10 && warm.data.nodes[0].high[0] == 12);
    assert(warm.data.nodes[0].first == (0x80000000u | 100u));
    assert(warm.root.second + warm.data.nodes.size() == cold.data.nodes.size());
    assert(buildMatterGrainColliderBvh(mixed, result, error, &speeds, .5f));
    std::vector<uint32_t> reference(mixed.size());
    for (std::size_t i = 0; i < mixed.size(); ++i) {
        reference[result.source_faces[i]] = result.surface_patches[i];
    }
    for (std::size_t i = 0; i < mixed.size(); ++i) {
        assert(reference[cold.data.source_faces[i]] == cold.data.surface_patches[i]);
    }
    mixed[6].p1.x += .125f;
    assert(prepareMatterGrainColliders(mixed, &speeds, .5f, warm.fixed, changed, error));
    assert(!changed.partial && changed.fixed != warm.fixed);
    // A shared seam needs the global patch and shell builder.
    std::vector<Vec3> seam(6, Vec3(0.0f));
    seam[3] = Vec3(1, 0, 0);
    assert(prepareMatterGrainColliders({a, b}, &seam, .5f, nullptr, changed, error));
    assert(!changed.fixed && !changed.partial);
    assert(changed.data.surface_patches[0] == changed.data.surface_patches[1]);
    std::printf("PASS grain collider BVH (patches, transactional, sweep bounds, velocities, shells)\n");
}
