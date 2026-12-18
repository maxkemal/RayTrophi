#include "Fluid/MatterGrainObjectBvh.h"
#include "MatterGrainTopology.h"
#include "Fluid/MatterGrain.h"
#include "Fluid/MatterGrainColliderBvh.h"
#include "SurfaceMeshCache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>

namespace RayTrophiSim::Fluid {
namespace {
using Node = MatterGrainBvhNode;
constexpr uint32_t leaf = 0x80000000u;

struct Record {
    float x, y, z, w;
};
using Pose = std::array<Record, 8>;
static_assert(sizeof(Pose) == 128 && sizeof(Vec3) == 12);

struct Object {
    std::string key;
    uint32_t first = 0;
    MatterGrainColliderBvh tree;
    // Anchors in the BLAS vertex order, chosen once on the reference surface.
    std::size_t along = 0;
    std::size_t across = 0;
};

Vec3 vertex(const SurfaceMeshTriangle& t, std::size_t corner) {
    return corner == 0 ? t.p0 : (corner == 1 ? t.p1 : t.p2);
}

bool finitePoint(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool buildObject(Object& object, const std::vector<SurfaceMeshTriangle>& triangles,
                 uint32_t end, std::string& error) {
    std::vector<SurfaceMeshTriangle> faces(triangles.begin() + object.first,
        triangles.begin() + end);
    if (!buildGrainObjectTree(faces, object.tree, error)) {
        return false;
    }
    const auto& v = object.tree.vertices;
    float length = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        const float d = (v[i] - v[0]).length_squared();
        if (d > length) {
            object.along = i;
            length = d;
        }
    }
    const auto line = v[object.along] - v[0];
    float area = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        const float d = line.cross(v[i] - v[0]).length_squared();
        if (d > area) {
            object.across = i;
            area = d;
        }
    }
    return true;
}

struct Frame {
    Vec3 axis[3];

    bool set(const Vec3& x, const Vec3& y) {
        const Vec3 z = x.cross(y);
        const float lx = x.length();
        const float lz = z.length();
        if (!(lx > 0 && lz > 0 && std::isfinite(lx) && std::isfinite(lz))) {
            return false;
        }
        axis[0] = x * (1.0f / lx);
        axis[2] = z * (1.0f / lz);
        axis[1] = axis[2].cross(axis[0]);
        return true;
    }

    Vec3 row(int i, const Frame& reference) const {
        return reference.axis[0] * axis[0][i] + reference.axis[1] * axis[1][i] +
            reference.axis[2] * axis[2][i];
    }
};

// The fit loop runs twice per vertex. Keep the residual in registers even
// in incremental builds where Vec3 constructors/operators are out of line.
float residualSquared(const Record* rows, const Vec3& point, const Vec3& origin,
                      const Vec3& expected) {
    const float x = point.x - origin.x;
    const float y = point.y - origin.y;
    const float z = point.z - origin.z;
    const auto apply = [=](const Record& r) {
        return r.x * x + r.y * y + r.z * z + r.w;
    };
    const float dx = apply(rows[0]) - expected.x;
    const float dy = apply(rows[1]) - expected.y;
    const float dz = apply(rows[2]) - expected.z;
    return dx * dx + dy * dy + dz * dz;
}

struct Sample {
    const std::vector<SurfaceMeshTriangle>& triangles;
    const std::vector<Vec3>& velocities;
    const Object& object;

    std::size_t source(std::size_t i) const {
        return object.first + object.tree.source_faces[i / 3];
    }
    Vec3 position(std::size_t i) const {
        return vertex(triangles[source(i)], i % 3);
    }
    Vec3 speed(std::size_t i) const {
        return velocities.empty() ? Vec3(0.0f) : velocities[3 * source(i) + i % 3];
    }
};

enum class Fit { Rigid, Raw, Rebuild };

// Recover the two endpoint frames from flat data. Never assume that an OBB,
// object name or scene revision implies rigid motion. Check every corner.
Fit fitPose(const Sample& sample, float dt, float tolerance, Pose& pose) {
    const auto& obj = sample.object;
    const auto& v = obj.tree.vertices;
    const auto a = obj.along;
    const auto b = obj.across;
    const auto origin = sample.position(0);
    const auto speed = sample.speed(0);
    // Exact stationary geometry is common. Avoid reconstructing unchanged
    // coordinates from a floating-point basis and introducing artificial drift.
    bool unchanged = true;
    for (std::size_t i = 0; unchanged && i < v.size(); ++i) {
        const auto p = sample.position(i);
        const auto u = sample.speed(i);
        unchanged = p.x == v[i].x && p.y == v[i].y && p.z == v[i].z &&
            u.x == speed.x && u.y == speed.y && u.z == speed.z;
    }
    if (unchanged && finitePoint(speed)) {
        pose[1].x = pose[2].y = pose[3].z = 1;
        pose[4].w = speed.x;
        pose[5].w = speed.y;
        pose[6].w = speed.z;
        return Fit::Rigid;
    }
    const auto x = sample.position(a) - origin;
    const auto y = sample.position(b) - origin;
    Frame reference, end, start;
    if (!reference.set(v[a] - v[0], v[b] - v[0]) || !end.set(x, y)) {
        return Fit::Rebuild;
    }
    bool raw = !start.set(x - (sample.speed(a) - speed) * dt,
        y - (sample.speed(b) - speed) * dt);
    pose[0] = {v[0].x, v[0].y, v[0].z, 0};
    for (int i = 0; i < 3; ++i) {
        const auto r = end.row(i, reference);
        const auto dv = raw ? Vec3(0.0f) : (r - start.row(i, reference)) * (1.0f / dt);
        pose[1 + i] = {r.x, r.y, r.z, origin[i]};
        pose[4 + i] = {dv.x, dv.y, dv.z, speed[i]};
    }
    const float tol2 = tolerance * tolerance;
    const Vec3 zero(0.0f);
    for (std::size_t face = 0; face < obj.tree.source_faces.size(); ++face) {
        const auto source = obj.first + obj.tree.source_faces[face];
        const auto& t = sample.triangles[source];
        const Vec3* points[] = {&t.p0, &t.p1, &t.p2};
        for (std::size_t k = 0; k < 3; ++k) {
            const auto& referencePoint = v[3 * face + k];
            if (!(residualSquared(&pose[1], referencePoint, v[0], *points[k]) <= tol2)) {
                return Fit::Rebuild;
            }
            if (!raw) {
                const auto& u = sample.velocities.empty() ? zero : sample.velocities[3 * source + k];
                const float error2 = residualSquared(&pose[4], referencePoint, v[0], u);
                raw = !(error2 * dt * dt <= tol2);
            }
        }
    }
    return raw ? Fit::Raw : Fit::Rigid;
}

// The TLAS references the roots of the per-object BLASes. Median splitting
// bounds depth. GPU refit recomputes all bounds, including the TLAS root.
uint32_t linkObjects(std::vector<Node>& nodes, std::vector<uint32_t>& roots,
                     std::size_t first, std::size_t end) {
    if (end - first == 1) {
        return roots[first];
    }
    Node parent = nodes[roots[first]];
    for (auto i = first + 1; i < end; ++i) {
        const auto& child = nodes[roots[i]];
        for (int k = 0; k < 3; ++k) {
            parent.low[k] = std::min(parent.low[k], child.low[k]);
            parent.high[k] = std::max(parent.high[k], child.high[k]);
        }
    }
    int axis = 0;
    for (int k = 1; k < 3; ++k) {
        if (parent.high[k] - parent.low[k] > parent.high[axis] - parent.low[axis]) {
            axis = k;
        }
    }
    const auto mid = first + (end - first) / 2;
    std::nth_element(roots.begin() + first, roots.begin() + mid, roots.begin() + end,
        [&](uint32_t a, uint32_t b) {
            const auto ca = nodes[a].low[axis] + nodes[a].high[axis];
            const auto cb = nodes[b].low[axis] + nodes[b].high[axis];
            return ca == cb ? a < b : ca < cb;
        });
    parent.first = linkObjects(nodes, roots, first, mid);
    parent.second = linkObjects(nodes, roots, mid, end);
    nodes.push_back(parent);
    return static_cast<uint32_t>(nodes.size() - 1);
}

struct Level {
    uint32_t first;
    uint32_t count;
};
} // namespace

struct MatterGrainObjectCache {
    std::vector<Object> objects;
    std::vector<Level> levels;
};

std::size_t grainInstanceBytes(std::size_t faces, const MatterGrainMotion* motion) {
    if (!motion || !faces || motion->collider_starts.empty() ||
        motion->collider_starts.size() != motion->collider_keys.size() ||
        motion->collider_starts.front() != 0 || faces > UINT32_MAX / 18u) {
        return 0;
    }
    std::size_t end = faces;
    for (auto it = motion->collider_starts.rbegin(); it != motion->collider_starts.rend(); ++it) {
        if (*it >= end) {
            return 0;
        }
        end = *it;
    }
    return motion->collider_starts.size() * sizeof(Pose) + faces * 3 * sizeof(Record);
}

namespace {
struct Transfer {
    SimulationComputeContext& compute;
    MatterGrainStepReport& report;
    std::string& error;
    bool pending = false;

    ~Transfer() {
        if (pending) {
            compute.endTransferBatch();
        }
    }

    bool finishUploads() {
        if (!pending) {
            return true;
        }
        pending = false;
        if (!compute.endTransferBatch()) {
            error = "DEM object transfer batch failed";
            return false;
        }
        return true;
    }

    template<class T>
    bool upload(ComputeBufferHandle handle, const std::vector<T>& data, std::size_t offset = 0) {
        const auto bytes = data.size() * sizeof(T);
        // Cold uploads otherwise each submit and fence independently.
        // Close before the first refit so its shader sees every copy.
        if (!pending) {
            compute.beginTransferBatch();
            pending = true;
        }
        if (!compute.uploadBuffer(handle, data.data(), bytes, offset)) {
            error = "DEM object buffer upload failed";
            return false;
        }
        report.collider_upload_bytes += bytes;
        return true;
    }
};

void appendGeometry(const Object& obj, uint32_t owner, std::vector<Record>& reference,
                    std::vector<uint32_t>& patches) {
    for (const auto& p : obj.tree.vertices) {
        Record record{p.x, p.y, p.z, 0};
        std::memcpy(&record.w, &owner, sizeof(owner));
        reference.push_back(record);
    }
    for (auto patch : obj.tree.surface_patches) {
        // Object intervals are disjoint. Addition preserves the two shell bits.
        patches.push_back(patch + obj.first);
    }
}

bool uploadTopology(Transfer& transfer, MatterGrainGpuRuntime& runtime,
                    MatterGrainObjectCache& cache) {
    std::vector<Node> nodes;
    std::vector<uint32_t> roots, patches;
    std::vector<Record> reference;
    std::size_t nodeCount = 0;
    std::size_t vertexCount = 0;
    for (const auto& obj : cache.objects) {
        nodeCount += obj.tree.nodes.size();
        vertexCount += obj.tree.vertices.size();
    }
    nodes.reserve(nodeCount + cache.objects.size());
    roots.reserve(cache.objects.size());
    patches.reserve(vertexCount / 3);
    reference.reserve(vertexCount);
    for (uint32_t owner = 0; owner < cache.objects.size(); ++owner) {
        const auto& obj = cache.objects[owner];
        const auto base = static_cast<uint32_t>(nodes.size());
        roots.push_back(base);
        for (auto node : obj.tree.nodes) {
            if (node.first & leaf) {
                node.first += obj.first;
            } else {
                node.first += base;
                node.second += base;
            }
            nodes.push_back(node);
        }
        appendGeometry(obj, owner, reference, patches);
    }
    const auto root = linkObjects(nodes, roots, 0, roots.size());
    std::vector<uint32_t> order{root};
    order.reserve(nodes.size());
    std::vector<Node> packed;
    packed.reserve(nodes.size());
    cache.levels.clear();
    while (packed.size() < order.size()) {
        const auto begin = static_cast<uint32_t>(packed.size());
        const auto end = static_cast<uint32_t>(order.size());
        cache.levels.push_back({begin, end - begin});
        for (uint32_t i = begin; i < end; ++i) {
            auto node = nodes[order[i]];
            if (!(node.first & leaf)) {
                order.push_back(node.first);
                order.push_back(node.second);
                node.first = static_cast<uint32_t>(order.size() - 2);
                node.second = node.first + 1;
            }
            packed.push_back(node);
        }
    }
    runtime.collider_node_count = static_cast<uint32_t>(packed.size());
    return transfer.upload(runtime.collider_nodes, packed) &&
        transfer.upload(runtime.collider_patches, patches) &&
        transfer.upload(runtime.collider_instances, reference, cache.objects.size() * sizeof(Pose));
}

bool refit(Transfer& transfer, MatterGrainGpuRuntime& runtime, uint32_t faces, float dt) {
    const auto& cache = *runtime.collider_objects;
    const ComputeBufferHandle handles[] = {runtime.collider_instances,
        runtime.triangles, runtime.collider_nodes};
    struct Push {
        uint32_t mode, count, base, faces, objects;
        float dt;
    };
    static_assert(sizeof(Push) == 24);
    const auto submit = [&](uint32_t mode, Level level) {
        const Push push{mode, level.count, level.first, faces,
            static_cast<uint32_t>(cache.objects.size()), dt};
        ComputeDispatch cmd;
        cmd.kernel = "sim_dem_object_refit";
        cmd.buffers = handles;
        cmd.buffer_count = 3;
        cmd.constants = &push;
        cmd.constants_size = sizeof(push);
        const uint32_t groups = (level.count + 127u) / 128u;
        cmd.groups.groups_x = std::min(groups, 65535u);
        cmd.groups.groups_y = (groups + cmd.groups.groups_x - 1) / cmd.groups.groups_x;
        if (!transfer.compute.dispatch(cmd)) {
            transfer.error = "DEM object refit failed: check sim_dem_object_refit.spv";
            return false;
        }
        ++transfer.report.collider_refit_dispatches;
        return true;
    };
    if (!submit(0, {0, 3 * faces})) {
        return false;
    }
    for (auto it = cache.levels.rbegin(); it != cache.levels.rend(); ++it) {
        if (!submit(1, *it)) {
            return false;
        }
    }
    return true;
}
} // namespace

bool updateGrainObjects(SimulationComputeContext& compute, MatterGrainGpuRuntime& runtime,
    const std::vector<SurfaceMeshTriangle>& triangles, const MatterGrainMotion& motion,
    float dt, float positionTolerance, MatterGrainStepReport& report, std::string& error) {
    const auto count = static_cast<uint32_t>(motion.collider_starts.size());
    const auto faces = static_cast<uint32_t>(triangles.size());
    const auto& speeds = motion.triangle_velocity;
    bool dirty = !runtime.collider_uploaded || !runtime.collider_objects;
    runtime.collider_uploaded = false;
    runtime.collider_static_tree.reset();
    if (!runtime.collider_objects) {
        runtime.collider_objects = std::make_shared<MatterGrainObjectCache>();
    }
    auto& cache = *runtime.collider_objects;
    dirty = dirty || cache.objects.size() != count;
    cache.objects.resize(count);
    report.collider_objects = count;
    std::vector<Pose> poses(count, Pose{});
    std::vector<uint32_t> replaced;
    Transfer transfer{compute, report, error};
    for (uint32_t i = 0; i < count; ++i) {
        auto& obj = cache.objects[i];
        const uint32_t first = motion.collider_starts[i];
        const uint32_t end = i + 1 == count ? faces : motion.collider_starts[i + 1];
        const Sample sample{triangles, speeds, obj};
        const bool match = obj.key == motion.collider_keys[i] &&
            obj.tree.source_faces.size() == end - first;
        dirty = dirty || obj.first != first || obj.tree.source_faces.size() != end - first;
        obj.first = first;
        auto fit = match ? fitPose(sample, dt, positionTolerance, poses[i]) : Fit::Rebuild;
        if (fit == Fit::Rebuild) {
            Object replacement;
            replacement.first = first;
            replacement.key = motion.collider_keys[i];
            if (!buildObject(replacement, triangles, end, error)) {
                return false;
            }
            if (!dirty) {
                replaced.push_back(i);
            }
            obj = std::move(replacement);
            ++report.collider_blas_builds;
            poses[i] = {};
            fit = fitPose(sample, dt, positionTolerance, poses[i]);
        }
        if (fit != Fit::Rigid) {
            // Non-rigid velocities or a poorly conditioned frame: use the
            // original positions and speeds in the current BLAS leaf order.
            poses[i][7].x = 1;
            ++report.collider_raw_objects;
            std::vector<Vec3> points, velocity;
            points.reserve(obj.tree.vertices.size());
            velocity.reserve(obj.tree.vertices.size());
            for (std::size_t k = 0; k < obj.tree.vertices.size(); ++k) {
                const auto v = sample.speed(k);
                if (!finitePoint(v)) {
                    error = "DEM object has a nonfinite vertex velocity";
                    return false;
                }
                points.push_back(sample.position(k));
                velocity.push_back(v);
            }
            if (!transfer.upload(runtime.triangles, points, 3ull * first * sizeof(Vec3)) ||
                !transfer.upload(runtime.triangles, velocity,
                    3ull * (faces + first) * sizeof(Vec3))) {
                return false;
            }
        }
    }
    // Match the flat solver's weld scale and directed-edge connectivity. Keep
    // the reference classification stable through rigid motion. Deformation
    // can open a seam on a neighbour, so also refresh unchanged BLAS flags.
    if (dirty || !replaced.empty()) {
        const auto shells = grainReferenceShells(triangles);
        runtime.collider_closed_faces = 0;
        std::vector<uint32_t> patches;
        for (auto& object : cache.objects) {
            assignGrainShells(object.tree, object.first, shells);
            runtime.collider_closed_faces += object.tree.closed_faces;
            if (!dirty) {
                for (auto patch : object.tree.surface_patches) {
                    patches.push_back(patch + object.first);
                }
            }
        }
        if (!dirty && !transfer.upload(runtime.collider_patches, patches)) {
            return false;
        }
    }
    if (dirty) {
        if (!uploadTopology(transfer, runtime, cache)) {
            return false;
        }
    } else {
        // Median splitting fixes the node links and leaf sizes for a given
        // face count. Only the reordered vertices and patch IDs have changed.
        for (auto i : replaced) {
            const auto& obj = cache.objects[i];
            std::vector<Record> reference;
            std::vector<uint32_t> patches;
            appendGeometry(obj, i, reference, patches);
            const auto offset = count * sizeof(Pose) + 3ull * obj.first * sizeof(Record);
            if (!transfer.upload(runtime.collider_instances, reference, offset)) {
                return false;
            }
        }
    }
    if (!transfer.upload(runtime.collider_instances, poses) ||
        !transfer.finishUploads() ||
        !refit(transfer, runtime, faces, dt)) {
        return false;
    }
    runtime.collider_velocity_offset = speeds.empty() ? 0u : 9u * faces;
    runtime.collider_uploaded = true;
    return true;
}

} // namespace RayTrophiSim::Fluid
