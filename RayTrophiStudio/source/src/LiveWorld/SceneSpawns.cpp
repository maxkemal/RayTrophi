#include "LiveWorld/SceneSpawns.h"

#include "DNA/GeometryDetail.h"
#include "Hittable.h"
#include "Matrix4x4.h"
#include "Transform.h"
#include "TriangleMesh.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace LiveWorld {
namespace {

bool finite(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

std::string refuse(const SpawnRequest& request, const std::string& why) {
    return "spawn '" + request.source + "': " + why;
}

bool checkRequest(const SpawnRequest& request, std::string& error) {
    if (request.source.empty()) {
        error = refuse(request, "source is empty");
    } else if (!finite(request.at) || !finite(request.rotation_deg) || !finite(request.scale)) {
        error = refuse(request, "at, rotation and scale must be finite");
    } else if (request.scale.x < 1e-6f || request.scale.y < 1e-6f || request.scale.z < 1e-6f) {
        error = refuse(request, "scale must be positive"); // a mirrored copy would show its inside
    } else {
        return true;
    }
    return false;
}

bool attach(const SceneSpawns::Hooks& hooks, const SpawnRecord& record,
            const SpawnBirth& birth, std::string& error) {
    if (!record.request.collision && !record.request.rigid_body) return true;
    if (hooks.attach && hooks.rollback && hooks.attach(record, birth)) return true;
    error = refuse(record.request, "collision body failed for " + record.node);
    return false;
}

Matrix4x4 placed(const SpawnRequest& request, const Matrix4x4& source) {
    Matrix4x4 own = source;
    own.m[0][3] = own.m[1][3] = own.m[2][3] = 0.0f;
    return Matrix4x4::composeTRS(request.at, request.rotation_deg, request.scale) * own;
}

// Local positions and normals, made from the world ones where a mesh never had them.
void ensureLocal(DNA::GeometryDetail& g, const Matrix4x4& source) {
    const auto derive = [&](const char* local, const char* world, bool normal) {
        if (g.has_attribute(local) || !g.has_attribute(world)) {
            return;
        }
        g.add_attribute<Vec3>(local);
        const Vec3* from = g.get_attribute_data<Vec3>(world);
        Vec3* to = g.get_attribute_data_mut<Vec3>(local);
        // Inverse of the normal matrix (inverse transpose) is the plain transpose.
        const Matrix4x4 back = normal ? source.transpose() : source.inverse();
        for (size_t i = 0; i < g.get_vertex_count(); ++i) {
            to[i] = normal ? back.transform_vector(from[i]).normalize()
                           : back.transform_point(from[i]);
        }
    };
    derive("P_orig", "P", false);
    derive("N_orig", "N", true);
}

void writeWorldMirror(DNA::GeometryDetail& g, const Transform& transform) {
    const Matrix4x4 matrix = transform.getFinal();
    const Matrix4x4 normals = transform.getNormalTransform();
    const Vec3* local_p = g.get_attribute_data<Vec3>("P_orig");
    const Vec3* local_n = g.get_attribute_data<Vec3>("N_orig");
    Vec3* world_p = g.get_attribute_data_mut<Vec3>("P");
    Vec3* world_n = g.get_attribute_data_mut<Vec3>("N");
    for (size_t i = 0; i < g.get_vertex_count(); ++i) {
        if (local_p && world_p) {
            world_p[i] = matrix.transform_point(local_p[i]);
        }
        if (local_n && world_n) {
            world_n[i] = normals.transform_vector(local_n[i]).normalize();
        }
    }
}

std::shared_ptr<TriangleMesh> makeMesh(std::shared_ptr<DNA::GeometryDetail> geometry,
                                       const Matrix4x4& source, const SpawnRequest& request) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->geometry = std::move(geometry);
    mesh->transform = std::make_shared<Transform>(placed(request, source));
    mesh->transient = true;
    ensureLocal(*mesh->geometry, source);
    writeWorldMirror(*mesh->geometry, *mesh->transform);
    return mesh;
}

const char* unusable(const TriangleMesh& mesh) {
    if (!mesh.geometry || mesh.num_triangles() == 0) return "source has no triangles";
    if (mesh.terrain_id >= 0) return "source is a terrain";
    if (mesh.hasSkinWeights()) return "source has a skeleton; living animals come with package A4";
    return nullptr;
}

} // namespace

bool SceneSpawns::spawn(SceneObjects& objects, std::span<const SpawnRequest> requests,
                        std::vector<SpawnHandle>& handles, std::string& error,
                        const Hooks& hooks) {
    handles.clear();
    // One pass over the scene for all requests. Several meshes may share a node name (one per
    // material); they are one object and are copied together.
    std::unordered_map<std::string, std::vector<std::shared_ptr<TriangleMesh>>> sources;
    std::unordered_set<EntityKey, EntityKeyHash> keys;
    for (const SpawnRequest& request : requests) {
        if (!checkRequest(request, error)) {
            return false;
        }
        if (request.key.valid() &&
            (registry_.findKey(request.key) || !keys.insert(request.key).second)) {
            error = refuse(request, "its key is already alive");
            return false;
        }
        sources[request.source];
    }
    for (const auto& object : objects) {
        if (!object || !object->isTriangleMesh()) {
            continue;
        }
        auto mesh = std::static_pointer_cast<TriangleMesh>(object);
        const auto it = sources.find(mesh->nodeName);
        if (it != sources.end()) {
            it->second.push_back(std::move(mesh));
        }
    }
    for (const auto& [name, meshes] : sources) {
        const char* why = meshes.empty() || (hooks.source_hidden && hooks.source_hidden(name))
                              ? "no such object in the scene"
                              : nullptr;
        for (const auto& mesh : meshes) {
            why = why ? why : unusable(*mesh);
        }
        if (why) {
            error = "spawn '" + name + "': " + why;
            return false;
        }
    }

    // Everything that can fail or throw happens before the scene is touched.
    std::vector<std::vector<std::shared_ptr<TriangleMesh>>> made;
    made.reserve(requests.size());
    std::vector<bool> own;
    size_t count = 0;
    for (const SpawnRequest& request : requests) {
        auto& meshes = made.emplace_back();
        own.push_back(request.rigid_body);
        for (const auto& source : sources[request.source]) {
            Matrix4x4 matrix =
                source->transform ? source->transform->getFinal() : Matrix4x4::identity();
            auto geometry = std::make_shared<DNA::GeometryDetail>(*source->geometry);
            if (hooks.restore && hooks.restore(*source, *geometry, matrix)) own.back() = true;
            meshes.push_back(makeMesh(std::move(geometry), matrix, request));
            meshes.back()->pointiness = source->pointiness;
            meshes.back()->material_attribs = source->material_attribs;
        }
        count += meshes.size();
    }
    objects.reserve(objects.size() + count);
    handles.reserve(requests.size());
    std::vector<SpawnBirth> births;
    births.reserve(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        handles.push_back(registry_.add(requests[i]));
        const auto& record = *registry_.find(handles.back());
        for (auto& mesh : made[i]) mesh->nodeName = record.node;
        SpawnBirth birth{record.node, own[i] ? "" : requests[i].source, std::move(made[i])};
        if (!attach(hooks, record, birth, error)) {
            for (const auto handle : handles) {
                const auto& item = *registry_.find(handle);
                if (hooks.rollback && (item.request.collision || item.request.rigid_body)) {
                    hooks.rollback(item.node);
                }
                registry_.remove(handle);
            }
            handles.clear();
            return false;
        }
        births.push_back(std::move(birth));
    }
    for (const auto& birth : births) {
        nodes_.insert(birth.node);
        objects.insert(objects.end(), birth.meshes.begin(), birth.meshes.end());
    }
    if (!handles.empty()) {
        report(std::move(births), {}, hooks);
    }
    return true;
}

bool SceneSpawns::spawnGeometry(SceneObjects& objects, const SpawnRequest& request,
                                std::shared_ptr<DNA::GeometryDetail> geometry, SpawnHandle& handle,
                                std::string& error, const Hooks& hooks) {
    handle = {};
    if (!checkRequest(request, error)) {
        return false;
    }
    if (request.key.valid() && registry_.findKey(request.key)) {
        error = refuse(request, "its key is already alive");
        return false;
    }
    const size_t vertices = geometry ? geometry->get_vertex_count() : 0;
    if (vertices == 0 || geometry->indices.size() < 3 || geometry->indices.size() % 3 != 0 ||
        !geometry->has_attribute("P") ||
        std::any_of(geometry->indices.begin(), geometry->indices.end(),
                    [&](uint32_t i) { return i >= vertices; })) {
        error = refuse(request, "geometry needs positions (P) and whole triangles inside them");
        return false;
    }
    if (!geometry->skin_weights.empty()) {
        error = refuse(request, "geometry with a skeleton is not supported");
        return false;
    }
    auto mesh = makeMesh(std::move(geometry), Matrix4x4::identity(), request);
    objects.reserve(objects.size() + 1);
    handle = registry_.add(request);
    mesh->nodeName = registry_.find(handle)->node;
    SpawnBirth birth{mesh->nodeName, "", {mesh}};
    if (!attach(hooks, *registry_.find(handle), birth, error)) {
        if (hooks.rollback) hooks.rollback(mesh->nodeName);
        registry_.remove(handle);
        handle = {};
        return false;
    }
    objects.push_back(mesh);
    nodes_.insert(mesh->nodeName);
    report({std::move(birth)}, {}, hooks);
    return true;
}

size_t SceneSpawns::despawn(SceneObjects& objects, std::span<const SpawnHandle> handles,
                            const Hooks& hooks) {
    std::vector<std::string> nodes;
    for (const SpawnHandle handle : handles) {
        if (const SpawnRecord* record = registry_.find(handle)) {
            nodes.push_back(record->node);
            nodes_.erase(record->node);
            registry_.remove(handle);
        }
    }
    if (nodes.empty()) {
        return 0;
    }
    const std::unordered_set<std::string> gone(nodes.begin(), nodes.end());
    const uint64_t generation = hooks.generation ? hooks.generation() : 0;
    size_t kept = 0;
    for (auto& object : objects) {
        if (object && object->isTriangleMesh() &&
            gone.count(static_cast<const TriangleMesh&>(*object).nodeName)) {
            object->visible = false; // whoever still draws the old scene draws it without this
            retired_.push_back({std::move(object), generation});
        } else {
            objects[kept++] = std::move(object); // order stays: others count on it
        }
    }
    objects.resize(kept);
    if (hooks.removed) {
        hooks.removed(nodes);
    }
    report({}, nodes, hooks);
    return nodes.size();
}

void SceneSpawns::report(std::vector<SpawnBirth> births, const std::vector<std::string>& gone,
                         const Hooks& hooks) {
    const uint64_t from = hooks.generation ? hooks.generation() : 0;
    if (hooks.changed) {
        hooks.changed();
    }
    if (hooks.generation) { // without one nobody can apply the changes
        changes_.record(std::move(births), gone, from, hooks.generation());
    }
}

size_t SceneSpawns::releaseRetired(uint64_t generation) {
    return std::erase_if(retired_, [&](const Retired& r) { return r.generation < generation; });
}

void SceneSpawns::sceneCleared() {
    registry_.clear();
    nodes_.clear();
    retired_.clear();
    changes_.clear();
}

SceneSpawns& sceneSpawns() {
    static SceneSpawns instance;
    return instance;
}

} // namespace LiveWorld
