#include "Mech/MechScene.h"
#include "Game/InputMap.h"
#include "MeshEdit/SplineSurfaceAuthoring.h"
#include "scene_data.h"
#include "Ray.h"
#include "globals.h"
#include <algorithm>
#include <limits>
#include <set>

namespace Mech {
namespace {
SceneData*& physicsWorldOwner() {
    static SceneData* owner = nullptr;
    return owner;
}
RayTrophiSim::JoltIntegration::JoltWorld*& physicsWorldSlot(SceneData& scene) {
    auto*& owner = physicsWorldOwner();
    static RayTrophiSim::JoltIntegration::JoltWorld* world = nullptr;
    if (owner != &scene) {
        world = nullptr;
        owner = &scene;
    }
    return world;
}
} // namespace

void setPhysicsWorld(SceneData& scene, RayTrophiSim::JoltIntegration::JoltWorld* world) {
    auto*& slot = physicsWorldSlot(scene);
    if (slot != world) {
        for (auto& [name, item] : instances(scene)) {
            if (item.vehicle) {
                item.vehicle.reset();
            }
        }
        slot = world;
    }
}

void clearVehiclesForWorld(RayTrophiSim::JoltIntegration::JoltWorld* world) {
    if (!world) return;
    if (auto* owner = physicsWorldOwner()) {
        for (auto& [name, item] : instances(*owner)) {
            if (item.vehicle && item.vehicle->world() == world) {
                item.vehicle.reset();
            }
        }
        if (physicsWorldSlot(*owner) == world) {
            physicsWorldSlot(*owner) = nullptr;
        }
    }
}

bool hasActiveVehicles(const SceneData& scene) {
    for (const auto& [name, item] : instances(const_cast<SceneData&>(scene))) {
        if (item.mode == "vehicle") {
            return true;
        }
    }
    return false;
}

// ProjectManager owns one active document. Clear on newProject, including failed opens.
Instances& instances(SceneData& scene) {
    static SceneData* owner = nullptr;
    static Instances items;
    if (owner != &scene) {
        items.clear();
        owner = &scene;
    }
    return items;
}

namespace {
TriangleMesh* mesh(SceneData& scene, const std::string& object) {
    auto* node = scene.getFlatNodeMesh(object);
    return node && node->transform ? node : nullptr;
}

bool place(TriangleMesh& node, const Matrix4x4& world) {
    if (node.transform->getMatrix() == world) return false;
    node.transform->setCurrent(world * node.transform->base.inverse());
    return true;
}

std::vector<double> suspension(SceneData& scene, const Instance& item) {
    std::vector<double> samples;
    const Vec3 up = item.raw.transform_vector(Vec3(0, 1, 0)).normalize();
    for (const auto& wheel : item.rig.wheels) {
        const auto& parts = item.rig.parts;
        const auto& part = *std::find_if(parts.begin(), parts.end(),
            [&](const Part& p) { return p.id == wheel.part; });
        const auto center = item.raw.transform_point(part.pivot);
        const auto height = static_cast<float>(wheel.travel + wheel.radius);
        Ray ray(center + up * height, up * -1.f);
        MeshEdit::SurfaceSnapResult hit;
        bool found = MeshEdit::raycastSurface(scene, ray, MeshEdit::SurfaceFilter::MeshAndTerrain,
                                              hit, mesh(scene, part.object));
        if (found && (hit.object_name == item.rig.body.object ||
                      item.bind.count(hit.object_name))) {
            found = MeshEdit::raycastSurface(scene, ray, MeshEdit::SurfaceFilter::TerrainOnly, hit);
        }
        samples.push_back(found ? (hit.position - center).dot(up) + wheel.radius : -wheel.travel);
    }
    return samples;
}

void computeLocalBounds(const TriangleMesh& node, Vec3& outMin, Vec3& outMax) {
    const size_t count = node.geometry ? node.geometry->get_vertex_count() : 0;
    // get_positions() is the world-space mirror. Rest positions are local; without them undo the transform.
    const Vec3* rest = node.geometry ? node.geometry->get_positions_orig() : nullptr;
    const Vec3* pos = rest ? rest : node.geometry ? node.geometry->get_positions() : nullptr;
    const Matrix4x4 toLocal = rest || !node.transform ? Matrix4x4::identity() : node.transform->getMatrix().inverse();
    if (!pos || count == 0) {
        outMin = Vec3(-0.9f, -0.2f, -1.8f);
        outMax = Vec3(0.9f, 0.5f, 1.8f);
        return;
    }
    outMin = Vec3((std::numeric_limits<float>::max)());
    outMax = Vec3((std::numeric_limits<float>::lowest)());
    for (size_t i = 0; i < count; ++i) {
        const Vec3 v = toLocal.transform_point(pos[i]);
        outMin.x = (std::min)(outMin.x, v.x);
        outMin.y = (std::min)(outMin.y, v.y);
        outMin.z = (std::min)(outMin.z, v.z);
        outMax.x = (std::max)(outMax.x, v.x);
        outMax.y = (std::max)(outMax.y, v.y);
        outMax.z = (std::max)(outMax.z, v.z);
    }
}

void applyVehicleInputMap(Instance& item) {
    const auto pad = Game::primaryGamepad();
    if (!pad.connected) return;
    if (pad.right_trigger > 0.02f || pad.left_trigger > 0.02f) {
        item.channels["throttle"] = static_cast<double>(pad.right_trigger);
        item.channels["brake"] = static_cast<double>(pad.left_trigger);
    }
    if (std::abs(pad.left_x) > 0.05f) {
        item.channels["steer"] = static_cast<double>(pad.left_x);
    }
    if (pad.b) {
        item.channels["handbrake"] = 1.0;
    }
}

bool prepareVehicle(SceneData& scene, Instance& item) {
    if (item.mode != "vehicle") return false;
    auto* jolt = physicsWorldSlot(scene);
    if (!jolt) return false;
    auto* body = mesh(scene, item.rig.body.object);
    if (!body) return false;
    if (!item.vehicle || !item.vehicle->valid()) {
        item.vehicle = std::make_shared<VehicleJolt>();
        Vec3 bMin, bMax;
        computeLocalBounds(*body, bMin, bMax);
        std::string err;
        if (!item.vehicle->create(*jolt, item.rig, item.raw, err, bMin, bMax)) {
            SCENE_LOG_WARN("[Mech] vehicle create: " + err);
            item.vehicle.reset();
            return false;
        }
    }
    applyVehicleInputMap(item);
    item.vehicle->applyChannels(item.channels);
    return true;
}

bool advance(SceneData& scene, Instance& item, double dt, bool allowVehicleSync) {
    auto* body = mesh(scene, item.rig.body.object);
    if (!body) return false;
    Pose pose;
    if (item.mode == "vehicle") {
        if (!allowVehicleSync || !item.vehicle || !item.vehicle->valid()) {
            return false; // Never silently fall back to kinematic
        }
        item.vehicle->syncFromPhysics(item.rig, item.channels, item.state, dt, item.raw, pose);
    } else {
        const auto world = body->transform->getMatrix();
        const auto prior = item.raw;
        if (!(world == item.applied)) item.raw = world;
        const Vec3 delta = item.raw.transform_point(Vec3(0.f)) - prior.transform_point(Vec3(0.f));
        const Vec3 forward = item.raw.transform_vector(Vec3(0, 0, 1)).normalize();
        const double distance = delta.dot(forward);
        pose = evaluate(item.rig, item.channels, item.state, dt, distance, suspension(scene, item));
    }
    item.applied = item.raw * pose.tilt;
    bool changed = place(*body, item.applied);
    std::map<std::string, const Part*> byId;
    for (const auto& p : item.rig.parts) byId.emplace(p.id, &p);
    for (const auto& p : item.rig.parts) {
        auto* node = mesh(scene, p.object);
        if (!node) continue;
        auto motion = pose.local.at(p.id);
        for (auto parent = p.parent; !parent.empty(); parent = byId.at(parent)->parent) {
            motion = pose.local.at(parent) * motion;
        }
        const auto target = item.applied * motion * item.bind.at(p.object);
        changed |= place(*node, target);
        const auto vis = item.state.visible.find(p.id);
        if (vis != item.state.visible.end() && node->visible != vis->second) {
            node->visible = vis->second;
            changed = true;
        }
    }
    return changed;
}

Json matrix(const Matrix4x4& m) {
    Json data = Json::array();
    for (const auto& row : m.m) {
        for (float x : row) data.push_back(x);
    }
    return data;
}

Matrix4x4 matrix(const Json& data) {
    if (!data.is_array() || data.size() != 16) throw std::invalid_argument("matrix");
    Matrix4x4 m;
    size_t i = 0;
    for (auto& row : m.m) {
        for (float& x : row) {
            x = data.at(i++).get<float>();
            if (!std::isfinite(x)) throw std::invalid_argument("matrix value");
        }
    }
    return m;
}
}

bool bindRig(SceneData& scene, Instance& item, std::string& error) {
    auto* body = mesh(scene, item.rig.body.object);
    if (!body) {
        error = "missing body object: " + item.rig.body.object;
        return false;
    }
    item.raw = item.applied = body->transform->getMatrix();
    const auto inverse = item.raw.inverse();
    std::set<const Transform*> used{body->transform.get()};
    for (const auto& part : item.rig.parts) {
        auto* node = mesh(scene, part.object);
        if (!node || !used.insert(node->transform.get()).second) {
            error = "missing or shared object transform: " + part.object;
            return false;
        }
        item.bind[part.object] = inverse * node->transform->getMatrix();
        item.visibility[part.object] = node->visible;
    }
    for (const auto& [name, other] : instances(scene)) {
        if (other.rig.body.object == item.rig.body.object || other.bind.count(item.rig.body.object)
            || item.bind.count(other.rig.body.object)) {
            error = "object already bound by " + name;
            return false;
        }
        for (const auto& part : item.rig.parts) {
            if (other.bind.count(part.object)) {
                error = "part already bound by " + name;
                return false;
            }
        }
    }
    return true;
}

void restore(SceneData& scene, Instance& item) {
    item.vehicle.reset();
    if (auto* body = mesh(scene, item.rig.body.object)) place(*body, item.raw);
    for (const auto& [object, local] : item.bind) {
        if (auto* node = mesh(scene, object)) {
            place(*node, item.raw * local);
            node->visible = item.visibility.at(object);
        }
    }
    g_gpu_refit_pending = true;
}

bool tickBeforePhysics(SceneData& scene, double dt) {
    bool changed = false;
    for (auto& [name, item] : instances(scene)) {
        if (item.mode == "vehicle") {
            prepareVehicle(scene, item);
        } else {
            changed |= advance(scene, item, std::max(0., dt), false);
        }
    }
    if (changed) g_gpu_refit_pending = true;
    return changed;
}

bool tickAfterPhysics(SceneData& scene, double dt) {
    bool changed = false;
    for (auto& [name, item] : instances(scene)) {
        if (item.mode == "vehicle") {
            changed |= advance(scene, item, std::max(0., dt), true);
        }
    }
    if (changed) g_gpu_refit_pending = true;
    return changed;
}

bool tick(SceneData& scene, double dt) {
    bool changed = tickBeforePhysics(scene, dt);
    changed |= tickAfterPhysics(scene, dt);
    return changed;
}

Json saveScene(SceneData& scene) {
    auto data = Json::object();
    for (const auto& [name, item] : instances(scene)) {
        auto& entry = data[name];
        entry = {{"definition", serialize(item.rig)}, {"state", saveState(item.state)},
                 {"channels", item.channels}, {"mode", item.mode}, {"raw", matrix(item.raw)},
                 {"visibility", item.visibility}};
        for (const auto& [key, bind] : item.bind) entry["bind"][key] = matrix(bind);
    }
    return data;
}

void loadScene(SceneData& scene, const Json& data) {
    auto& items = instances(scene);
    items.clear();
    if (!data.is_object()) return;
    for (const auto& [name, entry] : data.items()) {
        try {
            Instance item;
            std::string error;
            if (!parse(entry.at("definition"), item.rig, error) ||
                !loadState(entry.at("state"), item.state, error) ||
                !bindRig(scene, item, error)) throw std::invalid_argument(error);
            entry.at("channels").get_to(item.channels);
            item.mode = entry.value("mode", std::string("kinematic"));
            item.raw = matrix(entry.at("raw"));
            for (auto& [key, bind] : item.bind) {
                bind = matrix(entry.at("bind").at(key));
                item.visibility[key] = entry.at("visibility").at(key).get<bool>();
            }
            items.emplace(name, std::move(item));
        } catch (const std::exception& e) {
            SCENE_LOG_WARN("[Mech] " + name + ": " + e.what());
        }
    }
    tick(scene, 0.);
}
} // namespace Mech
