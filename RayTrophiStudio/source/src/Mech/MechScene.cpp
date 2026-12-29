#include "Mech/MechScene.h"
#include "Mech/MechChaseCamera.h"
#include "Camera.h"
#include "Game/InputMap.h"
#include "MaterialManager.h"
#include "MeshEdit/SplineSurfaceAuthoring.h"
#include "PrincipledBSDF.h"
#include "SpotLight.h"
#include "TerrainManager.h"
#include "scene_data.h"
#include "Ray.h"
#include "globals.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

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

bool matricesClose(const Matrix4x4& a, const Matrix4x4& b) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const float tol = (r < 3 && c == 3) ? 1e-5f : 1e-6f;
            if (std::abs(a.m[r][c] - b.m[r][c]) > tol) {
                return false;
            }
        }
    }
    return true;
}

bool place(TriangleMesh& node, const Matrix4x4& world, Instance* item = nullptr,
           const std::string& key = {}) {
    if (item && !key.empty()) {
        const auto it = item->lastWritten.find(key);
        if (it != item->lastWritten.end() && matricesClose(it->second, world)) {
            return false;
        }
    } else if (matricesClose(node.transform->getMatrix(), world)) {
        return false;
    }
    node.transform->setCurrent(world * node.transform->base.inverse());
    if (item && !key.empty()) {
        item->lastWritten[key] = world;
    }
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

constexpr uint8_t kInputThrottle = 1u << 0;
constexpr uint8_t kInputBrake = 1u << 1;
constexpr uint8_t kInputSteer = 1u << 2;
constexpr uint8_t kInputHandbrake = 1u << 3;

void applyMappedChannel(Instance& item, uint8_t bit, const char* name, bool active, double value) {
    if (active) {
        item.channels[name] = value;
        item.inputDrivenMask |= bit;
    } else if ((item.inputDrivenMask & bit) != 0) {
        item.channels[name] = 0.0;
        item.inputDrivenMask = static_cast<uint8_t>(item.inputDrivenMask & ~bit);
    }
}

void applyVehicleInputMap(Instance& item) {
    if (!item.driver) {
        return;
    }
    const bool hasThrottle = Game::hasInputActionBinding("vehicle.throttle") ||
                             Game::hasInputActionBinding("throttle");
    const bool hasBrake = Game::hasInputActionBinding("vehicle.brake") ||
                          Game::hasInputActionBinding("brake");
    const bool hasSteerL = Game::hasInputActionBinding("vehicle.steer_left") ||
                           Game::hasInputActionBinding("steer_left");
    const bool hasSteerR = Game::hasInputActionBinding("vehicle.steer_right") ||
                           Game::hasInputActionBinding("steer_right");
    const bool hasHandbrake = Game::hasInputActionBinding("vehicle.handbrake") ||
                              Game::hasInputActionBinding("handbrake");

    // Project Input Map bindings override defaults; otherwise use W/S/A/D (+arrows) and Space.
    const bool actThrottle = hasThrottle
        ? (Game::isInputActionActive("vehicle.throttle") || Game::isInputActionActive("throttle"))
        : (Game::isScancodeDown("W") || Game::isScancodeDown("Up"));
    const bool actBrake = hasBrake
        ? (Game::isInputActionActive("vehicle.brake") || Game::isInputActionActive("brake"))
        : (Game::isScancodeDown("S") || Game::isScancodeDown("Down"));
    const bool actSteerL = hasSteerL
        ? (Game::isInputActionActive("vehicle.steer_left") || Game::isInputActionActive("steer_left"))
        : (Game::isScancodeDown("A") || Game::isScancodeDown("Left"));
    const bool actSteerR = hasSteerR
        ? (Game::isInputActionActive("vehicle.steer_right") || Game::isInputActionActive("steer_right"))
        : (Game::isScancodeDown("D") || Game::isScancodeDown("Right"));
    const bool actHandbrake = hasHandbrake
        ? (Game::isInputActionActive("vehicle.handbrake") || Game::isInputActionActive("handbrake"))
        : Game::isScancodeDown("Space");

    const auto pad = Game::primaryGamepad();
    const bool padThrottle = pad.connected && pad.right_trigger > 0.02f;
    const bool padBrake = pad.connected && pad.left_trigger > 0.02f;
    const bool padSteer = pad.connected && std::abs(pad.left_x) > 0.05f;
    const bool padHandbrake = pad.connected && pad.b;

    const double throttleVal = actThrottle ? 1.0 : (padThrottle ? static_cast<double>(pad.right_trigger) : 0.0);
    const double brakeVal = actBrake ? 1.0 : (padBrake ? static_cast<double>(pad.left_trigger) : 0.0);
    double steerVal = 0.0;
    const bool steerActive = actSteerL || actSteerR || padSteer;
    // steer=+1 turns RIGHT on both keyboard (D/Right) and gamepad (left_x > 0).
    if (actSteerL || actSteerR) {
        steerVal = (actSteerR ? 1.0 : 0.0) - (actSteerL ? 1.0 : 0.0);
    } else if (padSteer) {
        steerVal = static_cast<double>(pad.left_x);
    }
    const bool handbrakeActive = actHandbrake || padHandbrake;

    applyMappedChannel(item, kInputThrottle, "throttle", actThrottle || padThrottle, throttleVal);
    applyMappedChannel(item, kInputBrake, "brake", actBrake || padBrake, brakeVal);
    applyMappedChannel(item, kInputSteer, "steer", steerActive, steerVal);
    applyMappedChannel(item, kInputHandbrake, "handbrake", handbrakeActive, handbrakeActive ? 1.0 : 0.0);
}
} // namespace

void clearDriverChannels(Instance& item) {
    applyMappedChannel(item, kInputThrottle, "throttle", false, 0.0);
    applyMappedChannel(item, kInputBrake, "brake", false, 0.0);
    applyMappedChannel(item, kInputSteer, "steer", false, 0.0);
    applyMappedChannel(item, kInputHandbrake, "handbrake", false, 0.0);
}

void setDriverVehicle(SceneData& scene, const std::string& name, bool enabled) {
    for (auto& [otherName, item] : instances(scene)) {
        const bool shouldDrive = enabled && (otherName == name);
        if (item.driver && !shouldDrive) {
            clearDriverChannels(item);
        }
        item.driver = shouldDrive;
    }
}

bool resetVehicle(SceneData& scene, const std::string& name,
                  const Vec3* position, const double* yawDeg) {
    auto& items = instances(scene);
    auto it = items.find(name);
    if (it == items.end()) {
        return false;
    }
    Instance& item = it->second;
    clearDriverChannels(item);
    item.channels["throttle"] = 0.0;
    item.channels["brake"] = 0.0;
    item.channels["steer"] = 0.0;
    item.channels["handbrake"] = 0.0;

    if (yawDeg && std::isfinite(*yawDeg)) {
        Vec3 pos(item.raw.m[0][3], item.raw.m[1][3], item.raw.m[2][3]);
        if (position) {
            pos = *position;
        }
        const float sx = Vec3(item.raw.m[0][0], item.raw.m[1][0], item.raw.m[2][0]).length();
        const float sy = Vec3(item.raw.m[0][1], item.raw.m[1][1], item.raw.m[2][1]).length();
        const float sz = Vec3(item.raw.m[0][2], item.raw.m[1][2], item.raw.m[2][2]).length();
        const float r = static_cast<float>(*yawDeg * 3.14159265358979323846 / 180.0);
        const float c = std::cos(r);
        const float s = std::sin(r);
        Matrix4x4 m = Matrix4x4::identity();
        m.m[0][0] = c * sx;  m.m[0][2] = s * sz;
        m.m[1][1] = sy;
        m.m[2][0] = -s * sx; m.m[2][2] = c * sz;
        m.m[0][3] = pos.x;   m.m[1][3] = pos.y;   m.m[2][3] = pos.z;
        item.raw = m;
    } else if (position) {
        item.raw.m[0][3] = position->x;
        item.raw.m[1][3] = position->y;
        item.raw.m[2][3] = position->z;
    }
    item.applied = item.raw;
    item.hasInterpPose = true;
    item.prevBodyWorld = item.raw;
    item.currBodyWorld = item.raw;
    item.prevPartWorld.clear();
    item.currPartWorld.clear();
    if (item.vehicle && item.vehicle->valid()) {
        item.vehicle->resetPose(item.raw);
    }
    item.state.distance = 0.0;
    item.state.pitch = 0.0;
    item.state.roll = 0.0;
    if (auto* body = mesh(scene, item.rig.body.object)) {
        item.lastWritten.clear();
        place(*body, item.raw, &item, item.rig.body.object);
    }
    g_gpu_refit_pending = true;
    return true;
}

namespace {
int& lastPhysicsStepCount() {
    static int s_steps = 1;
    return s_steps;
}
} // namespace

void setLastPhysicsStepCount(int steps) {
    lastPhysicsStepCount() = (std::max)(1, steps);
}

namespace {

bool prepareVehicle(SceneData& scene, Instance& item, double dt) {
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
        // Warn when any wheel mesh center is more than 5 cm from its authored pivot.
        for (const auto& w : item.rig.wheels) {
            const auto pit = std::find_if(item.rig.parts.begin(), item.rig.parts.end(),
                                          [&](const Part& p) { return p.id == w.part; });
            if (pit == item.rig.parts.end()) continue;
            if (auto* wMesh = mesh(scene, pit->object)) {
                Vec3 wMin, wMax;
                computeLocalBounds(*wMesh, wMin, wMax);
                const Vec3 wCenter = (wMin + wMax) * 0.5f;
                const float dist = (wCenter - pit->pivot).length();
                if (dist > 0.05f) {
                    SCENE_LOG_WARN("[Mech] wheel '" + w.part + "' mesh center is " +
                                   std::to_string(dist) + " m from pivot (> 0.05 m); "
                                   "check wheel pivot alignment.");
                }
            }
        }
    }
    applyVehicleInputMap(item);
    item.vehicle->applyChannels(item.channels, dt);
    return true;
}

std::vector<uint16_t>& changedMaterials() {
    static std::vector<uint16_t> ids;
    return ids;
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
    // Track previous/current physics-step poses for single-formula visual & camera interpolation.
    const bool isVehicle = (item.mode == "vehicle");
    bool resetInterp = false;
    if (isVehicle) {
        if (!item.hasInterpPose) {
            resetInterp = true;
        } else {
            const Vec3 oldPos(item.currBodyWorld.m[0][3], item.currBodyWorld.m[1][3], item.currBodyWorld.m[2][3]);
            const Vec3 newPos(item.applied.m[0][3], item.applied.m[1][3], item.applied.m[2][3]);
            if ((newPos - oldPos).length() > 2.0f) {
                resetInterp = true; // teleport / reset snap
            }
        }
        if (resetInterp) {
            item.prevBodyWorld = item.applied;
            item.currBodyWorld = item.applied;
            item.hasInterpPose = true;
        } else {
            const int steps = lastPhysicsStepCount();
            if (steps > 1) {
                // Keep prev exactly one physics step behind curr when a frame ran 2+ steps.
                const float ratio = static_cast<float>(steps - 1) / static_cast<float>(steps);
                item.prevBodyWorld = interpolateTransform(item.currBodyWorld, item.applied, ratio);
            } else {
                item.prevBodyWorld = item.currBodyWorld;
            }
            item.currBodyWorld = item.applied;
        }
    }
    bool changed = place(*body, item.applied, &item, item.rig.body.object);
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
        if (isVehicle) {
            if (resetInterp || !item.currPartWorld.count(p.object)) {
                item.prevPartWorld[p.object] = target;
                item.currPartWorld[p.object] = target;
            } else {
                const int steps = lastPhysicsStepCount();
                if (steps > 1) {
                    const float ratio = static_cast<float>(steps - 1) / static_cast<float>(steps);
                    item.prevPartWorld[p.object] =
                        interpolateTransform(item.currPartWorld[p.object], target, ratio);
                } else {
                    item.prevPartWorld[p.object] = item.currPartWorld[p.object];
                }
                item.currPartWorld[p.object] = target;
            }
        }
        changed |= place(*node, target, &item, p.object);
        const auto vis = item.state.visible.find(p.id);
        if (vis != item.state.visible.end() && node->visible != vis->second) {
            node->visible = vis->second;
            changed = true;
        }
    }
    // P43c: update material emission ONLY when a light channel changes state (zero work when parked).
    if (!item.rig.lights.empty()) {
        if (dt > 0.) {
            item.blinkClock += dt;
        }
        if (item.lastLightEmission.size() != item.rig.lights.size()) {
            item.lastLightEmission.assign(item.rig.lights.size(), -1.0f);
        }
        if (item.activeSpotLights.size() != item.rig.lights.size()) {
            item.activeSpotLights.assign(item.rig.lights.size(), nullptr);
        }
        auto readAny = [&](const std::string& ch) -> double {
            const auto d = item.state.derived.find(ch);
            if (d != item.state.derived.end() && std::isfinite(d->second)) return d->second;
            const auto c = item.channels.find(ch);
            if (c != item.channels.end() && std::isfinite(c->second)) return c->second;
            return 0.0;
        };
        auto& matMgr = MaterialManager::getInstance();
        for (size_t i = 0; i < item.rig.lights.size(); ++i) {
            const auto& lt = item.rig.lights[i];
            double val = readAny(lt.channel);
            const bool isTurn = (lt.channel == "turn.left" || lt.channel == "turn.right");
            if (isTurn) {
                val = (std::max)(val, readAny("turn.hazard"));
            }
            bool lit = (val > lt.threshold);
            const double hz = (lt.blink_hz > 0.0) ? lt.blink_hz : ((isTurn || lt.channel == "turn.hazard") ? 1.5 : 0.0);
            if (lit && hz > 0.0) {
                lit = (std::fmod(item.blinkClock * hz, 1.0) < 0.5);
            }
            const float targetEm = lit ? static_cast<float>(lt.intensity) : 0.0f;
            if (std::abs(targetEm - item.lastLightEmission[i]) > 1e-3f) {
                uint16_t matId = MaterialManager::INVALID_MATERIAL_ID;
                if (!lt.material.empty()) {
                    matId = matMgr.getMaterialID(lt.material);
                    if (matId == MaterialManager::INVALID_MATERIAL_ID) {
                        matId = matMgr.getMaterialID("car_" + lt.material);
                    }
                } else if (!lt.part.empty()) {
                    std::string objName = lt.part;
                    if (const auto pit = byId.find(lt.part); pit != byId.end()) {
                        objName = pit->second->object;
                    }
                    if (auto* node = mesh(scene, objName); node && node->geometry) {
                        if (const auto* ids = node->geometry->get_attribute_data<uint16_t>("materialID");
                            ids && node->num_triangles() > 0) {
                            matId = ids[0];
                        }
                    }
                }
                if (matId != MaterialManager::INVALID_MATERIAL_ID) {
                    if (auto* pbr = dynamic_cast<PrincipledBSDF*>(matMgr.getMaterial(matId))) {
                        pbr->setEmission(lt.color, targetEm);
                        changedMaterials().push_back(matId);
                    }
                }
                item.lastLightEmission[i] = targetEm;
            }
            // P43c-2: optional real scene SpotLight (zero cost in scene.lights while off).
            if (lt.spot.enabled) {
                auto& sl = item.activeSpotLights[i];
                if (lit) {
                    Matrix4x4 hostWorld = item.applied;
                    if (!lt.part.empty()) {
                        std::string objName = lt.part;
                        if (const auto pit = byId.find(lt.part); pit != byId.end()) {
                            objName = pit->second->object;
                        }
                        if (auto* node = mesh(scene, objName); node && node->transform) {
                            hostWorld = node->transform->getMatrix();
                        }
                    }
                    const Vec3 wPos = hostWorld.transform_point(lt.spot.at);
                    const Vec3 wDir = hostWorld.transform_vector(lt.spot.dir).normalize();
                    if (!sl) {
                        sl = std::make_shared<SpotLight>(
                            wPos, wDir, lt.color * static_cast<float>(lt.spot.power),
                            static_cast<float>(lt.spot.outer_deg), 0.05f);
                        sl->nodeName = "__mech_spot__" + item.rig.body.object + "_" + std::to_string(i);
                        sl->color = lt.color;
                        sl->intensity = static_cast<float>(lt.spot.power);
                        sl->influence_range = static_cast<float>(lt.spot.range);
                        sl->cast_shadows = true;
                        scene.lights.push_back(sl);
                        g_lights_dirty = true;
                    } else if ((sl->position - wPos).length() > 1e-4f ||
                               (sl->direction - wDir).length() > 1e-4f) {
                        sl->position = wPos;
                        sl->direction = wDir;
                        g_lights_dirty = true;  // the backends keep a copy; without this the beam stays behind
                        changed = true;
                    }
                } else if (sl) {
                    auto& ls = scene.lights;
                    ls.erase(std::remove(ls.begin(), ls.end(), std::static_pointer_cast<::Light>(sl)), ls.end());
                    sl.reset();
                    g_lights_dirty = true;
                }
            }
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
    item.channels.try_emplace("fuel", 1.0);  // full tank until a script or game says otherwise
    if (item.rig.drivetrain) {
        item.channels.try_emplace("drive.range", 1.0);
        for (const char* key : {"lock.front", "lock.center", "lock.rear"}) {
            item.channels.try_emplace(key, 0.0);
        }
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
    // P43c-2: remove any runtime SpotLights owned by this rig.
    for (auto& sl : item.activeSpotLights) {
        if (sl) {
            auto& ls = scene.lights;
            ls.erase(std::remove(ls.begin(), ls.end(), std::static_pointer_cast<::Light>(sl)), ls.end());
            sl.reset();
            g_lights_dirty = true;
        }
    }
    item.activeSpotLights.clear();
    item.lastLightEmission.clear();
    item.vehicle.reset();
    item.lastWritten.clear();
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
            prepareVehicle(scene, item, dt);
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

std::vector<uint16_t> takeChangedMaterials() {
    auto ids = std::exchange(changedMaterials(), {});
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

Json saveScene(SceneData& scene) {
    auto data = Json::object();
    for (const auto& [name, item] : instances(scene)) {
        auto& entry = data[name];
        entry = {{"definition", serialize(item.rig)}, {"state", saveState(item.state)},
                 {"channels", item.channels}, {"mode", item.mode}, {"driver", item.driver},
                 {"raw", matrix(item.raw)}, {"visibility", item.visibility}};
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
            const auto restored = entry.at("channels").get<Channels>();
            for (const auto& [key, value] : restored) {
                if (item.rig.drivetrain && !validDriveChannel(item.rig, key, value)) {
                    throw std::invalid_argument("invalid saved drivetrain channel: " + key);
                }
                item.channels[key] = value;
            }
            item.mode = entry.value("mode", std::string("kinematic"));
            item.driver = entry.value("driver", false);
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

namespace {
struct ChaseCamRuntimeState {
    bool wasPlaytest = false;
    bool hasSavedCam = false;
    Vec3 savedLookFrom{0.0f, 0.0f, 0.0f};
    Vec3 savedLookAt{0.0f, 0.0f, 0.0f};
    Vec3 savedVup{0.0f, 1.0f, 0.0f};
};

ChaseCamRuntimeState& chaseCamState() {
    static ChaseCamRuntimeState s;
    return s;
}

bool matricesNearlyEqual(const Matrix4x4& a, const Matrix4x4& b) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (std::fabs(a.m[r][c] - b.m[r][c]) > 1e-6f) {
                return false;
            }
        }
    }
    return true;
}
} // namespace

bool applyInterpolatedVisuals(SceneData& scene, float interpAlpha) {
    const float alpha = std::clamp(interpAlpha, 0.0f, 1.0f);
    bool anyMoved = false;
    for (auto& [name, item] : instances(scene)) {
        if (item.mode != "vehicle" || !item.hasInterpPose) {
            continue;
        }
        // Stationary vehicle (previous == current): do not touch transforms or refit GPU.
        if (matricesNearlyEqual(item.prevBodyWorld, item.currBodyWorld)) {
            continue;
        }
        const Matrix4x4 interpBody =
            interpolateTransform(item.prevBodyWorld, item.currBodyWorld, alpha);
        if (auto* body = mesh(scene, item.rig.body.object); body && body->transform) {
            anyMoved |= place(*body, interpBody);
        }
        for (const auto& p : item.rig.parts) {
            auto prevIt = item.prevPartWorld.find(p.object);
            auto currIt = item.currPartWorld.find(p.object);
            if (prevIt == item.prevPartWorld.end() || currIt == item.currPartWorld.end()) {
                continue;
            }
            if (matricesNearlyEqual(prevIt->second, currIt->second)) {
                continue;
            }
            if (auto* node = mesh(scene, p.object); node && node->transform) {
                const Matrix4x4 interpPart =
                    interpolateTransform(prevIt->second, currIt->second, alpha);
                anyMoved |= place(*node, interpPart);
            }
        }
    }
    if (anyMoved) {
        g_gpu_refit_pending = true;
    }
    return anyMoved;
}

bool updateChaseCamera(SceneData& scene, float realDt, float interpAlpha, bool playtestActive) {
    auto& st = chaseCamState();
    auto& camCtrl = chaseCamera();

    // Restore camera when leaving Playtest.
    if (st.wasPlaytest && !playtestActive) {
        if (st.hasSavedCam && scene.camera) {
            scene.camera->lookfrom = st.savedLookFrom;
            scene.camera->lookat = st.savedLookAt;
            scene.camera->vup = st.savedVup;
            scene.camera->update_camera_vectors();
            g_camera_dirty = true;
        }
        st.hasSavedCam = false;
        camCtrl.reset();
        st.wasPlaytest = false;
        return true;
    }

    if (!playtestActive || !scene.camera) {
        st.wasPlaytest = playtestActive;
        return false;
    }

    // Find active driver vehicle.
    const Instance* driver = nullptr;
    for (const auto& [name, item] : instances(scene)) {
        if (item.driver) {
            driver = &item;
            break;
        }
    }
    if (!driver) {
        st.wasPlaytest = true;
        return false;
    }

    // Snapshot starting camera once when entering Playtest with a driver vehicle.
    if (!st.wasPlaytest || !st.hasSavedCam) {
        st.savedLookFrom = scene.camera->lookfrom;
        st.savedLookAt = scene.camera->lookat;
        st.savedVup = scene.camera->vup;
        st.hasSavedCam = true;
        camCtrl.reset();
    }
    st.wasPlaytest = true;

    if (camCtrl.config().mode == ChaseCameraMode::Free) {
        return false;
    }

    const float safeDt = (std::isfinite(realDt) && realDt > 0.0f)
                             ? std::min(realDt, 0.25f)
                             : (1.0f / 60.0f);

    // Single interpolation formula shared with applyInterpolatedVisuals (no extrapolation!).
    const float alpha = std::clamp(interpAlpha, 0.0f, 1.0f);
    const Matrix4x4 world = driver->hasInterpPose
                                ? interpolateTransform(driver->prevBodyWorld, driver->currBodyWorld, alpha)
                                : driver->applied;
    const Vec3 visualPos(world.m[0][3], world.m[1][3], world.m[2][3]);

    Vec3 stepVel(0.0f, 0.0f, 0.0f);
    if (driver->hasInterpPose) {
        const Vec3 p0(driver->prevBodyWorld.m[0][3], driver->prevBodyWorld.m[1][3], driver->prevBodyWorld.m[2][3]);
        const Vec3 p1(driver->currBodyWorld.m[0][3], driver->currBodyWorld.m[1][3], driver->currBodyWorld.m[2][3]);
        stepVel = (p1 - p0) * 60.0f;
    }

    float groundY = std::numeric_limits<float>::quiet_NaN();
    auto& tm = TerrainManager::getInstance();
    if (!tm.getTerrains().empty()) {
        const Vec3 fwd(world.m[0][2], 0.0f, world.m[2][2]);
        const Vec3 fNorm = fwd.length() > 1e-4f ? fwd.normalize() : Vec3(0.0f, 0.0f, 1.0f);
        const float probeX = visualPos.x - fNorm.x * camCtrl.config().distance;
        const float probeZ = visualPos.z - fNorm.z * camCtrl.config().distance;
        groundY = tm.sampleHeight(probeX, probeZ);
    }

    const auto out = camCtrl.update(world, stepVel, groundY, safeDt);
    if (!out.active) {
        return false;
    }

    scene.camera->lookfrom = out.position;
    scene.camera->lookat = out.target;
    scene.camera->vup = Vec3(0.0f, 1.0f, 0.0f);
    scene.camera->update_camera_vectors();
    g_camera_dirty = true;
    return true;
}

Json chaseCameraSaveJson() {
    const auto& cfg = chaseCamera().config();
    return {
        {"mode", MechChaseCamera::modeName(cfg.mode)},
        {"distance", cfg.distance},
        {"height", cfg.height},
        {"stiffness", cfg.stiffness},
        {"look_ahead", cfg.lookAhead},
        {"speed_pullback", cfg.speedPullback},
        {"min_ground_clearance", cfg.minGroundClearance}
    };
}

void chaseCameraLoadJson(const Json& data) {
    if (!data.is_object()) {
        return;
    }
    auto cfg = chaseCamera().config();
    if (data.contains("mode") && data["mode"].is_string()) {
        ChaseCameraMode parsed = cfg.mode;
        if (MechChaseCamera::parseMode(data["mode"].get<std::string>(), parsed)) {
            cfg.mode = parsed;
        }
    }
    auto loadFloat = [&](const char* key, float& dst) {
        if (data.contains(key) && data[key].is_number()) {
            const double v = data[key].get<double>();
            if (std::isfinite(v)) {
                dst = static_cast<float>(v);
            }
        }
    };
    loadFloat("distance", cfg.distance);
    loadFloat("height", cfg.height);
    loadFloat("stiffness", cfg.stiffness);
    loadFloat("look_ahead", cfg.lookAhead);
    loadFloat("speed_pullback", cfg.speedPullback);
    loadFloat("min_ground_clearance", cfg.minGroundClearance);
    chaseCamera().setConfig(cfg);
    chaseCamera().reset();
}
} // namespace Mech
