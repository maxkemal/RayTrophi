// Entity pools (module "game.pools"). See Game/GamePools.h.

#include "Game/GamePools.h"

#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameRuntime.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace Game {
namespace {

constexpr const char *kModule = "game.pools";
constexpr const char *kTagPrefix = "pool:";
constexpr std::size_t kMaxMembersPerPool = 4096;

// The Player never sets playtest().active: it is always a live game. Studio is live only
// during a playtest. (2026-12-10: gating on playtestActive() alone left Player pools dead.)
bool liveSession() {
#ifdef RT_PLAYER
    return true;
#else
    return playtestActive();
#endif
}

struct Member {
    std::string name;
    bool active = false;
    std::uint64_t serial = 0;  // activation order; the smallest active serial is recycled
    float remaining_s = -1.0f; // < 0: no lifetime
    // Authored state, captured when the session starts and restored when it stops.
    bool authored_visible = true;
    bool had_body = false;
    bool authored_body_enabled = true;
    Matrix4x4 authored_final = Matrix4x4::identity(); // transform->current * base
};

struct Pool {
    std::string name;
    std::vector<Member> members;
    int missing = 0; // tagged names that are not scene objects
    std::uint64_t recycled = 0;
    std::uint64_t activations = 0;
};

struct State {
    std::map<std::string, Pool> pools;
    bool initialized = false;
    std::uint64_t next_serial = 1;
    double clock_s = 0.0;
    std::string last_member;
    std::string last_pool;
    bool last_recycled = false;
};

State &state() {
    static State value;
    return value;
}

bool validPoolName(const std::string &name) {
    if (name.empty() || name.size() > 64) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-' || c == '.';
    });
}

// pool name -> member object names, from the `pool:<name>` entity tags.
std::map<std::string, std::vector<std::string>> discover() {
    std::map<std::string, std::vector<std::string>> found;
    const nlohmann::json snapshot = components().snapshot();
    const auto entities = snapshot.find("entities");
    if (entities == snapshot.end() || !entities->is_object()) {
        return found;
    }
    for (auto it = entities->begin(); it != entities->end(); ++it) {
        const auto tags = it.value().find("tags");
        if (tags == it.value().end() || !tags->is_array()) {
            continue;
        }
        for (const auto &tag : *tags) {
            if (!tag.is_string()) {
                continue;
            }
            const std::string &text = tag.get_ref<const std::string &>();
            if (text.rfind(kTagPrefix, 0) != 0) {
                continue;
            }
            const std::string pool = text.substr(std::char_traits<char>::length(kTagPrefix));
            if (!validPoolName(pool)) {
                continue;
            }
            auto &members = found[pool];
            if (members.size() < kMaxMembersPerPool) {
                members.push_back(it.key());
            }
        }
    }
    return found;
}

RayTrophiSim::RigidBodyObject *findBody(SceneData &scene, const std::string &name) {
    for (auto &rb : scene.rigid_bodies) {
        if (rb.source_name == name) {
            return &rb;
        }
    }
    return nullptr;
}

Member *findMember(const std::string &name, Pool **owner = nullptr) {
    for (auto &entry : state().pools) {
        for (auto &member : entry.second.members) {
            if (member.name == name) {
                if (owner) {
                    *owner = &entry.second;
                }
                return &member;
            }
        }
    }
    return nullptr;
}

void setTransform(TriangleMesh &mesh, const Matrix4x4 &desired_final) {
    mesh.transform->setCurrent(desired_final * mesh.transform->base.inverse());
}

// A flat mesh keeps two copies of its vertices: LOCAL P_orig (raster BLAS, drawn through
// the transform) and the WORLD mirror P (CPU paths, and the rigid shape resolver builds the
// Jolt body from it). Setting the transform alone leaves P at the old pose, so the body was
// re-created where the member last was (parking spot, or wherever it last fell) and the
// shadow stayed there while the mesh drew at the new spot (seen live 2026-12-10). An
// identity bake after the transform rewrites P = T_new * rest_local and marks the
// geometry dirty.
void rebakeWorldMirror(SceneData &scene, const std::string &name) {
    scene.applyRigidBakedTransform(name, Matrix4x4::identity());
}

// Takes the object out of play: hidden, body destroyed and disabled.
void park(SceneData &scene, const Member &member) {
    if (auto *mesh = scene.getFlatNodeMesh(member.name)) {
        mesh->visible = false;
    }
    if (auto *rb = findBody(scene, member.name)) {
        if (scene.rigid_body_system) {
            scene.rigid_body_system->destroyBodyForNode(member.name);
        }
        rb->enabled = false;
        rb->has_pending_launch = false;
        rb->pending_launch_velocity = Vec3(0.0f);
    }
    g_gpu_refit_pending = true;
}

// Puts the object back to its authored state (end of the session).
void restore(SceneData &scene, const Member &member) {
    auto *mesh = scene.getFlatNodeMesh(member.name);
    if (auto *rb = findBody(scene, member.name)) {
        const bool baked = rb->has_written &&
                           rb->render_writeback == RayTrophiSim::RigidRenderWriteback::Bake;
        if (scene.rigid_body_system) {
            scene.rigid_body_system->destroyBodyForNode(member.name);
        }
        if (baked) {
            scene.applyRigidBakedTransform(member.name, Matrix4x4::identity());
        }
        scene.clearRigidTransformRestCache(member.name);
        rb->enabled = member.authored_body_enabled;
        rb->has_pending_launch = false;
        rb->pending_launch_velocity = Vec3(0.0f);
    }
    if (mesh) {
        mesh->visible = member.authored_visible;
        if (mesh->transform) {
            setTransform(*mesh, member.authored_final);
            rebakeWorldMirror(scene, member.name);
        }
    }
    g_gpu_refit_pending = true;
}

void emit(const char *type, const Member &member, const std::string &pool, const Vec3 &position,
          float value) {
    Event event;
    event.type = type;
    event.target = member.name;
    event.other = pool;
    event.position[0] = position.x;
    event.position[1] = position.y;
    event.position[2] = position.z;
    event.value = value;
    event.time_s = state().clock_s;
    postEvent(std::move(event));
}

Vec3 memberPosition(SceneData &scene, const Member &member) {
    if (auto *mesh = scene.getFlatNodeMesh(member.name); mesh && mesh->transform) {
        const Matrix4x4 &world = mesh->transform->getFinal();
        return Vec3(world.m[0][3], world.m[1][3], world.m[2][3]);
    }
    return Vec3(0.0f);
}

// (Re)builds the pool table from the tags and hides every member. Needs a session: the
// authored scene must never be left hidden.
void initialize(SceneData &scene) {
    State &s = state();
    s.pools.clear();
    for (const auto &entry : discover()) {
        Pool pool;
        pool.name = entry.first;
        for (const auto &name : entry.second) {
            auto *mesh = scene.getFlatNodeMesh(name);
            if (!mesh || !mesh->transform) {
                ++pool.missing;
                continue;
            }
            Member member;
            member.name = name;
            member.authored_visible = mesh->visible;
            member.authored_final = mesh->transform->current * mesh->transform->base;
            if (auto *rb = findBody(scene, name)) {
                member.had_body = true;
                member.authored_body_enabled = rb->enabled;
            }
            park(scene, member);
            pool.members.push_back(std::move(member));
        }
        s.pools.emplace(entry.first, std::move(pool));
    }
    s.initialized = true;
}

void ensureInitialized(SceneData &scene) {
    if (!state().initialized) {
        initialize(scene);
    }
}

void restoreAll(SceneData &scene) {
    State &s = state();
    if (s.initialized) {
        for (const auto &entry : s.pools) {
            for (const auto &member : entry.second.members) {
                restore(scene, member);
            }
        }
    }
    s.pools.clear();
    s.initialized = false;
    s.next_serial = 1;
    s.last_member.clear();
    s.last_pool.clear();
    s.last_recycled = false;
}

// Rotation taking +Y onto the unit vector n (Rodrigues), row-major.
void rotationFromYTo(const Vec3 &n, float out[3][3]) {
    const float vx = n.z;
    const float vy = 0.0f;
    const float vz = -n.x;
    const float c = n.y;
    if (c <= -0.9999f) {
        const float flip[3][3] = {{1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
        std::copy(&flip[0][0], &flip[0][0] + 9, &out[0][0]);
        return;
    }
    const float k = 1.0f / (1.0f + c);
    const float s = vx * vx + vy * vy + vz * vz;
    const float v[3] = {vx, vy, vz};
    const float skew[3][3] = {{0, -vz, vy}, {vz, 0, -vx}, {-vy, vx, 0}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out[i][j] = (i == j ? 1.0f - k * s : 0.0f) + skew[i][j] + k * v[i] * v[j];
        }
    }
}

float bodyMass(SceneData &scene, const RayTrophiSim::RigidBodyObject &rb, const std::string &name) {
    if (rb.auto_mass_from_density) {
        const float volume = scene.nodeMeshVolume(name);
        if (volume > 0.0f) {
            return (std::max)(0.001f, rb.density * volume);
        }
    }
    return rb.mass > 0.0f ? rb.mass : 1.0f;
}

void place(SceneData &scene, Member &member, const PoolSpawn &spawn) {
    auto *mesh = scene.getFlatNodeMesh(member.name);
    if (!mesh || !mesh->transform) {
        return;
    }
    auto *rb = findBody(scene, member.name);
    // A body that ran with Bake carries a baked pose in its vertices: restore the rest
    // mesh first, so the body is recreated at the new transform at rest orientation.
    const bool baked = rb && rb->has_written &&
                       rb->render_writeback == RayTrophiSim::RigidRenderWriteback::Bake;
    if (rb && scene.rigid_body_system) {
        scene.rigid_body_system->destroyBodyForNode(member.name);
    }
    if (baked) {
        scene.applyRigidBakedTransform(member.name, Matrix4x4::identity());
    }
    scene.clearRigidTransformRestCache(member.name);
    Matrix4x4 desired = member.authored_final;
    if (spawn.align && spawn.has_normal) {
        Vec3 n = spawn.normal;
        const float length = n.length();
        if (length > 1e-6f) {
            n = n * (1.0f / length);
            float rotation[3][3];
            rotationFromYTo(n, rotation);
            float linear[3][3];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    linear[i][j] = desired.m[i][j];
                }
            }
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    desired.m[i][j] = rotation[i][0] * linear[0][j] +
                                      rotation[i][1] * linear[1][j] +
                                      rotation[i][2] * linear[2][j];
                }
            }
        }
    }
    desired.m[0][3] = spawn.position.x;
    desired.m[1][3] = spawn.position.y;
    desired.m[2][3] = spawn.position.z;
    setTransform(*mesh, desired);
    rebakeWorldMirror(scene, member.name);
    mesh->visible = true;
    if (rb) {
        rb->enabled = member.authored_body_enabled;
        rb->has_pending_launch = false;
        rb->pending_launch_velocity = Vec3(0.0f);
        // Applied by the physics step right after the body is (re)created.
        if (spawn.has_impulse && rb->kind == RayTrophiSim::BodyKind::Rigid &&
            rb->motion_type == RayTrophiSim::RigidBodyMotionType::Dynamic) {
            rb->pending_launch_velocity = spawn.impulse * (1.0f / bodyMass(scene, *rb, member.name));
            rb->has_pending_launch = true;
        }
    }
    g_gpu_refit_pending = true;
}

bool release(SceneData &scene, Pool &pool, Member &member) {
    if (!member.active) {
        return false;
    }
    const Vec3 where = memberPosition(scene, member);
    member.active = false;
    member.remaining_s = -1.0f;
    park(scene, member);
    emit("entity.released", member, pool.name, where, 0.0f);
    return true;
}

void tick(SceneData &scene, float dt) {
    State &s = state();
    if (!std::isfinite(dt) || dt <= 0.0f || !liveSession()) {
        return;
    }
    s.clock_s += dt;
    if (!s.initialized) {
        initialize(scene);
        return;
    }
    const float step = (std::min)(dt, 0.25f);
    for (auto &entry : s.pools) {
        for (auto &member : entry.second.members) {
            if (!member.active || member.remaining_s < 0.0f) {
                continue;
            }
            member.remaining_s -= step;
            if (member.remaining_s <= 0.0f) {
                release(scene, entry.second, member);
            }
        }
    }
}

// Reference ("$position") or literal vec3; `fallback` is the event's own value.
bool resolveVec(const nlohmann::json &value, const float fallback[3], Vec3 &out) {
    if (value.is_array() && value.size() == 3) {
        out = Vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
        return true;
    }
    out = Vec3(fallback[0], fallback[1], fallback[2]);
    return true;
}

bool eventRef(const nlohmann::json &action, const char *key, const char *ref) {
    const auto it = action.find(key);
    return it != action.end() && it->is_string() && it->get_ref<const std::string &>() == ref;
}

bool validateActivate(nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action,
                      {"type", "pool", "position", "normal", "align", "impulse", "magnitude",
                       "direction", "lifetime_s"},
                      error)) {
        return false;
    }
    if (!action.contains("pool") || !action["pool"].is_string() ||
        !validPoolName(action["pool"].get<std::string>())) {
        error = "entity_activate_requires_pool";
        return false;
    }
    if (!action.contains("position") ||
        !(eventRef(action, "position", "$position") || jsonVector(action["position"], 3, -1e6, 1e6))) {
        error = "entity_activate_requires_position";
        return false;
    }
    if (action.contains("normal") &&
        !(eventRef(action, "normal", "$normal") || jsonVector(action["normal"], 3, -1e3, 1e3))) {
        error = "entity_activate_invalid_normal";
        return false;
    }
    if (action.contains("align") && !action["align"].is_boolean()) {
        error = "entity_activate_invalid_align";
        return false;
    }
    const bool has_vector = action.contains("impulse");
    const bool has_magnitude = action.contains("magnitude");
    if (has_vector && has_magnitude) {
        error = "entity_activate_impulse_xor_magnitude";
        return false;
    }
    if (has_vector && !jsonVector(action["impulse"], 3, -1e5, 1e5)) {
        error = "entity_activate_impulse_requires_vec3";
        return false;
    }
    if (has_magnitude) {
        if (!jsonScalar(action["magnitude"], -1e5, 1e5)) {
            error = "entity_activate_invalid_magnitude";
            return false;
        }
        const auto dir = action.find("direction");
        const bool ref = dir != action.end() && dir->is_string() &&
                         (dir->get_ref<const std::string &>() == "$normal" ||
                          dir->get_ref<const std::string &>() == "-$normal");
        if (dir == action.end() || (!ref && !jsonVector(*dir, 3, -1e3, 1e3))) {
            error = "entity_activate_magnitude_requires_direction";
            return false;
        }
    } else if (action.contains("direction")) {
        error = "entity_activate_direction_requires_magnitude";
        return false;
    }
    if (action.contains("lifetime_s") && !jsonScalar(action["lifetime_s"], 0.01, 3600.0)) {
        error = "entity_activate_invalid_lifetime_s";
        return false;
    }
    return true;
}

bool executeActivate(ActionContext &context, std::string &error) {
    const auto &a = context.command.action;
    const Event &event = context.command.event;
    PoolSpawn spawn;
    resolveVec(a["position"], event.position, spawn.position);
    if (a.contains("normal")) {
        spawn.has_normal = true;
        resolveVec(a["normal"], event.normal, spawn.normal);
    } else if (a.value("align", false)) {
        spawn.has_normal = true;
        spawn.normal = Vec3(event.normal[0], event.normal[1], event.normal[2]);
    }
    spawn.align = a.value("align", false);
    if (a.contains("impulse")) {
        spawn.has_impulse = true;
        resolveVec(a["impulse"], event.normal, spawn.impulse);
    } else if (a.contains("magnitude")) {
        const auto &dir = a["direction"];
        Vec3 d(0.0f);
        resolveVec(dir, event.normal, d);
        if (dir.is_string() && dir.get_ref<const std::string &>() == "-$normal") {
            d = Vec3(0.0f) - d;
        }
        const float length = d.length();
        if (!(length > 1e-6f)) {
            error = "entity_activate_zero_direction";
            return false;
        }
        spawn.has_impulse = true;
        spawn.impulse = d * (a["magnitude"].get<float>() / length);
    }
    spawn.lifetime_s = a.value("lifetime_s", 0.0f);
    std::string member;
    bool recycled = false;
    return poolActivate(context.scene, a["pool"].get<std::string>(), spawn, member, recycled, error);
}

bool validateRelease(nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action, {"type", "entity", "pool"}, error)) {
        return false;
    }
    const bool has_entity = action.contains("entity");
    const bool has_pool = action.contains("pool");
    if (has_entity == has_pool) {
        error = "entity_release_requires_entity_or_pool";
        return false;
    }
    const char *key = has_entity ? "entity" : "pool";
    if (!action[key].is_string() || action[key].get_ref<const std::string &>().empty()) {
        error = std::string("entity_release_invalid_") + key;
        return false;
    }
    return true;
}

bool executeRelease(ActionContext &context, std::string &error) {
    const auto &a = context.command.action;
    const Event &event = context.command.event;
    std::string target = a.contains("pool") ? a["pool"].get<std::string>()
                                            : a["entity"].get<std::string>();
    const bool referenced = a.contains("entity") && (target == "$target" || target == "$other");
    if (target == "$target") {
        target = event.target;
    } else if (target == "$other") {
        target = event.other;
    }
    int released = 0;
    if (referenced && !state().initialized) {
        return true; // a rule reference that is not a pool object is simply not ours
    }
    if (referenced && !findMember(target)) {
        return true;
    }
    return poolRelease(context.scene, target, released, error);
}

} // namespace

void poolsRefresh() {
    // The table is rebuilt from the tags at the next session start (and now, when no
    // session runs, nothing is cached): only a running session holds state.
    if (!state().initialized) {
        state().pools.clear();
    }
}

nlohmann::json poolsStatus() {
    const State &s = state();
    nlohmann::json pools = nlohmann::json::object();
    if (s.initialized) {
        for (const auto &entry : s.pools) {
            const Pool &pool = entry.second;
            int active = 0;
            nlohmann::json active_members = nlohmann::json::array();
            for (const auto &member : pool.members) {
                if (member.active) {
                    ++active;
                    active_members.push_back(member.name);
                }
            }
            const int count = static_cast<int>(pool.members.size());
            pools[entry.first] = {{"members", count},
                                  {"active", active},
                                  {"free", count - active},
                                  {"recycled", pool.recycled},
                                  {"activations", pool.activations},
                                  {"missing", pool.missing},
                                  {"active_members", std::move(active_members)}};
        }
    } else {
        for (const auto &entry : discover()) {
            const int count = static_cast<int>(entry.second.size());
            pools[entry.first] = {{"members", count}, {"active", 0}, {"free", count},
                                  {"recycled", 0},    {"activations", 0}, {"missing", 0},
                                  {"active_members", nlohmann::json::array()}};
        }
    }
    return {{"initialized", s.initialized},
            {"session_active", liveSession()},
            {"pools", std::move(pools)},
            {"last", {{"pool", s.last_pool}, {"member", s.last_member},
                      {"recycled", s.last_recycled}}}};
}

bool poolActivate(SceneData &scene, const std::string &pool_name, const PoolSpawn &spawn,
                  std::string &member_name, bool &recycled, std::string &error) {
    if (!liveSession()) {
        error = "pools_require_playtest";
        return false;
    }
    ensureInitialized(scene);
    State &s = state();
    const auto found = s.pools.find(pool_name);
    if (found == s.pools.end() || found->second.members.empty()) {
        error = "pool_not_found: " + pool_name;
        return false;
    }
    Pool &pool = found->second;
    Member *chosen = nullptr;
    for (auto &member : pool.members) {
        if (!member.active) {
            chosen = &member;
            break;
        }
    }
    recycled = false;
    if (!chosen) {
        for (auto &member : pool.members) {
            if (!chosen || member.serial < chosen->serial) {
                chosen = &member;
            }
        }
        release(scene, pool, *chosen);
        ++pool.recycled;
        recycled = true;
    }
    place(scene, *chosen, spawn);
    chosen->active = true;
    chosen->serial = s.next_serial++;
    chosen->remaining_s = spawn.lifetime_s > 0.0f ? spawn.lifetime_s : -1.0f;
    ++pool.activations;
    s.last_pool = pool_name;
    s.last_member = chosen->name;
    s.last_recycled = recycled;
    member_name = chosen->name;
    emit("entity.activated", *chosen, pool_name, spawn.position, spawn.lifetime_s);
    return true;
}

bool poolRelease(SceneData &scene, const std::string &entity_or_pool, int &released,
                 std::string &error) {
    released = 0;
    if (!state().initialized) {
        error = "pools_not_initialized";
        return false;
    }
    State &s = state();
    Pool *owner = nullptr;
    if (Member *member = findMember(entity_or_pool, &owner)) {
        if (release(scene, *owner, *member)) {
            released = 1;
        }
        return true;
    }
    const auto found = s.pools.find(entity_or_pool);
    if (found == s.pools.end()) {
        error = "pool_or_member_not_found: " + entity_or_pool;
        return false;
    }
    for (auto &member : found->second.members) {
        if (release(scene, found->second, member)) {
            ++released;
        }
    }
    return true;
}

int poolReleaseAll(SceneData &scene) {
    int released = 0;
    for (auto &entry : state().pools) {
        for (auto &member : entry.second.members) {
            if (release(scene, entry.second, member)) {
                ++released;
            }
        }
    }
    return released;
}

std::string poolOfEntity(const std::string &entity) {
    if (state().initialized) {
        Pool *owner = nullptr;
        return findMember(entity, &owner) ? owner->name : std::string();
    }
    for (const auto &entry : discover()) {
        if (std::find(entry.second.begin(), entry.second.end(), entity) != entry.second.end()) {
            return entry.first;
        }
    }
    return {};
}

void registerPoolsGameModule(ModuleRegistry &registry) {
    std::string error;
    for (const char *type : {"entity.activated", "entity.released"}) {
        if (!registry.registerEventType(type, kModule, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }
    ActionSpec activate;
    activate.type = "entity.activate";
    activate.module = kModule;
    activate.validate = validateActivate;
    activate.execute = executeActivate;
    ActionSpec release_spec;
    release_spec.type = "entity.release";
    release_spec.module = kModule;
    release_spec.validate = validateRelease;
    release_spec.execute = executeRelease;
    for (ActionSpec *spec : {&activate, &release_spec}) {
        if (!registry.registerAction(std::move(*spec), error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Pools";
    hooks.description = "Entity pools: pre-placed hidden objects tagged pool:<name>, "
                        "activated and recycled by rules (no runtime instancing).";
    hooks.optional = false; // generic engine capability, available to every project
    hooks.live_tick = [](SceneData &scene, float dt) { tick(scene, dt); };
    hooks.before_project_open = [] {
        State &s = state();
        s = State{}; // the scene is being replaced; nothing to restore
    };
    hooks.design_reset = [](bool) { state() = State{}; };
    hooks.playtest_start = [](SceneData &scene) {
        restoreAll(scene);
        initialize(scene);
    };
    hooks.playtest_stop = [](SceneData &scene) { restoreAll(scene); };
    hooks.playtest_status = [](SceneData &) { return poolsStatus(); };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
