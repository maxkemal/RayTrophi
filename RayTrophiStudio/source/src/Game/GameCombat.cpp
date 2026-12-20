#include "Game/GameCombat.h"
#include "NpcVisibility.h"

#include "Animation/BoneAttachment.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Game/GameNpc.h"
#include "Game/GameNpcPerception.h"
#include "Game/GameObjectives.h"
#include "Game/GameRules.h"
#include "Game/GameRuntime.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace Game {
namespace {

constexpr const char *kModule = "game.combat";
constexpr float kPi = 3.14159265358979323846f;
constexpr std::mt19937::result_type kDefaultSeed = 0x51A7BEEFu;

// The Player never sets playtest().active: it is always a live game. Studio is live only
// during a playtest.
bool liveSession() {
#ifdef RT_PLAYER
    return true;
#else
    return playtestActive();
#endif
}

struct WeaponParams {
    float damage = 10.0f;
    float range = 25.0f;
    float aim_time_s = 0.45f;
    float cooldown_s = 0.85f;
    float spread_deg = 3.5f;
    float move_inaccuracy_deg = 2.5f;
    float bloom_per_shot_deg = 1.0f;
    float max_bloom_deg = 5.0f;
    float bloom_decay_deg_s = 3.5f;
    float whiz_radius_m = 2.4f;
    float muzzle_height = 1.35f;
    // Horizontal muzzle offset in the agent's local frame (x = mesh local +X, z = forward).
    float muzzle_x = 0.0f;
    float muzzle_z = 0.0f;
    std::string muzzle_object;
    Vec3 muzzle_local_offset{0.0f, 0.0f, 0.0f};
    bool has_muzzle_local_offset = false;
    float target_height = 1.1f;
    int ray_count = 1;
    bool has_cost = false;
    std::string cost_resource;
    float cost_amount = 0.0f;
};

struct WeaponRuntime {
    unsigned repeats = 0;
    unsigned groups = 0;
    unsigned series = 0;
    std::string sequenceTarget;
    float aim_elapsed_s = 0.0f;
    float cooldown_remaining_s = 0.0f;
    std::uint64_t shots = 0;
    std::uint64_t hits = 0;
    bool last_hit = false;
    double last_fire_time_s = -1e9;
    float bloom_deg = 0.0f;
    Vec3 last_target_pos{0.0f};
    bool has_last_target = false;
    float target_speed_mps = 0.0f;
    std::string state = "idle"; // "idle" | "aiming" | "cooldown"
};

// Optional, deterministic animation cadence. Keep the authored cooldown and
// charge each event separately, including events in the same short sequence.
unsigned nextRepeats(const std::string& id, unsigned group, float fraction) {
    if (fraction <= .25f || group == 0) {
        return 0;
    }
    std::uint32_t seed = 2166136261u;
    for (unsigned char ch : id) {
        seed = (seed ^ ch) * 16777619u;
    }
    const unsigned slot = (group + seed % 3u) % 3u;
    return slot == 0 ? 1u + ((seed + group) & 1u) : 0u;
}

bool spendAction(const std::string& id, const WeaponParams& params, std::string& error) {
    if (!params.has_cost || params.cost_resource.empty()) {
        return true;
    }
    std::vector<Event> events;
    const bool paid = components().resourceConsume(
        id, params.cost_resource, params.cost_amount, events, error);
    for (auto& event : events) {
        postEvent(std::move(event));
    }
    if (!paid && error.empty()) {
        error = "npc_resource_unavailable: " + id;
    }
    return paid;
}

struct PendingRespawn {
    std::string entity;
    bool has_at = false;
    Vec3 at{0.0f};
    bool has_health = false;
    float health = 0.0f;
    float remaining_s = 0.0f;
};

struct CombatState {
    std::map<std::string, WeaponRuntime, std::less<>> weapons;
    std::vector<PendingRespawn> respawns;
    std::mt19937 rng{kDefaultSeed};
    std::uint64_t total_shots = 0;
    std::uint64_t total_hits = 0;
    std::uint64_t total_respawns = 0;
};

CombatState &state() {
    static CombatState value;
    return value;
}

WeaponParams readWeaponParams(const nlohmann::json &spec) {
    WeaponParams p;
    if (!spec.is_object()) {
        return p;
    }
    p.damage = spec.value("damage", p.damage);
    p.range = spec.value("range", p.range);
    p.aim_time_s = spec.value("aim_time_s", p.aim_time_s);
    p.cooldown_s = spec.value("cooldown_s", p.cooldown_s);
    p.spread_deg = spec.value("spread_deg", p.spread_deg);
    p.move_inaccuracy_deg = spec.value("move_inaccuracy_deg", p.move_inaccuracy_deg);
    p.bloom_per_shot_deg = spec.value("bloom_per_shot_deg", p.bloom_per_shot_deg);
    p.max_bloom_deg = spec.value("max_bloom_deg", p.max_bloom_deg);
    p.bloom_decay_deg_s = spec.value("bloom_decay_deg_s", p.bloom_decay_deg_s);
    p.whiz_radius_m = spec.value("whiz_radius_m", p.whiz_radius_m);
    p.muzzle_height = spec.value("muzzle_height", p.muzzle_height);
    if (const auto xz = spec.find("muzzle_xz"); xz != spec.end() && xz->is_array() &&
                                               xz->size() == 2) {
        p.muzzle_x = (*xz)[0].get<float>();
        p.muzzle_z = (*xz)[1].get<float>();
    }
    if (const auto mo = spec.find("muzzle_object"); mo != spec.end() && mo->is_string()) {
        p.muzzle_object = mo->get<std::string>();
    }
    if (const auto mlo = spec.find("muzzle_local_offset");
        mlo != spec.end() && mlo->is_array() && mlo->size() == 3) {
        p.muzzle_local_offset = Vec3(
            (*mlo)[0].get<float>(), (*mlo)[1].get<float>(), (*mlo)[2].get<float>());
        p.has_muzzle_local_offset = true;
    }
    p.target_height = spec.value("target_height", p.target_height);
    p.ray_count = spec.value("ray_count", p.ray_count);
    const auto cost_it = spec.find("cost");
    if (cost_it != spec.end() && cost_it->is_object()) {
        p.has_cost = true;
        p.cost_resource = cost_it->value("resource", std::string{});
        p.cost_amount = cost_it->value("amount", 0.0f);
    }
    return p;
}

struct TargetShape {
    bool valid = false;
    bool is_capsule = false;
    Vec3 feet{0.0f};
    float radius = 0.35f;
    float height = 1.8f;
    Vec3 aabb_min{0.0f};
    Vec3 aabb_max{0.0f};
    Vec3 aim_point{0.0f};
};

TargetShape resolveTargetShape(SceneData &scene, const std::string &target_id,
                               float target_height) {
    TargetShape out;
    auto &controller = AppRuntime::characterController();
    if (target_id == "player" && controller.ready()) {
        out.valid = true;
        out.is_capsule = true;
        out.feet = controller.position();
        out.radius = (std::max)(0.05f, controller.config().capsule_radius);
        out.height = (std::max)(out.radius * 2.0f, controller.currentCapsuleHeight());
        out.aim_point =
            out.feet + Vec3(0.0f, (std::min)(target_height, out.height * 0.7f), 0.0f);
        return out;
    }

    const TriangleMesh *mesh = scene.getFlatNodeMesh(target_id);
    if (!mesh || !mesh->transform) {
        return out;
    }

    const Matrix4x4 world = mesh->transform->getFinal();
    Vec3 lo(0.0f);
    Vec3 hi(0.0f);
    bool has_bounds = false;
    if (mesh->geometry) {
        const Vec3 *pts = mesh->geometry->get_positions_orig();
        const size_t count = mesh->geometry->get_positions_orig_count();
        if (pts && count > 0) {
            lo = world.transform_point(pts[0]);
            hi = lo;
            for (size_t i = 1; i < count; ++i) {
                const Vec3 wp = world.transform_point(pts[i]);
                lo.x = (std::min)(lo.x, wp.x);
                lo.y = (std::min)(lo.y, wp.y);
                lo.z = (std::min)(lo.z, wp.z);
                hi.x = (std::max)(hi.x, wp.x);
                hi.y = (std::max)(hi.y, wp.y);
                hi.z = (std::max)(hi.z, wp.z);
            }
            has_bounds = true;
        }
    }
    if (!has_bounds) {
        const Vec3 center = world.transform_point(Vec3(0.0f));
        lo = center - Vec3(0.35f, 0.0f, 0.35f);
        hi = center + Vec3(0.35f, 1.8f, 0.35f);
    }

    out.valid = true;
    out.is_capsule = false;
    out.aabb_min = lo;
    out.aabb_max = hi;
    out.feet = Vec3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
    out.height = (std::max)(0.2f, hi.y - lo.y);
    out.radius = (std::max)(0.15f, (std::max)(hi.x - lo.x, hi.z - lo.z) * 0.5f);
    out.aim_point = out.feet + Vec3(0.0f, (std::min)(target_height, out.height * 0.7f), 0.0f);
    return out;
}

RayTrophiSim::JoltIntegration::JoltWorld *resolveWorld(SceneData &scene) {
    if (auto *w = AppRuntime::characterController().collisionWorld()) {
        return w;
    }
    if (scene.rigid_body_system) {
        return scene.rigid_body_system->sharedWorld();
    }
    return nullptr;
}

std::string bodySourceName(SceneData &scene,
                           const RayTrophiSim::JoltIntegration::JoltWorld *world,
                           RayTrophiSim::JoltIntegration::JoltBodyHandle handle) {
    const auto &controller = AppRuntime::characterController();
    if (controller.collisionWorld() == world) {
        return controller.bodyName(handle);
    }
    if (!scene.rigid_body_system) {
        return {};
    }
    return scene.rigid_body_system->sourceNameForHandle(handle);
}

// Repeat from the same origin so thin obstacles touching the actor are preserved.
bool worldRaycastIgnoringSelf(SceneData &scene,
                              const RayTrophiSim::JoltIntegration::JoltWorld *world,
                              const std::string &self_id,
                              const Vec3 &origin,
                              const Vec3 &dir,
                              float max_dist,
                              float &out_dist,
                              Vec3 &out_point,
                              std::string &out_name) {
    if (!world || !world->isInitialized() || max_dist <= 0.0f) {
        return false;
    }
    RayTrophiSim::JoltIntegration::RaycastHit hit;
    if (!world->raycast(origin, dir, max_dist, hit)) {
        return false;
    }
    out_name = bodySourceName(scene, world, hit.body);
    if (!self_id.empty() && out_name == self_id) {
        const auto self_body = hit.body;
        if (!world->raycastIgnoring(origin, dir, max_dist, self_body, hit)) {
            out_name.clear();
            return false;
        }
        out_name = bodySourceName(scene, world, hit.body);
    }
    out_dist = hit.distance;
    out_point = hit.point;
    return true;
}

bool clearActionPath(SceneData &scene, const std::string &actor, const std::string &target,
                     const Vec3 &feet, const Vec3 &socket, const Vec3 &destination) {
    // An animated attachment can cross a wall while the character stays outside.
    const Vec3 centre(feet.x, socket.y, feet.z);
    return npcSegmentClear(scene, actor, target, socket, destination) &&
           npcSegmentClear(scene, actor, target, centre, socket);
}

float pointSegmentDistanceSq(const Vec3 &p, const Vec3 &a, const Vec3 &b) {
    const Vec3 ab = b - a;
    const float len_sq = ab.length_squared();
    if (len_sq <= 1e-10f) {
        return (p - a).length_squared();
    }
    const float t = std::clamp(Vec3::dot(p - a, ab) / len_sq, 0.0f, 1.0f);
    const Vec3 proj = a + ab * t;
    return (p - proj).length_squared();
}

bool intersectRaySphere(const Vec3 &origin, const Vec3 &dir, float max_dist,
                        const Vec3 &center, float radius, float &out_t) {
    const Vec3 oc = origin - center;
    const float b = Vec3::dot(oc, dir);
    const float c = oc.length_squared() - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) {
        return false;
    }
    const float t = -b - std::sqrt(disc);
    if (t < 0.0f || t > max_dist) {
        return false;
    }
    out_t = t;
    return true;
}

bool intersectRayCapsule(const Vec3 &origin, const Vec3 &dir, float max_dist,
                         const Vec3 &feet, float radius, float height, float &out_t) {
    const float r = (std::max)(0.01f, radius);
    const float h = (std::max)(r * 2.0f, height);
    const Vec3 a = feet + Vec3(0.0f, r, 0.0f);
    const Vec3 b = feet + Vec3(0.0f, h - r, 0.0f);
    if (pointSegmentDistanceSq(origin, a, b) <= r * r) {
        out_t = 0.0f;
        return true;
    }

    bool found = false;
    float best_t = max_dist;

    const Vec3 ab = b - a;
    const float seg_len = ab.length();
    if (seg_len > 1e-6f) {
        const Vec3 v = ab * (1.0f / seg_len);
        const Vec3 d_perp = dir - v * Vec3::dot(dir, v);
        const Vec3 m = origin - a;
        const Vec3 m_perp = m - v * Vec3::dot(m, v);
        const float qa = d_perp.length_squared();
        const float qb = Vec3::dot(m_perp, d_perp);
        const float qc = m_perp.length_squared() - r * r;
        const float disc = qb * qb - qa * qc;
        if (qa > 1e-10f && disc >= 0.0f) {
            const float t_cyl = (-qb - std::sqrt(disc)) / qa;
            if (t_cyl >= 0.0f && t_cyl <= best_t) {
                const float proj = Vec3::dot((origin + dir * t_cyl) - a, v);
                if (proj >= 0.0f && proj <= seg_len) {
                    best_t = t_cyl;
                    found = true;
                }
            }
        }
    }

    float t_sph = 0.0f;
    if (intersectRaySphere(origin, dir, best_t, a, r, t_sph)) {
        best_t = t_sph;
        found = true;
    }
    if (intersectRaySphere(origin, dir, best_t, b, r, t_sph)) {
        best_t = t_sph;
        found = true;
    }

    if (found) {
        out_t = best_t;
    }
    return found;
}

bool intersectRayAabb(const Vec3 &origin, const Vec3 &dir, float max_dist,
                      const Vec3 &bmin, const Vec3 &bmax, float &out_t) {
    float tmin = 0.0f;
    float tmax = max_dist;
    for (int axis = 0; axis < 3; ++axis) {
        if (std::fabs(dir[axis]) < 1e-8f) {
            if (origin[axis] < bmin[axis] || origin[axis] > bmax[axis]) {
                return false;
            }
        } else {
            const float inv = 1.0f / dir[axis];
            float t0 = (bmin[axis] - origin[axis]) * inv;
            float t1 = (bmax[axis] - origin[axis]) * inv;
            if (t0 > t1) {
                std::swap(t0, t1);
            }
            tmin = (std::max)(tmin, t0);
            tmax = (std::min)(tmax, t1);
            if (tmin > tmax) {
                return false;
            }
        }
    }
    if (tmin > max_dist) {
        return false;
    }
    out_t = tmin;
    return true;
}

Vec3 sampleConeDirection(const Vec3 &aim_dir, float spread_deg, std::mt19937 &rng) {
    if (spread_deg <= 0.0f) {
        return aim_dir;
    }
    const Vec3 ref =
        (std::fabs(aim_dir.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    const Vec3 tangent = Vec3::cross(ref, aim_dir).normalize();
    const Vec3 bitangent = Vec3::cross(aim_dir, tangent).normalize();

    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
    const float u1 = dist01(rng);
    const float u2 = dist01(rng);
    const float half_rad = spread_deg * (kPi / 180.0f);
    const float cos_theta = 1.0f - u1 * (1.0f - std::cos(half_rad));
    const float sin_theta = std::sqrt((std::max)(0.0f, 1.0f - cos_theta * cos_theta));
    const float phi = 2.0f * kPi * u2;

    const Vec3 offset = tangent * std::cos(phi) + bitangent * std::sin(phi);
    return (aim_dir * cos_theta + offset * sin_theta).normalize();
}

void postCombatEvent(const char *type, const std::string &target, const std::string &other,
                     const Vec3 &pos, float value, double time_s, const Vec3 *direction = nullptr) {
    Event ev;
    ev.type = type;
    ev.target = target;
    ev.other = other;
    ev.position[0] = pos.x;
    ev.position[1] = pos.y;
    ev.position[2] = pos.z;
    if (direction) {
        ev.normal[0] = direction->x;
        ev.normal[1] = direction->y;
        ev.normal[2] = direction->z;
    }
    ev.value = value;
    ev.time_s = time_s;
    postEvent(std::move(ev));
}

// Same yaw convention as GameNpc's setWorldPositionAndYaw: forward = (sin, 0, cos).
Vec3 muzzlePoint(const WeaponParams &wp, const Vec3 &npc_feet, float npc_yaw) {
    const float c = std::cos(npc_yaw);
    const float sn = std::sin(npc_yaw);
    return npc_feet + Vec3(c * wp.muzzle_x + sn * wp.muzzle_z, wp.muzzle_height,
                           -sn * wp.muzzle_x + c * wp.muzzle_z);
}

// Resolves the live world-space barrel tip from an attached weapon mesh (BoneAttachment)
// when present, so muzzle flash, light pulse, and bullet rays track crouch/strafe/recoil
// animations instead of staying fixed at a static offset. Falls back to muzzlePoint().
Vec3 resolveLiveMuzzlePoint(SceneData &scene,
                            const EntityRecord *source,
                            const WeaponParams &wp,
                            const Vec3 &npc_feet,
                            float npc_yaw) {
    const Vec3 fallback = muzzlePoint(wp, npc_feet, npc_yaw);
    if (!source || source->npc_agent.character.empty()) {
        return fallback;
    }
    std::string weapon_obj = wp.muzzle_object;
    if (weapon_obj.empty()) {
        const auto attachments = BoneAttachment::list(source->npc_agent.character);
        for (const auto &att : attachments) {
            if (att.enabled && !att.object_name.empty()) {
                weapon_obj = att.object_name;
                break;
            }
        }
    }
    if (weapon_obj.empty()) {
        return fallback;
    }
    TriangleMesh *mesh = scene.getFlatNodeMesh(weapon_obj);
    if (!mesh || !mesh->transform) {
        return fallback;
    }
    const Matrix4x4 world = mesh->transform->getFinal();
    if (wp.has_muzzle_local_offset) {
        const Vec3 tip = world.transform_point(wp.muzzle_local_offset);
        if (std::isfinite(tip.x) && std::isfinite(tip.y) && std::isfinite(tip.z)) {
            return tip;
        }
        return fallback;
    }
    if (!mesh->geometry) {
        return fallback;
    }
    const size_t n = mesh->geometry->get_positions_orig_count();
    const Vec3 *pts = mesh->geometry->get_positions_orig();
    if (n == 0 || !pts) {
        return fallback;
    }
    struct LocalAabbCache {
        size_t count = 0;
        Vec3 lo{0.0f, 0.0f, 0.0f};
        Vec3 hi{0.0f, 0.0f, 0.0f};
    };
    static std::map<const TriangleMesh *, LocalAabbCache> s_weapon_aabb_cache;
    auto &cached = s_weapon_aabb_cache[mesh];
    if (cached.count != n) {
        Vec3 lo = pts[0];
        Vec3 hi = pts[0];
        for (size_t i = 1; i < n; ++i) {
            lo.x = (std::min)(lo.x, pts[i].x);
            lo.y = (std::min)(lo.y, pts[i].y);
            lo.z = (std::min)(lo.z, pts[i].z);
            hi.x = (std::max)(hi.x, pts[i].x);
            hi.y = (std::max)(hi.y, pts[i].y);
            hi.z = (std::max)(hi.z, pts[i].z);
        }
        cached.count = n;
        cached.lo = lo;
        cached.hi = hi;
    }
    const Vec3 &lo = cached.lo;
    const Vec3 &hi = cached.hi;
    const Vec3 fwd(std::sin(npc_yaw), 0.0f, std::cos(npc_yaw));
    Vec3 corners[8];
    float proj[8];
    float max_proj = -1e30f;
    float min_proj = 1e30f;
    for (int i = 0; i < 8; ++i) {
        const Vec3 local(
            (i & 1) ? hi.x : lo.x,
            (i & 2) ? hi.y : lo.y,
            (i & 4) ? hi.z : lo.z);
        corners[i] = world.transform_point(local);
        proj[i] = Vec3::dot(corners[i] - npc_feet, fwd);
        max_proj = (std::max)(max_proj, proj[i]);
        min_proj = (std::min)(min_proj, proj[i]);
    }
    const float span = (std::max)(0.05f, max_proj - min_proj);
    const float cutoff = max_proj - span * 0.18f;
    Vec3 sum(0.0f, 0.0f, 0.0f);
    int count = 0;
    for (int i = 0; i < 8; ++i) {
        if (proj[i] >= cutoff) {
            sum = sum + corners[i];
            ++count;
        }
    }
    if (count > 0) {
        const Vec3 tip = sum * (1.0f / static_cast<float>(count));
        if (std::isfinite(tip.x) && std::isfinite(tip.y) && std::isfinite(tip.z) &&
            (tip - npc_feet).length() < 3.0f) {
            return tip;
        }
    }
    return fallback;
}

bool fireWeaponShot(SceneData &scene, const std::string &npc_id, const WeaponParams &wp,
                    const Vec3 &npc_feet, float npc_yaw, const std::string &target_id,
                    const TargetShape &target, bool ignore_range, nlohmann::json &report) {
    const auto* source = components().find(npc_id);
    if (!source || (source->health.enabled && source->health.dead)) {
        return false;
    }
    CombatState &s = state();
    WeaponRuntime &rt = s.weapons[npc_id];
    const Vec3 muzzle = resolveLiveMuzzlePoint(scene, source, wp, npc_feet, npc_yaw);
    Vec3 aim_delta = target.aim_point - muzzle;
    const float aim_len = aim_delta.length();
    const Vec3 aim_dir =
        aim_len > 1e-6f ? (aim_delta * (1.0f / aim_len)) : Vec3(0.0f, 0.0f, 1.0f);
    const float cast_range =
        ignore_range ? (std::max)(wp.range, aim_len + 1.0f) : wp.range;

    const auto *world = resolveWorld(scene);
    bool any_hit = false;
    int rays_hit = 0;
    float best_hit_dist = std::numeric_limits<float>::infinity();
    Vec3 best_hit_point = target.aim_point;
    std::string first_occluder;

    const float move_spread =
        std::clamp(rt.target_speed_mps / 3.5f, 0.0f, 1.5f) * wp.move_inaccuracy_deg;
    const float effective_spread =
        wp.spread_deg + move_spread + rt.bloom_deg + cachedNpcAtmosphere(npc_id).spread_add_deg;
    const Vec3 listener_pos =
        target.feet + Vec3(0.0f, target.is_capsule ? target.height * 0.85f : wp.target_height, 0.0f);
    bool has_whiz = false;
    float best_whiz_dist = wp.whiz_radius_m;
    Vec3 best_whiz_point = listener_pos;
    Vec3 best_whiz_dir = aim_dir;
    for (int i = 0; i < wp.ray_count; ++i) {
        const Vec3 ray_dir = sampleConeDirection(aim_dir, effective_spread, s.rng);
        float world_dist = 0.0f;
        Vec3 world_point(0.0f);
        std::string world_name;
        const bool world_hit = worldRaycastIgnoringSelf(
            scene, world, npc_id, muzzle, ray_dir, cast_range, world_dist, world_point,
            world_name);

        bool ray_hits_target = false;
        float hit_dist = cast_range;
        Vec3 hit_point = muzzle + ray_dir * cast_range;

        if (target.is_capsule) {
            float cap_t = 0.0f;
            if (intersectRayCapsule(muzzle, ray_dir, cast_range, target.feet, target.radius,
                                    target.height, cap_t) &&
                (!world_hit || world_name == target_id || cap_t <= world_dist + 0.001f)) {
                ray_hits_target = true;
                hit_dist = cap_t;
                hit_point = muzzle + ray_dir * cap_t;
            } else if (world_hit && first_occluder.empty()) {
                first_occluder = world_name;
            }
        } else {
            if (world_hit && world_name == target_id && world_dist <= cast_range) {
                ray_hits_target = true;
                hit_dist = world_dist;
                hit_point = world_point;
            } else {
                float box_t = 0.0f;
                if (intersectRayAabb(muzzle, ray_dir, cast_range, target.aabb_min, target.aabb_max,
                                     box_t) &&
                    (!world_hit || box_t <= world_dist + 0.001f)) {
                    ray_hits_target = true;
                    hit_dist = box_t;
                    hit_point = muzzle + ray_dir * box_t;
                } else if (world_hit && first_occluder.empty()) {
                    first_occluder = world_name;
                }
            }
        }

        if (ray_hits_target) {
            any_hit = true;
            ++rays_hit;
            if (hit_dist < best_hit_dist) {
                best_hit_dist = hit_dist;
                best_hit_point = hit_point;
            }
        } else if (wp.whiz_radius_m > 0.05f) {
            const float max_t = world_hit ? world_dist : cast_range;
            const float closest_t = Vec3::dot(listener_pos - muzzle, ray_dir);
            if (closest_t > 0.5f && closest_t < max_t) {
                const Vec3 closest_pt = muzzle + ray_dir * closest_t;
                const float whiz_dist = (listener_pos - closest_pt).length();
                if (whiz_dist <= best_whiz_dist) {
                    has_whiz = true;
                    best_whiz_dist = whiz_dist;
                    best_whiz_point = closest_pt;
                    best_whiz_dir = ray_dir;
                }
            }
        }
    }

    const double now = runtimeClockSeconds();
    ++rt.shots;
    ++s.total_shots;
    if (any_hit) {
        ++rt.hits;
        ++s.total_hits;
    }
    rt.last_hit = any_hit;
    rt.last_fire_time_s = now;
    rt.cooldown_remaining_s = wp.cooldown_s;
    rt.aim_elapsed_s = 0.0f;
    rt.bloom_deg = (std::min)(wp.max_bloom_deg, rt.bloom_deg + wp.bloom_per_shot_deg);
    rt.state = "cooldown";

    postCombatEvent("npc.fired", npc_id, target_id, muzzle, any_hit ? 1.0f : 0.0f, now, &aim_dir);

    if (any_hit) {
        postCombatEvent("npc.hit", target_id, npc_id, best_hit_point, wp.damage, now);
        std::vector<Event> emitted;
        std::string dmg_error;
        if (components().applyDamage(target_id, wp.damage, now, emitted, dmg_error)) {
            for (auto &ev : emitted) {
                if (ev.other.empty()) {
                    ev.other = npc_id;
                }
                ev.position[0] = best_hit_point.x;
                ev.position[1] = best_hit_point.y;
                ev.position[2] = best_hit_point.z;
                postEvent(std::move(ev));
            }
        }
    } else if (has_whiz && wp.whiz_radius_m > 0.05f) {
        const float intensity = std::clamp(1.0f - (best_whiz_dist / wp.whiz_radius_m), 0.1f, 1.0f);
        postCombatEvent("npc.bullet_whiz", target_id, npc_id, best_whiz_point, intensity, now,
                        &best_whiz_dir);
    }

    report = nlohmann::json{
        {"npc", npc_id},
        {"target", target_id},
        {"muzzle", {muzzle.x, muzzle.y, muzzle.z}},
        {"aim_point", {target.aim_point.x, target.aim_point.y, target.aim_point.z}},
        {"rays", wp.ray_count},
        {"rays_hit", rays_hit},
        {"hit", any_hit},
        {"damage", any_hit ? wp.damage : 0.0f},
        {"hit_point", {best_hit_point.x, best_hit_point.y, best_hit_point.z}},
        {"hit_distance", any_hit ? best_hit_dist : -1.0f},
        {"occluded_by", first_occluder}};
    return true;
}

RayTrophiSim::RigidBodyObject *findRigidBody(SceneData &scene, const std::string &name) {
    for (auto &rb : scene.rigid_bodies) {
        if (rb.source_name == name) {
            return &rb;
        }
    }
    return nullptr;
}

bool executeRespawn(SceneData &scene, const PendingRespawn &req, std::string &error) {
    EntityRecord *rec = components().findMutable(req.entity);
    auto &controller = AppRuntime::characterController();
    const bool is_player = (req.entity == "player");
    TriangleMesh *mesh = scene.getFlatNodeMesh(req.entity);

    if (!rec && !(is_player && controller.ready()) && !mesh) {
        error = "entity_not_found: " + req.entity;
        return false;
    }

    const double now = runtimeClockSeconds();
    float restored_health = 0.0f;
    if (rec && rec->health.enabled) {
        rec->health.dead = false;
        restored_health = req.has_health
                              ? (std::min)(req.health, rec->health.max)
                              : rec->health.max;
        rec->health.current = (std::max)(0.0f, restored_health);
        rec->health.invulnerable_until_s =
            now + static_cast<double>(rec->health.invulnerable_s);
    }

    if (const auto wit = state().weapons.find(req.entity); wit != state().weapons.end()) {
        wit->second.aim_elapsed_s = 0.0f;
        wit->second.cooldown_remaining_s = 0.0f;
        wit->second.repeats = 0;
        wit->second.state = "idle";
    }

    Vec3 respawn_pos(0.0f);
    if (is_player && controller.ready()) {
        if (req.has_at) {
            controller.teleport(req.at);
            respawn_pos = req.at;
        } else if (const auto checkpoint = activeCheckpointPose(scene)) {
            // An objectives checkpoint overrides the controller spawn.
            controller.teleport(checkpoint->position);
            // Authored facing: yaw about up from the spawn heading (the controller's own yaw).
            controller.setYawPitch(checkpoint->yaw_deg * 0.01745329252f, 0.0f);
            respawn_pos = checkpoint->position;
        } else if (controller.config().has_spawn) {
            controller.teleport(controller.config().spawn);
            respawn_pos = controller.config().spawn;
        } else {
            respawn_pos = controller.position();
        }
    } else if (mesh && mesh->transform) {
        if (req.has_at) {
            if (auto *rb = findRigidBody(scene, req.entity)) {
                const bool baked =
                    rb->has_written &&
                    rb->kind == RayTrophiSim::BodyKind::Rigid &&
                    rb->render_writeback == RayTrophiSim::RigidRenderWriteback::Bake;
                if (scene.rigid_body_system) {
                    scene.rigid_body_system->destroyBodyForNode(req.entity);
                }
                if (baked) {
                    scene.applyRigidBakedTransform(req.entity, Matrix4x4::identity());
                }
                scene.clearRigidTransformRestCache(req.entity);
                rb->has_written = false;
                rb->last_rigid_delta = Matrix4x4::identity();
            }
            Matrix4x4 desired = mesh->transform->getFinal();
            desired.m[0][3] = req.at.x;
            desired.m[1][3] = req.at.y;
            desired.m[2][3] = req.at.z;
            mesh->transform->setCurrent(desired * mesh->transform->base.inverse());
            scene.applyRigidBakedTransform(req.entity, Matrix4x4::identity());
            g_gpu_refit_pending = true;
            respawn_pos = req.at;
        } else {
            const Matrix4x4 &m = mesh->transform->getFinal();
            respawn_pos = Vec3(m.m[0][3], m.m[1][3], m.m[2][3]);
        }
    } else if (req.has_at) {
        respawn_pos = req.at;
    }

    ++state().total_respawns;
    postCombatEvent("entity.respawned", req.entity, std::string{}, respawn_pos,
                    restored_health, now);
    return true;
}

void tick(SceneData &scene, float dt) {
    if (!std::isfinite(dt) || dt <= 0.0f || !liveSession()) {
        return;
    }
    const float step = (std::min)(dt, 0.25f);
    CombatState &s = state();

    // 1. Tick pending respawns.
    for (std::size_t i = 0; i < s.respawns.size();) {
        s.respawns[i].remaining_s -= step;
        if (s.respawns[i].remaining_s <= 0.0f) {
            PendingRespawn ready = std::move(s.respawns[i]);
            s.respawns.erase(s.respawns.begin() + static_cast<std::ptrdiff_t>(i));
            std::string err;
            (void)executeRespawn(scene, ready, err);
        } else {
            ++i;
        }
    }

    // 2. Collect NPC entity IDs first so firing can safely mutate health/resources.
    std::vector<std::string> npc_ids;
    components().visitNpcAgents([&npc_ids](const EntityRecord &rec) {
        if (rec.npc_agent.enabled && !rec.npc_agent.weapon.is_null()) {
            npc_ids.push_back(rec.entity_id);
        }
    });

    for (const std::string &npc_id : npc_ids) {
        EntityRecord *rec = components().findMutable(npc_id);
        if (!rec || !rec->npc_agent.enabled || rec->npc_agent.weapon.is_null()) {
            continue;
        }
        WeaponRuntime &rt = s.weapons[npc_id];
        // Any interrupted tick cancels queued repeats. Restore only after all
        // current gameplay conditions still hold for the same entity.
        const unsigned pending = std::exchange(rt.repeats, 0u);
        rt.cooldown_remaining_s = (std::max)(0.0f, rt.cooldown_remaining_s - step);

        if (rec->health.enabled && rec->health.dead) {
            rt.aim_elapsed_s = 0.0f;
            rt.state = "idle";
            continue;
        }

        const NpcAgentComponent &npc = rec->npc_agent;
        const bool engages = npc.state != "flee" &&
            (npc.role == "guard" || npc.role == "chase" || npc.state == "chase");
        if (!engages) {
            rt.aim_elapsed_s = 0.0f;
            rt.state = rt.cooldown_remaining_s > 0.0f ? "cooldown" : "idle";
            continue;
        }

        Vec3 npc_feet(0.0f);
        float npc_yaw = 0.0f;
        if (!npcWorldPose(scene, npc_id, npc_feet, npc_yaw)) {
            rt.aim_elapsed_s = 0.0f;
            rt.state = rt.cooldown_remaining_s > 0.0f ? "cooldown" : "idle";
            continue;
        }

        const std::string target_id =
            npc.target_entity.empty() ? std::string("player") : npc.target_entity;
        const EntityRecord *target_rec = components().find(target_id);
        if (target_rec && target_rec->health.enabled && target_rec->health.dead) {
            rt.aim_elapsed_s = 0.0f;
            rt.state = rt.cooldown_remaining_s > 0.0f ? "cooldown" : "idle";
            continue;
        }

        const WeaponParams wp = readWeaponParams(npc.weapon);
        rt.bloom_deg = (std::max)(0.0f, rt.bloom_deg - wp.bloom_decay_deg_s * step);
        const TargetShape target = resolveTargetShape(scene, target_id, wp.target_height);
        if (!target.valid) {
            rt.aim_elapsed_s = 0.0f;
            rt.has_last_target = false;
            rt.target_speed_mps = 0.0f;
            rt.state = rt.cooldown_remaining_s > 0.0f ? "cooldown" : "idle";
            continue;
        }
        if (rt.has_last_target && step > 1e-4f) {
            const float inst_speed = std::hypot(target.feet.x - rt.last_target_pos.x,
                                                target.feet.z - rt.last_target_pos.z) / step;
            rt.target_speed_mps = rt.target_speed_mps * 0.7f + (std::min)(inst_speed, 12.0f) * 0.3f;
        }
        rt.last_target_pos = target.feet;
        rt.has_last_target = true;

        const Vec3 muzzle = resolveLiveMuzzlePoint(scene, rec, wp, npc_feet, npc_yaw);
        const Vec3 delta = target.aim_point - muzzle;
        const float dist_to_target = delta.length();
        // Alignment is the BODY facing the target (the controller turns the body, from
        // its feet). Measured from a side-mounted muzzle (muzzle_xz) the angle grows as
        // the target closes in (0.42 m offset = 13 deg at 1.8 m) and a sentry stopped
        // firing at point-blank range. The shot ray itself still leaves the muzzle.
        const Vec3 body_delta = target.aim_point - npc_feet;
        const float horizontal = std::hypot(body_delta.x, body_delta.z);
        const float forward =
            std::sin(npc_yaw) * body_delta.x + std::cos(npc_yaw) * body_delta.z;
        const float half_angle = (std::min)(8.0f, npc.sight_fov_deg * 0.5f);
        const bool aligned = horizontal > 1e-4f &&
            forward >= horizontal * std::cos(half_angle * kPi / 180.0f);
        if (!aligned || dist_to_target > wp.range ||
            !clearActionPath(scene, npc_id, target_id, npc_feet, muzzle, target.aim_point)) {
            rt.aim_elapsed_s = 0.0f;
            rt.state = rt.cooldown_remaining_s > 0.0f ? "cooldown" : "idle";
            continue;
        }

        const bool varied = wp.has_cost && components().hasTag(npc_id, "npc_cadence:varied");
        float remainingFraction = 1.f;
        if (varied) {
            const auto pool = rec->resources.find(wp.cost_resource);
            if (pool == rec->resources.end() ||
                pool->second.current + 1.e-6f < wp.cost_amount ||
                pool->second.transfer_remaining_s > 0.f) {
                rt.aim_elapsed_s = 0.f;
                rt.state = "idle";
                continue;
            }
            const auto& balance = pool->second;
            const float capacity = balance.max > 0.f ? balance.max : balance.start;
            remainingFraction = (balance.current - wp.cost_amount) / (std::max)(capacity, .001f);
            if (balance.current > .25f * capacity && rt.sequenceTarget == target_id) {
                rt.repeats = pending;
            }
        }
        const float effective_aim_time =
            wp.aim_time_s * cachedNpcAtmosphere(npc_id).aim_time_scale;
        rt.aim_elapsed_s += step;
        rt.state = rt.cooldown_remaining_s > 0.0f ? "cooldown" : "aiming";
        if ((!rt.repeats && rt.aim_elapsed_s < effective_aim_time) ||
            rt.cooldown_remaining_s > 0.0f) {
            continue;
        }

        std::string costError;
        if (!spendAction(npc_id, wp, costError)) {
            rt.repeats = 0;
            rt.state = "idle";
            continue;
        }

        nlohmann::json shot_report;
        if (!fireWeaponShot(scene, npc_id, wp, npc_feet, npc_yaw, target_id, target,
                            false, shot_report) || !varied) {
            continue;
        }
        const bool continuing = rt.repeats > 0;
        if (continuing) {
            --rt.repeats;
            if (remainingFraction <= .25f) {
                rt.repeats = 0;
            }
        } else {
            rt.sequenceTarget = target_id;
            rt.repeats = nextRepeats(npc_id, rt.groups++, remainingFraction);
            if (rt.repeats) {
                ++rt.series;
            }
        }
        if (!rt.repeats) {
            const float rest = remainingFraction <= .25f ? 2.4f : (continuing ? 1.7f : 1.05f);
            rt.cooldown_remaining_s = (std::max)(rest, wp.cooldown_s);
        }
    }
}

bool validateRespawn(nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action, {"type", "entity", "at", "health", "delay_s"}, error)) {
        return false;
    }
    if (!action.contains("entity") || !action["entity"].is_string() ||
        action["entity"].get_ref<const std::string &>().empty()) {
        error = "entity_respawn_requires_entity";
        return false;
    }
    if (action.contains("at") && !jsonVector(action["at"], 3, -1e6, 1e6)) {
        error = "entity_respawn_invalid_at";
        return false;
    }
    if (action.contains("health")) {
        const auto &h = action["health"];
        if (!h.is_number() || !std::isfinite(h.get<double>()) || h.get<double>() <= 0.0 ||
            h.get<double>() > 1e9) {
            error = "entity_respawn_invalid_health";
            return false;
        }
    }
    if (action.contains("delay_s") && !jsonScalar(action["delay_s"], 0.0, 3600.0)) {
        error = "entity_respawn_invalid_delay_s";
        return false;
    }
    return true;
}

bool executeRespawnAction(ActionContext &context, std::string &error) {
    const auto &a = context.command.action;
    std::string entity = a["entity"].get<std::string>();
    if (entity == "$target") {
        entity = context.command.event.target;
    } else if (entity == "$other") {
        entity = context.command.event.other;
    }
    if (entity.empty()) {
        error = "entity_respawn_requires_entity";
        return false;
    }

    PendingRespawn req;
    req.entity = entity;
    if (a.contains("at")) {
        req.has_at = true;
        req.at = Vec3(a["at"][0].get<float>(), a["at"][1].get<float>(), a["at"][2].get<float>());
    }
    if (a.contains("health")) {
        req.has_health = true;
        req.health = a["health"].get<float>();
    }
    req.remaining_s = a.value("delay_s", 0.0f);

    if (req.remaining_s <= 0.0f) {
        return executeRespawn(context.scene, req, error);
    }

    if (!components().find(req.entity) &&
        !(req.entity == "player" && AppRuntime::characterController().ready()) &&
        !context.scene.getFlatNodeMesh(req.entity)) {
        error = "entity_not_found: " + req.entity;
        return false;
    }

    auto &respawns = state().respawns;
    for (auto &existing : respawns) {
        if (existing.entity == req.entity) {
            existing = std::move(req);
            return true;
        }
    }
    respawns.push_back(std::move(req));
    return true;
}

} // namespace

bool npcSegmentClear(SceneData &scene, const std::string &actor, const std::string &target,
                     const Vec3 &start, const Vec3 &end) {
    const Vec3 delta = end - start;
    const float distance = delta.length();
    if (distance <= 1e-4f) {
        return true;
    }
    float hit_distance = 0.0f;
    Vec3 point(0.0f);
    std::string name;
    if (!worldRaycastIgnoringSelf(scene, resolveWorld(scene), actor, start, delta / distance,
                                  distance, hit_distance, point, name)) {
        return true;
    }
    return !target.empty() && name == target;
}

bool normalizeNpcWeaponJson(const std::string &entity_id, const nlohmann::json &spec,
                            nlohmann::json &out, std::string &error) {
    if (spec.is_null()) {
        out = nullptr;
        return true;
    }
    if (!spec.is_object()) {
        error = "npc_weapon_must_be_object: " + entity_id;
        return false;
    }

    static constexpr const char *kAllowedKeys[] = {
        "damage", "range", "aim_time_s", "cooldown_s", "spread_deg",
        "move_inaccuracy_deg", "bloom_per_shot_deg", "max_bloom_deg",
        "bloom_decay_deg_s", "whiz_radius_m",
        "muzzle_height", "muzzle_xz", "target_height", "ray_count", "cost"};
    for (const auto &item : spec.items()) {
        bool known = false;
        for (const char *allowed : kAllowedKeys) {
            if (item.key() == allowed) {
                known = true;
                break;
            }
        }
        if (!known) {
            error = "unknown_npc_weapon_field: " + item.key();
            return false;
        }
    }

    auto readScalar = [&](const char *key, double default_val, double min_val, double max_val,
                          bool open_min, float &dest) {
        const auto it = spec.find(key);
        if (it == spec.end()) {
            dest = static_cast<float>(default_val);
            return true;
        }
        if (!it->is_number()) {
            error = std::string("invalid_npc_weapon_") + key + ": " + entity_id;
            return false;
        }
        const double v = it->get<double>();
        const bool min_ok = open_min ? (v > min_val && static_cast<float>(v) > 0.0f)
                                     : (v >= min_val);
        if (!std::isfinite(v) || !min_ok || v > max_val) {
            error = std::string("invalid_npc_weapon_") + key + ": " + entity_id;
            return false;
        }
        dest = static_cast<float>(v);
        return true;
    };

    float damage = 10.0f;
    float range = 25.0f;
    float aim_time_s = 0.45f;
    float cooldown_s = 0.85f;
    float spread_deg = 3.5f;
    float move_inaccuracy_deg = 2.5f;
    float bloom_per_shot_deg = 1.0f;
    float max_bloom_deg = 5.0f;
    float bloom_decay_deg_s = 3.5f;
    float whiz_radius_m = 2.4f;
    float muzzle_height = 1.35f;
    float target_height = 1.1f;
    if (!readScalar("damage", 10.0, 0.0, 1e6, true, damage) ||
        !readScalar("range", 25.0, 0.0, 1000.0, true, range) ||
        !readScalar("aim_time_s", 0.45, 0.0, 60.0, false, aim_time_s) ||
        !readScalar("cooldown_s", 0.85, 0.01, 60.0, false, cooldown_s) ||
        !readScalar("spread_deg", 3.5, 0.0, 45.0, false, spread_deg) ||
        !readScalar("move_inaccuracy_deg", 2.5, 0.0, 45.0, false, move_inaccuracy_deg) ||
        !readScalar("bloom_per_shot_deg", 1.0, 0.0, 30.0, false, bloom_per_shot_deg) ||
        !readScalar("max_bloom_deg", 5.0, 0.0, 45.0, false, max_bloom_deg) ||
        !readScalar("bloom_decay_deg_s", 3.5, 0.0, 60.0, false, bloom_decay_deg_s) ||
        !readScalar("whiz_radius_m", 2.4, 0.0, 15.0, false, whiz_radius_m) ||
        !readScalar("muzzle_height", 1.35, 0.0, 10.0, false, muzzle_height) ||
        !readScalar("target_height", 1.1, 0.0, 10.0, false, target_height)) {
        return false;
    }

    float muzzle_xz[2] = {0.0f, 0.0f};
    if (const auto it = spec.find("muzzle_xz"); it != spec.end()) {
        if (!it->is_array() || it->size() != 2 || !(*it)[0].is_number() ||
            !(*it)[1].is_number() || !std::isfinite((*it)[0].get<double>()) ||
            !std::isfinite((*it)[1].get<double>()) ||
            std::abs((*it)[0].get<double>()) > 10.0 || std::abs((*it)[1].get<double>()) > 10.0) {
            error = "invalid_npc_weapon_muzzle_xz: " + entity_id;
            return false;
        }
        muzzle_xz[0] = (*it)[0].get<float>();
        muzzle_xz[1] = (*it)[1].get<float>();
    }

    std::string muzzle_object;
    if (const auto it = spec.find("muzzle_object"); it != spec.end() && !it->is_null()) {
        if (!it->is_string() || it->get_ref<const std::string &>().size() > 256) {
            error = "invalid_npc_weapon_muzzle_object: " + entity_id;
            return false;
        }
        muzzle_object = it->get<std::string>();
    }

    float muzzle_local_offset[3] = {0.0f, 0.0f, 0.0f};
    bool has_muzzle_local_offset = false;
    if (const auto it = spec.find("muzzle_local_offset"); it != spec.end() && !it->is_null()) {
        if (!it->is_array() || it->size() != 3 || !(*it)[0].is_number() ||
            !(*it)[1].is_number() || !(*it)[2].is_number()) {
            error = "invalid_npc_weapon_muzzle_local_offset: " + entity_id;
            return false;
        }
        muzzle_local_offset[0] = (*it)[0].get<float>();
        muzzle_local_offset[1] = (*it)[1].get<float>();
        muzzle_local_offset[2] = (*it)[2].get<float>();
        has_muzzle_local_offset = true;
    }

    int ray_count = 1;
    if (const auto it = spec.find("ray_count"); it != spec.end()) {
        if (!it->is_number_integer()) {
            error = "invalid_npc_weapon_ray_count: " + entity_id;
            return false;
        }
        const std::int64_t count = it->get<std::int64_t>();
        if (count < 1 || count > 16) {
            error = "invalid_npc_weapon_ray_count: " + entity_id;
            return false;
        }
        ray_count = static_cast<int>(count);
    }

    bool has_cost = false;
    std::string cost_resource;
    float cost_amount = 0.0f;
    if (const auto it = spec.find("cost"); it != spec.end() && !it->is_null()) {
        if (!it->is_object()) {
            error = "npc_weapon_cost_must_be_object: " + entity_id;
            return false;
        }
        for (const auto &citem : it->items()) {
            if (citem.key() != "resource" && citem.key() != "amount") {
                error = "unknown_npc_weapon_cost_field: " + citem.key();
                return false;
            }
        }
        const auto res_it = it->find("resource");
        if (res_it == it->end() || !res_it->is_string() ||
            res_it->get_ref<const std::string &>().empty()) {
            error = "invalid_npc_weapon_cost_resource: " + entity_id;
            return false;
        }
        const auto amt_it = it->find("amount");
        if (amt_it == it->end() || !amt_it->is_number() ||
            !std::isfinite(amt_it->get<double>()) || amt_it->get<double>() <= 0.0 ||
            amt_it->get<double>() > 1e9) {
            error = "invalid_npc_weapon_cost_amount: " + entity_id;
            return false;
        }
        has_cost = true;
        cost_resource = res_it->get<std::string>();
        cost_amount = amt_it->get<float>();
    }

    nlohmann::json normalized = nlohmann::json::object();
    normalized["damage"] = damage;
    normalized["range"] = range;
    normalized["aim_time_s"] = aim_time_s;
    normalized["cooldown_s"] = cooldown_s;
    normalized["spread_deg"] = spread_deg;
    if (spec.contains("move_inaccuracy_deg")) {
        normalized["move_inaccuracy_deg"] = move_inaccuracy_deg;
    }
    if (spec.contains("bloom_per_shot_deg")) {
        normalized["bloom_per_shot_deg"] = bloom_per_shot_deg;
    }
    if (spec.contains("max_bloom_deg")) {
        normalized["max_bloom_deg"] = max_bloom_deg;
    }
    if (spec.contains("bloom_decay_deg_s")) {
        normalized["bloom_decay_deg_s"] = bloom_decay_deg_s;
    }
    if (spec.contains("whiz_radius_m")) {
        normalized["whiz_radius_m"] = whiz_radius_m;
    }
    normalized["muzzle_height"] = muzzle_height;
    if (muzzle_xz[0] != 0.0f || muzzle_xz[1] != 0.0f) {
        normalized["muzzle_xz"] = {muzzle_xz[0], muzzle_xz[1]};
    }
    if (!muzzle_object.empty()) {
        normalized["muzzle_object"] = muzzle_object;
    }
    if (has_muzzle_local_offset) {
        normalized["muzzle_local_offset"] = {
            muzzle_local_offset[0], muzzle_local_offset[1], muzzle_local_offset[2]};
    }
    normalized["target_height"] = target_height;
    normalized["ray_count"] = ray_count;
    if (has_cost) {
        normalized["cost"] = {{"resource", cost_resource}, {"amount", cost_amount}};
    }
    out = std::move(normalized);
    return true;
}

bool npcWeaponPhase(const std::string &npc, std::string &phase, double &last_fire_time_s) {
    const CombatState &s = state();
    const auto it = s.weapons.find(npc);
    if (it == s.weapons.end()) {
        return false;
    }
    phase = it->second.state;
    last_fire_time_s = it->second.last_fire_time_s;
    return true;
}

nlohmann::json combatStatus() {
    const CombatState &s = state();
    nlohmann::json weapons = nlohmann::json::array();
    components().visitNpcAgents([&](const EntityRecord &rec) {
        if (!rec.npc_agent.enabled || rec.npc_agent.weapon.is_null()) {
            return;
        }
        WeaponRuntime rt;
        if (const auto it = s.weapons.find(rec.entity_id); it != s.weapons.end()) {
            rt = it->second;
        }
        const WeaponParams wp = readWeaponParams(rec.npc_agent.weapon);
        const std::string target_id = rec.npc_agent.target_entity.empty()
                                          ? std::string("player")
                                          : rec.npc_agent.target_entity;
        weapons.push_back({{"npc", rec.entity_id},
                           {"target", target_id},
                           {"role", rec.npc_agent.role},
                           {"state", rt.state},
                           {"aim_elapsed_s", rt.aim_elapsed_s},
                           {"aim_time_s", wp.aim_time_s},
                           {"cooldown_remaining_s", rt.cooldown_remaining_s},
                           {"cooldown_s", wp.cooldown_s},
                           {"shots", rt.shots},
                           {"series", rt.series},
                           {"pending_repeats", rt.repeats},
                           {"hits", rt.hits},
                           {"last_hit", rt.last_hit},
                           {"last_fire_time_s", rt.last_fire_time_s}});
    });

    nlohmann::json dead = nlohmann::json::array();
    const nlohmann::json snap = components().snapshot();
    if (const auto ents = snap.find("entities"); ents != snap.end() && ents->is_object()) {
        for (auto it = ents->begin(); it != ents->end(); ++it) {
            if (!it.value().is_object()) {
                continue;
            }
            const auto health = it.value().find("health");
            if (health != it.value().end() && health->is_object() &&
                health->value("dead", false)) {
                dead.push_back(it.key());
            }
        }
    }

    nlohmann::json respawns = nlohmann::json::array();
    for (const auto &r : s.respawns) {
        nlohmann::json row = {{"entity", r.entity},
                              {"remaining_s", r.remaining_s},
                              {"has_at", r.has_at}};
        if (r.has_at) {
            row["at"] = {r.at.x, r.at.y, r.at.z};
        }
        if (r.has_health) {
            row["health"] = r.health;
        }
        respawns.push_back(std::move(row));
    }

    return {{"session_active", liveSession()},
            {"clock_s", runtimeClockSeconds()},
            {"total_shots", s.total_shots},
            {"total_hits", s.total_hits},
            {"total_respawns", s.total_respawns},
            {"weapons", std::move(weapons)},
            {"dead", std::move(dead)},
            {"respawns", std::move(respawns)}};
}

bool combatFireNow(SceneData &scene, const std::string &npc, nlohmann::json &report,
                   std::string &error) {
    if (!liveSession()) {
        error = "combat_requires_playtest";
        return false;
    }
    const EntityRecord *rec = components().find(npc);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + npc;
        return false;
    }
    if (rec->health.enabled && rec->health.dead) {
        error = "npc_is_dead: " + npc;
        return false;
    }
    if (rec->npc_agent.weapon.is_null()) {
        error = "npc_has_no_weapon: " + npc;
        return false;
    }

    Vec3 npc_feet(0.0f);
    float npc_yaw = 0.0f;
    if (!npcWorldPose(scene, npc, npc_feet, npc_yaw)) {
        error = "npc_pose_not_found: " + npc;
        return false;
    }

    const std::string target_id = rec->npc_agent.target_entity.empty()
                                      ? std::string("player")
                                      : rec->npc_agent.target_entity;
    const WeaponParams wp = readWeaponParams(rec->npc_agent.weapon);
    const TargetShape target = resolveTargetShape(scene, target_id, wp.target_height);
    if (!target.valid) {
        error = "combat_target_not_found: " + target_id;
        return false;
    }

    const Vec3 socket = resolveLiveMuzzlePoint(scene, rec, wp, npc_feet, npc_yaw);
    if (!clearActionPath(scene, npc, target_id, npc_feet, socket, target.aim_point)) {
        error = "combat_path_blocked: " + npc;
        return false;
    }
    if (components().hasTag(npc, "npc_cadence:varied") && !spendAction(npc, wp, error)) {
        return false;
    }
    return fireWeaponShot(scene, npc, wp, npc_feet, npc_yaw, target_id, target, true, report);
}

void combatReset(const unsigned *seed) {
    CombatState &s = state();
    s.weapons.clear();
    s.respawns.clear();
    s.total_shots = 0;
    s.total_hits = 0;
    s.total_respawns = 0;
    s.rng.seed(seed ? static_cast<std::mt19937::result_type>(*seed) : kDefaultSeed);
}

void registerCombatGameModule(ModuleRegistry &registry) {
    std::string error;
    for (const char *type : {"npc.fired", "npc.hit", "npc.bullet_whiz", "entity.damaged",
                             "entity.died", "entity.respawned"}) {
        if (!registry.hasEventType(type) &&
            !registry.registerEventType(type, kModule, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    ActionSpec respawn_spec;
    respawn_spec.type = "entity.respawn";
    respawn_spec.module = kModule;
    respawn_spec.validate = validateRespawn;
    respawn_spec.execute = executeRespawnAction;
    if (!registry.registerAction(std::move(respawn_spec), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }

    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Combat";
    hooks.description =
        "NPC weapon aiming, spread raycasts against Jolt world and targets, and entity respawn.";
    hooks.optional = false;
    hooks.live_tick = [](SceneData &scene, float dt) { tick(scene, dt); };
    hooks.before_project_open = [] { combatReset(); };
    hooks.design_reset = [](bool) { combatReset(); };
    hooks.playtest_start = [](SceneData &) { combatReset(); };
    hooks.playtest_stop = [](SceneData &) { combatReset(); };
    hooks.playtest_status = [](SceneData &) { return combatStatus(); };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
