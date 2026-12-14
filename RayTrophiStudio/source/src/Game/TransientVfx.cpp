#include "Game/TransientVfx.h"
#include "Core/SkinnedImpactPoint.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameEvents.h"
#include "Game/GameRuntime.h"
#include "globals.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>

namespace Game::TransientVfx {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr std::array<const char*, 6> kinds{
    "fire", "smoke", "explosion", "steam", "dust", "flash"};
constexpr std::size_t limit = 12;
std::mutex guard;
// Keep scene references on the simulation side. Render snapshots only copy Instance.
struct LiveInstance : Instance {
    std::weak_ptr<TriangleMesh> mesh;
    std::weak_ptr<DNA::GeometryDetail> geometry;
    std::array<uint32_t, 3> vertices{};
    Vec2 weights{0.f, 0.f};
    Vec3 offset{0.f, 0.f, 0.f};
    std::string attached;

    explicit LiveInstance(const Instance& base) : Instance(base) {}

    bool follow(const SceneData& scene) {
        const auto target = mesh.lock();
        const auto data = geometry.lock();
        if (!target || !data || target->geometry != data || !target->transform ||
            target->nodeName != attached || !data->get_positions() ||
            data->get_core_attribute_count(DNA::Attr::P) != data->get_vertex_count() ||
            *std::max_element(vertices.begin(), vertices.end()) >= data->get_vertex_count()) {
            return false;
        }
        Matrix4x4 world;
        std::string error;
        float scale = 1.f;
        if (!SkinnedImpact::impactFrame(scene, *target, world, scale, error)) {
            return false;
        }
        const auto* p = data->get_positions();
        const Vec3 a = p[vertices[0]];
        const Vec3 local = a + (p[vertices[1]] - a) * weights.u +
                           (p[vertices[2]] - a) * weights.v;
        const Vec3 point = world.transform_point(local) + offset;
        if (!std::isfinite(point.length_squared())) {
            return false;
        }
        center = {point.x, point.y, point.z};
        return true;
    }
};
std::vector<LiveInstance> instances;
std::atomic<bool> awake{false};
std::atomic<uint64_t> gpuBytes{0};
std::string gpuIssue;
uint32_t drawnLights = 0;
uint32_t drawnParticles = 0;
uint32_t peakSteps = 0;
Clock::time_point previewTime;
constexpr auto never = (Clock::duration::max)().count();
std::atomic<Clock::rep> drawAt{never};

// Game time advances only on a live tick. Previews can wake an idle viewport.
void updateWakeTime() {
    auto next = never;
    for (const auto& instance : instances) {
        if (instance.age >= 0.f) {
            next = (Clock::duration::min)().count();
            break;
        }
        if (instance.preview) {
            const auto wait = std::chrono::duration<float>(-instance.age);
            const auto due = previewTime + std::chrono::ceil<Clock::duration>(wait);
            next = (std::min)(next, due.time_since_epoch().count());
        }
    }
    drawAt.store(next);
    awake.store(!instances.empty());
}

bool liveSession() {
#ifdef RT_PLAYER
    return true;
#else
    return playtestActive();
#endif
}

bool validate(Json& a, std::string& error) {
    if (!a.is_object() || !jsonOnlyKeys(a, {"type", "kind", "position", "offset", "wind",
            "radius", "duration_s", "delay_s", "seed", "light_gain", "particles",
            "quality", "physics_response", "min_impact"}, error)) {
        error = "vfx_invalid_fields";
        return false;
    }
    if (!a.contains("type") || a["type"] != "vfx.spawn" || !a.contains("kind") ||
        !a["kind"].is_string() ||
        std::find(kinds.begin(), kinds.end(), a["kind"].get<std::string>()) == kinds.end()) {
        error = "vfx_invalid_kind";
        return false;
    }
    if ((a.contains("position") && a["position"] != "$position" &&
         !jsonVector(a["position"], 3, -1.e6, 1.e6)) ||
        (a.contains("offset") && !jsonVector(a["offset"], 3, -1000., 1000.)) ||
        (a.contains("wind") && !jsonVector(a["wind"], 3, -100., 100.))) {
        error = "vfx_invalid_vector";
        return false;
    }
    if ((a.contains("quality") && a["quality"] != "auto" && a["quality"] != "low" &&
         a["quality"] != "high") ||
        (a.contains("physics_response") && !a["physics_response"].is_boolean())) {
        error = "vfx_invalid_options";
        return false;
    }
    if ((a.contains("radius") && !jsonScalar(a["radius"], .05, 50.)) ||
        (a.contains("light_gain") && !jsonScalar(a["light_gain"], 0., 4.)) ||
        (a.contains("min_impact") && !jsonScalar(a["min_impact"], 0., 100000.)) ||
        (a.contains("particles") && (!a["particles"].is_number_integer() ||
                                     !jsonScalar(a["particles"], 0., 96.))) ||
        (a.contains("duration_s") && !jsonScalar(a["duration_s"], .05, 60.)) ||
        (a.contains("delay_s") && !jsonScalar(a["delay_s"], 0., 30.)) ||
        (a.contains("seed") && (!a["seed"].is_number_integer() ||
                               !jsonScalar(a["seed"], 0., 16777215.)))) {
        error = "vfx_invalid_range";
        return false;
    }
    return true;
}

void advance(float dt, bool previews) {
    for (auto& instance : instances) {
        if (instance.preview == previews) {
            instance.age += dt;
        }
    }
    instances.erase(std::remove_if(instances.begin(), instances.end(), [](const Instance& i) {
        return i.age >= i.duration;
    }), instances.end());
    updateWakeTime();
}

void refreshPreview() {
    const auto now = Clock::now();
    const auto elapsed = now - previewTime;
    previewTime = now;
    if (!instances.empty()) {
        advance(std::chrono::duration<float>(elapsed).count(), true);
    }
}

bool spawn(const Json& a, const Event& event, bool isPreview, std::string& error,
           const SceneData* scene = nullptr) {
    const auto kind = a.at("kind").get<std::string>();
    LiveInstance i(defaults(kind));
    i.lightGain = a.value("light_gain", i.lightGain);
    i.particles = a.value("particles", i.particles);
    i.quality = a.value("quality", i.quality);
    i.physicsResponse = a.value("physics_response", false);
    i.minImpact = a.value("min_impact", 0.f);
    i.preview = isPreview;
    i.seed = a.value("seed", 1u);
    i.radius = a.value("radius", i.radius);
    i.duration = a.value("duration_s", i.duration);
    i.age = -a.value("delay_s", 0.f);
    for (int k = 0; k < 3; ++k) {
        i.center[k] = a.contains("position") && a["position"].is_array()
            ? a["position"][k].get<float>() : event.position[k];
        if (a.contains("offset")) {
            i.center[k] += a["offset"][k].get<float>();
        }
        if (!std::isfinite(i.center[k])) {
            error = "vfx_invalid_position";
            return false;
        }
        if (a.contains("wind")) {
            i.wind[k] = a["wind"][k].get<float>();
        }
    }
    if (scene && !isPreview && event.type == "character.hit" && !event.target.empty() &&
        (!a.contains("position") || a["position"] == "$position")) {
        const Vec3 point(event.position[0], event.position[1], event.position[2]);
        const Vec3 normal(event.normal[0], event.normal[1], event.normal[2]);
        SkinnedImpact::ImpactProjection hit;
        if (auto mesh = SkinnedImpact::locate(*scene, event.target, point, normal, .9f, hit)) {
            i.mesh = mesh;
            i.geometry = mesh->geometry;
            i.attached = event.target;
            i.vertices = hit.vertices;
            i.weights = hit.weights;
            i.offset = Vec3(i.center[0], i.center[1], i.center[2]) - point;
            if (!i.follow(*scene)) {
                error = "vfx_invalid_attachment";
                return false;
            }
        }
    }
    if (kind == "flash") {
        // This procedural volume uses the wind vector as its local axis.
        Vec3 axis(event.normal[0], event.normal[1], event.normal[2]);
        if (!(axis.length_squared() > 1.e-6f)) {
            axis = Vec3(i.wind[0], i.wind[1], i.wind[2]);
        }
        axis = axis.length_squared() > 1.e-6f ? axis.normalize() : Vec3(0.f, 0.f, -1.f);
        i.wind = {axis.x, axis.y, axis.z};
        if (!isPreview) {
            static std::atomic<uint32_t> sequence{0};
            i.seed ^= (++sequence * 2654435761u) & 0xffffffu;
        }
    }
    const bool fracture = event.type == "fracture.broken";
    if (kind != "flash" && i.physicsResponse && (fracture || event.type == "physics.impact")) {
        if (!std::isfinite(event.value) || event.value < i.minImpact) {
            return true;
        }
        // Break speed (m/s) and contact impulse (N s) have different scales.
        const float ratio = event.value / (fracture ? 4.f : 12.f);
        const float scale = std::clamp(std::sqrt(ratio), .45f, 2.f);
        i.radius = std::clamp(i.radius * scale, .05f, 50.f);
        i.particles = (std::min)(96u, static_cast<uint32_t>(i.particles * scale + .5f));
        for (int k = 0; k < 3; ++k) {
            if (std::isfinite(event.normal[k])) {
                const float n = std::clamp(event.normal[k], -1.f, 1.f);
                i.wind[k] = std::clamp(i.wind[k] + n * scale * .6f, -100.f, 100.f);
            }
        }
        // The dust sheet is near the lower edge of its local volume.
        if (kind == "dust" && (!a.contains("position") || a["position"] == "$position")) {
            i.center[1] += .72f * i.radius;
        }
    }
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    if (instances.size() >= limit) {
        // During rapid fire let contact effects replace a short low-quality flash
        // or wisp. Do not evict another attachment, a preview or a long plume.
        auto replace = instances.end();
        if (!isPreview && (event.type == "character.hit" || event.type == "npc.hit")) {
            replace = std::find_if(instances.begin(), instances.end(), [](const LiveInstance& fx) {
                return !fx.preview && fx.attached.empty() && fx.quality == "low" &&
                       fx.duration < .5f;
            });
        }
        if (replace == instances.end()) {
            error = "vfx_instance_limit";
            return false;
        }
        instances.erase(replace);
    }
    if (instances.empty()) {
        gpuIssue.clear();
    }
    instances.push_back(i);
    updateWakeTime();
    return true;
}
} // namespace

Instance defaults(const std::string& kind) {
    Instance i;
    i.kind = static_cast<uint32_t>(std::find(kinds.begin(), kinds.end(), kind) - kinds.begin());
    if (kind == "flash") {
        i.radius = .24f;
        i.duration = .075f;
    } else if (kind == "explosion") {
        i.lightGain = 1.f;
        i.particles = 64;
    } else if (kind == "fire") {
        i.lightGain = .65f;
        i.particles = 24;
    } else if (kind == "dust") {
        i.particles = 28;
    }
    return i;
}

void reportFracture(const std::string& group, const std::array<float, 3>& point,
                    const std::array<float, 3>& normal, float speed) {
    if (!liveSession()) {
        return;
    }
    Event event;
    event.type = "fracture.broken";
    event.target = group;
    event.value = speed;
    std::copy(point.begin(), point.end(), event.position);
    std::copy(normal.begin(), normal.end(), event.normal);
    postEvent(std::move(event));
}

bool validateAction(Json& action, std::string& error) {
    return validate(action, error);
}

void registerAction(ModuleRegistry& registry) {
    ActionSpec spec;
    spec.type = "vfx.spawn";
    spec.module = "game.effects";
    spec.validate = validate;
    spec.execute = [](ActionContext& context, std::string& error) {
        return spawn(context.command.action, context.command.event, !liveSession(), error,
                     &context.scene);
    };
    std::string error;
    if (!registry.registerAction(std::move(spec), error)) {
        SCENE_LOG_ERROR("[VFX] " + error);
    }
}

bool preview(const Json& config, std::string& error) {
    Json action = config.at("action");
    if (!validate(action, error)) {
        return false;
    }
    Event event;
    if (action["kind"] == "flash" && action.contains("wind")) {
        event.normal[1] = 0.f;
    }
    if (config.contains("event")) {
        const auto& e = config.at("event");
        if (!e.is_object() || !jsonOnlyKeys(e, {"type", "position", "normal", "value"}, error) ||
            !e.contains("type") || (e["type"] != "physics.impact" && e["type"] != "fracture.broken") ||
            !e.contains("value") || !jsonScalar(e["value"], 0., 100000.) ||
            (e.contains("position") && !jsonVector(e["position"], 3, -1.e6, 1.e6)) ||
            (e.contains("normal") && !jsonVector(e["normal"], 3, -1., 1.))) {
            error = "vfx_invalid_preview_event";
            return false;
        }
        event.type = e["type"].get<std::string>();
        event.value = e["value"].get<float>();
        for (int k = 0; k < 3; ++k) {
            if (e.contains("position")) {
                event.position[k] = e["position"][k].get<float>();
            }
            if (e.contains("normal")) {
                event.normal[k] = e["normal"][k].get<float>();
            }
        }
    }
    return spawn(action, event, true, error);
}

void stop(bool previewsOnly) {
    std::lock_guard<std::mutex> lock(guard);
    instances.erase(std::remove_if(instances.begin(), instances.end(), [=](const Instance& i) {
        return !previewsOnly || i.preview;
    }), instances.end());
    updateWakeTime();
}

void tick(const SceneData& scene, float dt) {
    if (awake.load() && dt > 0.f && std::isfinite(dt)) {
        std::lock_guard<std::mutex> lock(guard);
        for (auto& instance : instances) {
            if (!instance.attached.empty() && !instance.follow(scene)) {
                instance.age = instance.duration;
            }
        }
        advance(dt, false);
    }
}

bool pending() {
    const auto due = drawAt.load();
    return gpuBytes.load() != 0 || (due != never && Clock::now().time_since_epoch().count() >= due);
}

std::vector<Instance> visible() {
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    std::vector<Instance> result;
    for (const auto& i : instances) {
        if (i.age >= 0.f) {
            result.push_back(i);
        }
    }
    return result;
}

void reportGpu(uint64_t bytes, const char* issue) {
    std::lock_guard<std::mutex> lock(guard);
    gpuBytes.store(bytes);
    drawnLights = drawnParticles = peakSteps = 0;
    gpuIssue = issue;
}

void reportDraw(uint32_t lights, uint32_t particles, uint32_t steps) {
    std::lock_guard<std::mutex> lock(guard);
    drawnLights = lights;
    drawnParticles = particles;
    peakSteps = steps;
}

Json status() {
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    Json active = Json::array();
    for (const auto& i : instances) {
        active.push_back({{"kind", kinds[i.kind]}, {"age_s", i.age}, {"duration_s", i.duration},
                          {"attached_to", i.attached},
                          {"position", i.center}, {"radius", i.radius}, {"preview", i.preview},
                          {"light_gain", i.lightGain}, {"particles", i.particles},
                          {"quality", i.quality}, {"physics_response", i.physicsResponse},
                          {"min_impact", i.minImpact}, {"wind", i.wind}});
    }
    return {{"active", active}, {"capacity", limit}, {"gpu_bytes", gpuBytes.load()},
            {"draw_lights", drawnLights}, {"draw_particles", drawnParticles},
            {"peak_steps", peakSteps},
            {"issue", gpuIssue}};
}
} // namespace Game::TransientVfx
