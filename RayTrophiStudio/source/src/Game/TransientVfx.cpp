#include "Game/TransientVfx.h"
#include "Atmosphere/NightSky.h"
#include "VfxPlayback.h"
#include "VfxCurves.h"
#include "VfxActorPlayback.h"
#include "Matrix4x4.h"
#ifndef __ANDROID__
#include "VfxStreamReader.inl"
#endif
#include "Game/TransientVfxPose.h"
#include "Api/RtApiWorld.h"
#include "BreathingProfile.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "Core/PlayerCharacterController.h"
#include "Core/SkinnedImpactPoint.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameEvents.h"
#include "Game/GameRuntime.h"
#include "globals.h"
#include "VfxProjectile.h"
#include "VfxLaunch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>

namespace Game::TransientVfx {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr std::array<const char*, 10> kinds{
    "fire", "smoke", "explosion", "steam", "dust", "flash", "liquid", "dem", "portal",
    "plasma"};
constexpr std::size_t sharedLimit = 12;
#ifdef __ANDROID__
constexpr std::size_t fractureReserve = 0;
#else
// Room for one layered break even while the ordinary effects pool is full.
constexpr std::size_t fractureReserve = 4;
#endif
constexpr std::size_t limit = sharedLimit + fractureReserve;
uint64_t rejected = 0;
uint64_t replaced = 0;
std::mutex guard;
// Keep scene references on the simulation side. Render snapshots only copy Instance.
struct LiveInstance : Instance {
    VfxProjectile projectile;
    int layer = -1;
    bool frozen = false;
    float endScale = 1.f;
    float endEmission = -1.f;
    Curves::Style style;
    bool followSun = false;
    bool automaticLight = false;
    std::weak_ptr<TriangleMesh> mesh;
    std::weak_ptr<DNA::GeometryDetail> geometry;
    std::array<uint32_t, 3> vertices{};
    Vec2 weights{0.f, 0.f};
    Vec3 offset{0.f, 0.f, 0.f};
    Vec3 posedPoint{0.f};
    bool hasPose = false;
    std::string attached;
    bool breath = false;
    bool fractureEffect = false;
    Vec3 launch{0.f};
    Vec3 drift{0.f};
    Vec3 feet{0.f};
    float spread = 0.f;

    explicit LiveInstance(const Instance& base) : Instance(base) {}

    void advectBreath(float dt) {
        // Integrate the short jet analytically. Once released, the cloud is
        // independent of camera motion and tends towards the local air velocity.
        const float start = (std::max)(0.f, age);
        const float end = (std::max)(0.f, age + dt);
        const float jet = .19f * (std::exp(-start / .19f) - std::exp(-end / .19f));
        const Vec3 ambient = atmosphere::ambientWindMps();
        const float speed = ambient.length();
        const Vec3 air = std::isfinite(speed) ? ambient / (1.f + speed * .18f) : Vec3(0.f);
        const Vec3 flow = air + Vec3(wind[0], wind[1], wind[2]);
        const float entrain = .36f * (std::exp(-start / .36f) - std::exp(-end / .36f));
        Vec3 delta = launch * jet + flow * (end - start - entrain);
        if (!preview && AppRuntime::characterController().ready()) {
            const auto& controller = AppRuntime::characterController();
            const Vec3 step = controller.position() - feet;
            feet = controller.position();
            if (step.length_squared() < 1.f && end > start) {
                delta += step * std::exp(-start / .17f);
            }
        }
        const Vec3 p = Vec3(center[0], center[1], center[2]) + delta;
        center = {p.x, p.y, p.z};
        drift = flow;
        radius = spread * (.18f + .82f * std::sqrt((std::min)(1.f, end / duration)));
    }

    bool follow(const SceneData& scene, const std::vector<Matrix4x4>* palette = nullptr) {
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
        // Raster skinning leaves P unchanged. Evaluate just the supporting triangle
        // from bind space, then retain the result across simulation-only ticks.
        if (palette || !hasPose) {
            const auto* bind = data->get_positions_orig();
            const auto vertex = [&](uint32_t index) -> Vec3 {
                if (!palette || !bind || index >= data->get_positions_orig_count() ||
                    index >= data->skin_weights.size()) {
                    return data->get_positions()[index];
                }
                Vec3 result(0.f);
                float total = 0.f;
                for (const auto& [bone, weight] : data->skin_weights[index]) {
                    if (bone >= 0 && static_cast<size_t>(bone) < palette->size() &&
                        weight > 1.e-7f) {
                        result += (*palette)[bone].transform_point(bind[index]) * weight;
                        total += weight;
                    }
                }
                return total > 1.e-5f ? result * (1.f / total) : data->get_positions()[index];
            };
            const Vec3 a = vertex(vertices[0]);
            posedPoint = a + (vertex(vertices[1]) - a) * weights.u +
                         (vertex(vertices[2]) - a) * weights.v;
            hasPose = palette != nullptr;
        }
        const Vec3 point = world.transform_point(posedPoint) + offset;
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
std::atomic<bool> gpuCached{false};
std::string gpuIssue;
std::string cacheIssue;
Json assetStats = Json::object();
PlaybackStats playbackStats;
std::string cacheFormat;
uint32_t cacheVariants = 0;
uint32_t drawnEmbers = 0;
uint32_t heatDraws = 0;
uint32_t bloomLevels = 0;
uint32_t cachedDraws = 0;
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

bool validateSingle(Json& a, std::string& error) {
    if (!a.is_object() || !jsonOnlyKeys(a, {"type", "kind", "position", "offset", "wind",
            "radius", "duration_s", "delay_s", "seed", "light_gain", "particles",
            "quality", "physics_response", "min_impact", "playback", "light_direction",
            "embers", "heat_distortion", "flame_spread", "soot", "cache_asset",
            "emission", "bloom", "velocity", "impact_radius"}, error)) {
        error = "vfx_invalid_fields";
        return false;
    }
    if (!a.contains("type") || a["type"] != "vfx.spawn" || !a.contains("kind") ||
        !a["kind"].is_string() ||
        std::find(kinds.begin(), kinds.end(), a["kind"].get<std::string>()) == kinds.end()) {
        error = "vfx_invalid_kind";
        return false;
    }
    const bool portal = a["kind"] == "portal";
    const bool plasma = a["kind"] == "plasma";
    if (plasma) {
        if (!a.contains("velocity") || !jsonVector(a["velocity"], 3, -100., 100.)) {
            error = "vfx_invalid_velocity";
            return false;
        }
        const auto v = a["velocity"].get<std::array<float, 3>>();
        if (std::hypot(v[0], v[1], v[2]) < .001f) {
            error = "vfx_invalid_velocity";
            return false;
        }
        if (a.contains("impact_radius") && !jsonScalar(a["impact_radius"], .1, 8.)) {
            error = "vfx_invalid_impact_radius";
            return false;
        }
    } else if (a.contains("velocity") || a.contains("impact_radius")) {
        error = "vfx_invalid_fields";
        return false;
    }
    if (a.contains("bloom") && !jsonScalar(a["bloom"], 0., 2.)) {
        error = "vfx_invalid_bloom";
        return false;
    }
    const bool energy = portal || plasma;
    if ((a.contains("emission") && (!energy || !jsonScalar(a["emission"], 0., 8.))) ||
        (energy && (a.contains("wind") || a.contains("particles") ||
                    a.contains("min_impact") || (a.contains("physics_response") &&
                                               a["physics_response"] != false)))) {
        error = "vfx_invalid_material";
        return false;
    }
    const bool hot = a["kind"] == "explosion" || a["kind"] == "fire";
    if (a.contains("embers") && (!hot || !a["embers"].is_number_integer() ||
                                 !jsonScalar(a["embers"], 0., 64.))) {
        error = "vfx_invalid_embers";
        return false;
    }
    if (a.contains("heat_distortion") &&
        (!hot || !jsonScalar(a["heat_distortion"], 0., 1.))) {
        error = "vfx_invalid_heat_distortion";
        return false;
    }
    if (a.contains("flame_spread") &&
        (a["kind"] != "fire" || !jsonScalar(a["flame_spread"], 0., 1.))) {
        error = "vfx_invalid_flame_spread";
        return false;
    }
    if (a.contains("soot") && (a["kind"] != "smoke" || !jsonScalar(a["soot"], 0., 1.))) {
        error = "vfx_invalid_soot";
        return false;
    }
    const bool cacheable = hot || a["kind"] == "smoke" || a["kind"] == "steam";
    const bool points = a["kind"] == "liquid" || a["kind"] == "dem";
    if (a.contains("cache_asset")) {
        if ((!cacheable && !points) || !a["cache_asset"].is_string() ||
            !validAssetPath(a["cache_asset"].get_ref<const std::string&>()) ||
            (a.contains("playback") && a["playback"] != "cache" &&
             (points || a["playback"] != "hybrid"))) {
            error = "vfx_invalid_cache_asset";
            return false;
        }
    } else if (points) {
        error = "vfx_particle_asset_required";
        return false;
    }
    if (a.contains("playback") && a["playback"] != "volume" &&
        ((!cacheable && !points) ||
         (a["playback"] != "cache" && a["playback"] != "hybrid"))) {
        error = "vfx_invalid_playback";
        return false;
    }
    if (a.contains("light_direction")) {
        const auto& dir = a["light_direction"];
        if ((!cacheable && a["kind"] != "dem") || (dir != "sun" &&
            (!jsonVector(dir, 3, -1.e6, 1.e6) ||
             std::hypot(dir[0].get<double>(), dir[1].get<double>(), dir[2].get<double>()) < 1.e-6))) {
            error = "vfx_invalid_light_direction";
            return false;
        }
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

void advance(float dt, bool previews, const SceneData* scene = nullptr) {
    for (auto& instance : instances) {
        if (instance.preview == previews && !instance.frozen) {
            if (instance.breath) {
                instance.advectBreath(dt);
            }
            const float previous = instance.age;
            instance.age += dt;
            if (instance.kind == 11u) {
                instance.projectile.step(instance, previous, scene);
            }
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

std::array<float, 3> skyDirection(bool automatic = false) {
    rtapi::WorldState sky;
    if (!rtapi::getWorld(sky) || sky.mode != "nishita") {
        if (automatic) {
            return {};
        }
        return {0.f, .8f, .6f};
    }
    constexpr float radians = 3.14159265f / 180.f;
    const float elevation = sky.sun_elevation * radians;
    const float azimuth = sky.sun_azimuth * radians;
    const Vec3 toSun(std::cos(elevation) * std::sin(azimuth), std::sin(elevation),
                     std::cos(elevation) * std::cos(azimuth));
    const atmosphere::NightState night = atmosphere::evaluateNight(
        atmosphere::publishedNight(), toSun);
    if (night.enabled) {
        if (night.active == atmosphere::CelestialLight::None ||
            night.light_strength <= 0.f) {
            return {};
        }
        return {night.light_direction.x, night.light_direction.y, night.light_direction.z};
    }
    if (sky.sun_intensity <= 0.f) {
        if (automatic) {
            return {};
        }
        return {0.f, .8f, .6f};
    }
    return {toSun.x, toSun.y, toSun.z};
}

bool spawn(const Json& a, const Event& event, bool isPreview, std::string& error,
           const SceneData* scene = nullptr, std::vector<LiveInstance>* batch = nullptr) {
    const auto kind = a.at("kind").get<std::string>();
    LiveInstance i(defaults(kind));
    i.lightGain = a.value("light_gain", i.lightGain);
    i.particles = a.value("particles", i.particles);
    i.quality = a.value("quality", i.quality);
    i.bloom = a.value("bloom", i.bloom);
    i.emission = a.value("emission", i.emission);
    i.playback = a.value("playback", i.playback);
    if (a.contains("cache_asset")) {
        i.assetPath = a.at("cache_asset").get<std::string>();
        i.playback = a.value("playback", std::string("cache"));
        if (auto issue = openAsset(i.assetPath, i.asset)) {
            i.assetIssue = issue;
        } else if (i.asset->kind != i.kind) {
            i.assetIssue = "vfx_asset_kind_mismatch";
            i.asset.reset();
        }
        if (!i.asset) {
            if (isPreview) {
                error = i.assetIssue;
                return false;
            }
            i.playback = "volume";
        } else {
            i.duration = i.asset->duration;
        }
    }
    i.heatDistortion = a.value("heat_distortion", 0.f);
    i.embers = a.value("embers", 0u);
    i.flameSpread = a.value("flame_spread", 0.f);
    i.soot = a.value("soot", 0.f);
    i.automaticLight = kind == "dem" && !a.contains("light_direction");
    i.followSun = a.contains("light_direction") && a["light_direction"] == "sun";
    if (i.followSun) {
        i.lightDirection = skyDirection();
    } else if (a.contains("light_direction")) {
        auto& d = i.lightDirection;
        d = a["light_direction"].get<std::array<float, 3>>();
        const float length = std::hypot(d[0], d[1], d[2]);
        for (float& component : d) {
            component /= length;
        }
    }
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
    if (kind == "plasma" && !i.projectile.prepare(i, a, scene)) {
        error = "vfx_collision_world_unavailable";
        return false;
    }
    if (kind == "plasma") {
        i.projectile.loadImpact();
    }
    if (kind != "plasma" && scene && !isPreview && !event.target.empty() &&
        (event.type == "character.hit" || event.type == "npc.ignited") &&
        (!a.contains("position") || a["position"] == "$position")) {
        const Vec3 point(event.position[0], event.position[1], event.position[2]);
        const Vec3 normal(event.normal[0], event.normal[1], event.normal[2]);
        SkinnedImpact::ImpactProjection hit;
        const bool ignition = event.type == "npc.ignited";
        const Vec3 anchor = ignition ? Vec3(i.center[0], i.center[1], i.center[2]) : point;
        if (auto mesh = SkinnedImpact::locate(*scene, event.target, anchor, normal, .9f, hit)) {
            i.mesh = mesh;
            i.geometry = mesh->geometry;
            i.attached = event.target;
            i.vertices = hit.vertices;
            i.weights = hit.weights;
            // The hot root lies below the volume centre. Offsets on ignition
            // choose different faces, never a world-space gap above the skin.
            i.offset = ignition ? Vec3(0.f, .58f * i.radius, 0.f)
                                : Vec3(i.center[0], i.center[1], i.center[2]) - point;
            if (!i.follow(*scene)) {
                error = "vfx_invalid_attachment";
                return false;
            }
        } else if (ignition) {
            error = "vfx_invalid_attachment";
            return false;
        }
    }
    if (kind == "steam" && event.type == "character.breath" &&
        (!a.contains("position") || a["position"] == "$position")) {
        const Vec3 direction(event.normal[0], event.normal[1], event.normal[2]);
        const float effort = std::clamp(event.value, 0.f, 1.f);
        const auto profile = Breath::effective();
        if (!isPreview && !profile.vapor) {
            return true;
        }
        const float depth = isPreview ? effort : profile.sample(effort, 0.f).depth;
        i.breath = true;
        if (direction.length_squared() < 1.e-6f) {
            error = "vfx_invalid_breath_direction";
            return false;
        }
        i.launch = direction.normalize() * (1.65f + .75f * depth);
        i.spread = i.radius * (1.55f + .45f * depth);
        i.seed += static_cast<uint32_t>(std::fmod(std::abs(event.time_s), 3600.) * 97.);
        if (!isPreview) {
            const auto& controller = AppRuntime::characterController();
            i.feet = controller.position();
            const auto& model = controller.config().first_person.view_model;
            if (controller.firstPerson() && !model.object.empty() && model.depth_scale < 1.f) {
                i.viewModelScale = model.depth_scale;
            }
        }
        i.advectBreath(0.f);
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
    i.fractureEffect = fracture && !isPreview;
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
    if (batch) {
        batch->push_back(std::move(i));
        return true;
    }
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    const auto reserved = (std::min)(fractureReserve, static_cast<std::size_t>(
        std::count_if(instances.begin(), instances.end(), [](const LiveInstance& fx) {
            return fx.fractureEffect;
        })));
    const auto capacity = i.fractureEffect ? limit : sharedLimit + reserved;
    if (instances.size() >= capacity) {
        // During rapid fire let contact effects replace a short low-quality flash
        // or wisp. Do not evict another attachment, a preview or a long plume.
        auto replace = instances.end();
        if (!isPreview && (fracture || event.type == "character.hit" ||
                           event.type == "npc.hit")) {
            replace = std::find_if(instances.begin(), instances.end(), [](const LiveInstance& fx) {
                return !fx.preview && !fx.fractureEffect && fx.attached.empty() &&
                       fx.quality == "low" && fx.duration < .5f;
            });
        }
        if (replace == instances.end()) {
            ++rejected;
            error = "vfx_instance_limit";
            return false;
        }
        instances.erase(replace);
        ++replaced;
    }
    if (instances.empty()) {
        gpuIssue.clear();
    }
    instances.push_back(i);
    updateWakeTime();
    return true;
}
#include "VfxLayers.inl"
} // namespace

#include "VfxActorPlayback.inl"

Instance defaults(const std::string& kind) {
    Instance i;
    i.kind = static_cast<uint32_t>(std::find(kinds.begin(), kinds.end(), kind) - kinds.begin());
    if (i.kind >= 6) {
        i.kind += 2; // 6 and 7 are reserved for the internal breath paths.
    }
    if (kind == "plasma") {
        i.radius = .24f;
        i.bloom = .4f;
        i.lightGain = .85f;
    } else if (kind == "portal") {
        i.radius = 2.f;
        i.duration = 4.f;
        i.bloom = .35f;
        i.lightGain = .55f;
    } else if (kind == "flash") {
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

bool assetCommand(const std::string& operation, const Json& config, Json& result,
                  std::string& error) {
    if (config.size() != 1 || !config.contains("cache_asset") ||
        !config["cache_asset"].is_string()) {
        error = "vfx_asset_path";
        return false;
    }
    const auto path = config.at("cache_asset").get<std::string>();
    std::shared_ptr<const Asset> clip;
    const bool reload = operation == "asset_reload";
    if (const auto issue = openAsset(path, clip, reload)) {
        error = issue;
        return false;
    }
    size_t updated = 0;
    if (reload) {
        std::lock_guard<std::mutex> lock(guard);
        for (auto& i : instances) {
            if (i.assetPath == path && i.kind == clip->kind) {
                i.asset = clip;
                i.assetIssue.clear();
                if (i.playback == "volume") {
                    i.playback = "cache";
                }
                ++updated;
            }
        }
    }
    result = clip->metadata;
    result["cache_asset"] = path;
    result["version"] = clip->stream ? 5 : 4;
    result["crc32"] = clip->crc;
    result["edge"] = clip->edge;
    result["frames"] = clip->frames;
    result["loop"] = clip->loop;
    result["bytes"] = clip->stream ? clip->packedBytes : clip->data.size();
    if (clip->stream) {
        result["decoded_bytes"] = uint64_t(clip->frames) * clip->edge * clip->edge * 8;
    }
    result["format"] = clip->format == 3 ? "surface" :
                       clip->format == 2 ? "points" : clip->format ? "bc7" : "rgba8";
    result["updated"] = updated;
    return true;
}

void registerAction(ModuleRegistry& registry) {
    ActionSpec spec;
    spec.type = "vfx.spawn";
    spec.module = "game.effects";
    spec.validate = validate;
    spec.execute = [](ActionContext& context, std::string& error) {
        if (context.command.action.at("kind") == "layers") {
            return playLayers(context.command.action, context.command.event, !liveSession(),
                              error, &context.scene);
        }
        return spawn(context.command.action, context.command.event, !liveSession(), error,
                     &context.scene);
    };
    std::string error;
    if (!registry.registerAction(std::move(spec), error)) {
        SCENE_LOG_ERROR("[VFX] " + error);
    }
}

// Stage the entire volley before publishing it on a single simulation tick.
bool launch(const SceneData& scene, const Json& config, std::string& error) {
    if (!liveSession()) {
        error = "vfx_live_session_required";
        return false;
    }
    if (config.size() != 1 || !config.contains("actions") || !config["actions"].is_array() ||
        config["actions"].empty() || config["actions"].size() > sharedLimit) {
        error = "vfx_invalid_volley";
        return false;
    }
    std::vector<LiveInstance> batch;
    for (auto action : config["actions"]) {
        if (!validate(action, error)) {
            return false;
        }
        if (action["kind"] != "plasma" || !action.contains("position") ||
            !action["position"].is_array()) {
            error = "vfx_invalid_volley";
            return false;
        }
        if (!spawn(action, Event{}, false, error, &scene, &batch)) {
            return false;
        }
    }
    return publishBatch(batch, false, error);
}

bool preview(const Json& config, std::string& error) {
    Json action = config.at("action");
    if (!validate(action, error)) {
        return false;
    }
    Event event;
    if (action["kind"] == "layers") {
        return playLayers(action, event, true, error, nullptr, &config);
    }
    if (config.contains("solo") || config.contains("time_s")) {
        error = "vfx_layer_preview_only";
        return false;
    }
    if (action["kind"] == "flash" && action.contains("wind")) {
        event.normal[1] = 0.f;
    }
    if (config.contains("event")) {
        const auto& e = config.at("event");
        if (!e.is_object() || !jsonOnlyKeys(e, {"type", "position", "normal", "value"}, error) ||
            !e.contains("type") || (e["type"] != "physics.impact" &&
                e["type"] != "fracture.broken" && e["type"] != "character.breath") ||
            !e.contains("value") || !jsonScalar(e["value"], 0., 100000.) ||
            (e.contains("position") && !jsonVector(e["position"], 3, -1.e6, 1.e6)) ||
            (e.contains("normal") && !jsonVector(e["normal"], 3, -1., 1.))) {
            error = "vfx_invalid_preview_event";
            return false;
        }
        event.type = e["type"].get<std::string>();
        event.value = e["value"].get<float>();
        if (event.type == "character.breath" &&
            (action["kind"] != "steam" || event.value > 1.f || !e.contains("normal") ||
             (action.contains("position") && action["position"] != "$position"))) {
            error = "vfx_invalid_breath_preview";
            return false;
        }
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

void syncAttachments(const SceneData& scene, const std::vector<Matrix4x4>& palette) {
    if (!awake.load() || palette.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(guard);
    for (auto& instance : instances) {
        if (!instance.attached.empty() && !instance.follow(scene, &palette)) {
            instance.age = instance.duration;
        }
    }
}

void tick(const SceneData& scene, float dt) {
    if ((awake.load() || actorsActive.load()) && dt > 0.f && std::isfinite(dt)) {
        std::lock_guard<std::mutex> lock(guard);
        if (simulationClock) {
            gameTime += dt;
        }
        std::array<float, 3> sun{};
        bool sampledSun = false;
        for (auto& instance : instances) {
            if (instance.followSun) {
                if (!sampledSun) {
                    sun = skyDirection();
                    sampledSun = true;
                }
                instance.lightDirection = sun;
            }
            if (!instance.attached.empty() && !instance.follow(scene)) {
                instance.age = instance.duration;
            }
        }
        advance(dt, false, &scene);
    }
}

bool pending() {
    const auto due = drawAt.load();
    return actorsActive.load() || (gpuBytes.load() != 0 && !gpuCached.load()) ||
           (due != never && Clock::now().time_since_epoch().count() >= due);
}

std::vector<Instance> visible() {
    uint32_t unused{};
    return visibleForRaster(unused);
}

std::vector<Instance> visibleForRaster(uint32_t& automaticMask) {
    static_assert(2 * limit <= 32);
    automaticMask = 0;
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    std::vector<Instance> result;
    std::array<float, 3> automaticSun{};
    for (const auto& i : instances) {
        if (i.age >= 0.f) {
            result.push_back(i);
            applyLayerStyle(i, result.back());
            if (i.automaticLight) {
                if (!automaticMask) {
                    automaticSun = skyDirection(true);
                }
                result.back().lightDirection = automaticSun;
                automaticMask |= 1u << (result.size() - 1);
            }
            if (i.breath) {
                // Internal raster variant only. The public effect remains steam.
                auto& draw = result.back();
                draw.kind = 6u;
                const float jet = std::exp(-i.age / .19f);
                const Vec3 axis = i.launch * jet + i.drift * (1.f - std::exp(-i.age / .36f));
                draw.wind = {axis.x, axis.y, axis.z};
            }
            if (i.kind == 2u && i.projectile.grains) {
                // A render companion shares the parent clock and consumes no gameplay slot.
                Instance debris;
                debris.kind = 9u;
                debris.center = i.center;
                debris.radius = 1.5f * i.radius;
                debris.duration = i.duration;
                debris.age = i.age;
                debris.seed = i.seed;
                debris.quality = i.quality;
                debris.preview = i.preview;
                debris.asset = i.projectile.grains;
                debris.assetPath = debris.asset->path;
                debris.playback = "cache";
                if (!automaticMask) {
                    automaticSun = skyDirection(true);
                }
                debris.lightDirection = automaticSun;
                automaticMask |= 1u << result.size();
                result.push_back(std::move(debris));
            }
        }
    }
    return result;
}

void reportGpu(uint64_t bytes, const char* issue, bool cached) {
    std::lock_guard<std::mutex> lock(guard);
    gpuBytes.store(bytes);
    gpuCached.store(cached);
    drawnLights = drawnParticles = peakSteps = cachedDraws = 0;
    drawnEmbers = heatDraws = bloomLevels = 0;
    assetStats["draws"] = 0u;
    playbackStats = {};
    assetStats.erase("stream");
    if (!bytes) {
        assetStats = Json::object();
        cacheVariants = 0;
        cacheIssue.clear();
        cacheFormat.clear();
    }
    gpuIssue = issue;
}

void reportPlayback(size_t resident, uint64_t bytes, uint32_t draws,
                    const std::string& issue, const PlaybackStats& stats) {
    std::lock_guard<std::mutex> lock(guard);
    assetStats = {{"resident", resident}, {"bytes", bytes}, {"draws", draws}, {"issue", issue}};
    playbackStats = stats;
}

void reportAssets(size_t resident, uint64_t bytes, uint32_t draws, const std::string& issue) {
    reportPlayback(resident, bytes, draws, issue, {});
}

void reportCache(uint32_t variants, const char* issue, const char* format) {
    std::lock_guard<std::mutex> lock(guard);
    cacheVariants = variants;
    cacheIssue = issue;
    cacheFormat = format;
}

void reportDraw(uint32_t lights, uint32_t particles, uint32_t steps, uint32_t cacheDraws,
                uint32_t embers, uint32_t distortions, uint32_t levels) {
    std::lock_guard<std::mutex> lock(guard);
    drawnLights = lights;
    drawnParticles = particles;
    peakSteps = steps;
    cachedDraws = cacheDraws;
    drawnEmbers = embers;
    heatDraws = distortions;
    bloomLevels = levels;
}

Json status() {
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    const auto& s = playbackStats;
    if (s.requests) {
        assetStats["stream"] = {
            {"requests", s.requests}, {"unique", s.unique}, {"hits", s.hits},
            {"uploads", s.uploads}, {"ready", s.ready}, {"layers", s.layers},
            {"workers", s.workers}, {"upload_bytes", s.bytes}, {"mapped_bytes", s.mappedBytes},
            {"wait_ms", s.waitMs}, {"read_ms", s.readMs}, {"decode_ms", s.decodeMs}
        };
    }
    Json active = Json::array();
    for (const auto& i : instances) {
        active.push_back({{"kind", kinds[i.kind >= 8 ? i.kind - 2 : i.kind]},
                          {"age_s", i.age}, {"duration_s", i.duration},
                          {"cache_asset", i.assetPath}, {"asset_issue", i.assetIssue},
                          {"asset_crc32", i.asset ? i.asset->crc : 0u},
                          {"attached_to", i.attached},
                          {"position", i.center}, {"radius", i.radius}, {"preview", i.preview},
                          {"bloom", i.bloom}, {"emission", i.emission},
                          {"light_gain", i.lightGain}, {"particles", i.particles},
                          {"quality", i.quality}, {"physics_response", i.physicsResponse},
                          {"playback", i.playback}, {"light_direction", i.lightDirection},
                          {"follow_sun", i.followSun},
                          {"embers", i.embers}, {"heat_distortion", i.heatDistortion},
                          {"flame_spread", i.flameSpread}, {"soot", i.soot}, {"seed", i.seed},
                          {"min_impact", i.minImpact}, {"wind", i.wind}});
        if (i.layer >= 0) {
            auto& row = active.back();
            row["layer_index"] = i.layer;
            row["frozen"] = i.frozen;
            row["visible"] = i.age >= 0.f;
            Instance draw = i;
            applyLayerStyle(i, draw, &row);
            row["draw_bloom"] = draw.bloom;
            row["draw_radius"] = draw.radius;
            row["draw_emission"] = draw.emission;
        }
        if (i.projectile.velocity.length_squared() > 0.f) {
            const auto& shot = i.projectile;
            const auto& v = shot.velocity;
            const auto& n = shot.normal;
            auto& row = active.back();
            row["velocity"] = {v.x, v.y, v.z};
            row["impact_radius"] = shot.impactRadius;
            row["gas_issue"] = shot.gasIssue;
            row["dem_issue"] = shot.grainIssue;
            row["dem_crc32"] = shot.grains ? shot.grains->crc : 0u;
            row["collision_query"] = shot.sceneRay ? "scene_ray" : "sphere_cast";
            row["phase"] = i.kind == 11u ? "flight" : "impact";
            if (i.kind == 2u) {
                row["impact_normal"] = {n.x, n.y, n.z};
                row["flight_s"] = shot.hitTime;
            }
        }
        if (i.kind == 9u) {
            active.back()["automatic_light"] = i.automaticLight;
        }
        if (i.breath) {
            active.back()["breath_drift_mps"] = {i.drift.x, i.drift.y, i.drift.z};
        }
    }
    return {{"active", active}, {"capacity", limit}, {"gpu_bytes", gpuBytes.load()},
            {"shared_capacity", sharedLimit}, {"fracture_reserve", fractureReserve},
            {"rejected_total", rejected}, {"replaced_total", replaced},
            {"gpu_cached", gpuCached.load()},
            {"cache_ready", cacheVariants > 0}, {"cache_draws", cachedDraws},
            {"cache_variants", cacheVariants}, {"draw_embers", drawnEmbers},
            {"heat_draws", heatDraws}, {"bloom_levels", bloomLevels},
            {"cache_issue", cacheIssue}, {"assets", assetStats},
            {"cache_format", cacheFormat},
            {"draw_lights", drawnLights}, {"draw_particles", drawnParticles},
            {"peak_steps", peakSteps},
            {"issue", gpuIssue}};
}
} // namespace Game::TransientVfx
