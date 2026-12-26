#include "FaunaSceneFeed.h"
#include "FaunaAlerts.h"
#include "FaunaHabitatRegions.h"
#include "TerrainManager.h"
#include "Core/PlayerCharacterController.h"
#include "FaunaHost.h"
#include "Game/GameRuntime.h"
#include "InstanceManager.h"
#include "Light.h"
#include "LiveWorld/WorldState.h"
#include "World.h"
#include "../Core/NightSkySync.h"
#include "LightAttractors.h"
#include "Vegetation/PlantSourceIO.h"
#include "Vegetation/ScatterAttractors.h"
#include "Water/WaterInteractionQueue.h"
#include "scene_data.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Fauna {
// The World carries no time of day either, but it shows one. What the eye sees decides, so that
// fireflies come out when the sky darkens: the physical sky's sun, else the strongest directional
// light, else noon. +X is east; 0.25 = sunrise, 0.5 = overhead, 0.75 = sunset.
double dayFromSky(const SceneData& scene, const World* world) {
    Vec3 sun(0.0f, 1.0f, 0.0f);
    if (world && world->getMode() == WORLD_MODE_NISHITA) {
        const auto& d = world->getNishitaParams().sun_direction;
        sun = Vec3(d.x, d.y, d.z);
    } else {
        float strongest = 0.0f;
        for (const auto& light : scene.lights) {
            if (light && light->visible && light->type() == LightType::Directional &&
                light->intensity > strongest) {
                strongest = light->intensity;
                sun = -light->direction;
            }
        }
    }
    const float length = sun.length();
    if (!std::isfinite(length) || length < 1e-4f) return 0.5;
    const double fromZenith = std::acos(std::clamp(sun.y / length, -1.0f, 1.0f)) / 6.283185307179586;
    return sun.x > 0.0f ? 0.5 - fromZenith : 0.5 + fromZenith;
}

float moonLight(const World* world) {
    if (!world) return -1.0f;
    const auto night = AppRuntime::currentNight(*world);
    if (!night.enabled) return -1.0f;
    const float height = std::sin(night.moon_elevation * 0.017453293f);
    return std::clamp(night.illuminated * height, 0.0f, 1.0f);
}

namespace {
struct Feed {
    Vegetation::ScatterAttractors scatter;
    LightAttractors lights;
    Water::ShoreFieldData shore;
    std::vector<float> heights;
    uint64_t shoreVersion = 0;
    uint64_t scatterKey = 0;
    std::chrono::steady_clock::time_point builtAt{};
    bool built = false;
};
std::unique_ptr<Feed> feed;
const World* sceneWorld = nullptr;
unsigned generation = 0;

void mix(uint64_t& h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
}
} // namespace

// Placement only: never transform_revision, which wind advances every frame. A few rest
// positions stand for the whole group, so the cost does not grow with the instance count.
uint64_t scatterPlacementKey(const std::vector<InstanceGroup>& groups, uint64_t shoreVersion) {
    uint64_t h = 1;
    mix(h, shoreVersion);
    mix(h, scatterHabitatTagRevision());
    for (const auto& group : groups) {
        if (group.transient) continue;
        const auto& rest = group.initial_instances.size() == group.instances.size()
            ? group.initial_instances : group.instances;
        mix(h, static_cast<uint64_t>(group.id));
        mix(h, std::hash<std::string>{}(group.name));
        mix(h, std::hash<std::string>{}(group.scatter.id));
        mix(h, group.scatter.next_brush);
        mix(h, group.scatter.keys.size());
        mix(h, rest.size());
        mix(h, group.sources.size());
        for (const auto& source : group.sources) {
            mix(h, source.flat_meshes.empty()
                       ? 0 : reinterpret_cast<uintptr_t>(source.flat_meshes.front().get()));
        }
        if (rest.empty()) continue;
        for (size_t i : {size_t(0), rest.size() / 3, rest.size() / 2, rest.size() - 1}) {
            const auto& t = rest[i];
            const std::hash<float> f;
            mix(h, f(t.position.x));
            mix(h, f(t.position.y));
            mix(h, f(t.position.z));
            mix(h, f(t.scale.y));
            mix(h, static_cast<uint64_t>(t.source_index));
        }
    }
    return h;
}

namespace {
// Landing height of a flower source above its pivot (the source itself may sit anywhere).
// -1: not a flower.
float flowerHeight(const ScatterSource& source) {
    float top = -1.0f;
    for (const auto& mesh : source.flat_meshes) {
        if (!mesh || !mesh->geometry || !PlantSourceIO::flowers(mesh)) continue;
        const auto* p = mesh->geometry->get_positions();
        if (!p) continue;
        for (size_t i = 0, n = mesh->geometry->get_vertex_count(); i < n; ++i) {
            top = (std::max)(top, p[i].y - source.mesh_center.y);
        }
    }
    return top;
}

float sourceTopHeight(const ScatterSource& source) {
    float top = -1.0f;
    for (const auto& mesh : source.flat_meshes) {
        if (!mesh || !mesh->geometry) continue;
        const auto* p = mesh->geometry->get_positions();
        if (!p) continue;
        for (size_t i = 0, n = mesh->geometry->get_vertex_count(); i < n; ++i) {
            top = (std::max)(top, p[i].y - source.mesh_center.y);
        }
    }
    return top < 0.0f ? 0.0f : top;
}

void rebuildScatter(Feed& f, const std::vector<InstanceGroup>& groups) {
    f.scatter.clear();
    HabitatRegionRegistry::ScatterPoints points;
    for (const auto& group : groups) {
        if (group.transient) continue;
        AttractorKind tagKind = AttractorKind::Flower;
        const bool tagged = scatterHabitatTag(group.name, tagKind) ||
                            scatterHabitatTag(group.scatter.id, tagKind);
        f.heights.clear();
        for (const auto& source : group.sources) {
            f.heights.push_back(tagged ? sourceTopHeight(source) : flowerHeight(source));
        }
        f.scatter.addGroup(group, f.heights, tagged ? tagKind : AttractorKind::Flower);
        // Publish XZ scatter positions for X8 per-species ScatterGroup habitat rules.
        const auto& rest = group.initial_instances.size() == group.instances.size()
            ? group.initial_instances : group.instances;
        std::vector<std::array<float, 2>> pts;
        pts.reserve(rest.size());
        for (const auto& inst : rest) {
            pts.push_back({inst.position.x, inst.position.z});
        }
        if (!group.name.empty()) {
            points.emplace_back(group.name, pts);
        }
        if (!group.scatter.id.empty() && group.scatter.id != group.name) {
            points.emplace_back(group.scatter.id, std::move(pts));
        }
    }
    habitatRegions().replaceScatterPoints(std::move(points));
    if (f.shore.valid()) f.scatter.addShore(f.shore, LiveWorld::sourceId("water.shore"));
}
} // namespace

bool evaluateSceneTerrainMask(const std::string& mask, float x, float z,
                              bool& knownMask, void*) {
    auto& tm = TerrainManager::getInstance();
    if (mask.size() == 7 && mask.rfind("splat.", 0) == 0 && mask[6] >= '0' && mask[6] <= '3') {
        const float v = tm.sampleSplatChannel(x, z, mask[6] - '0');
        knownMask = (v >= 0.0f);
        return knownMask && v >= 0.35f;
    }
    const float v = tm.sampleAnalysisField(x, z, mask);
    knownMask = (v >= 0.0f);
    return knownMask && v >= 0.35f;
}

bool playerThreat(Threat& player) {
    const auto& controller = AppRuntime::characterController();
#ifdef RT_PLAYER
    const bool playing = controller.ready();
#else
    const bool playing = controller.ready() && Game::playtestActive();
#endif
    if (playing) player.at = controller.position();
    return playing;
}

void alertFauna(const Vec3& at, float radius, AlertSource source, double seconds) {
    pushAlert(at, radius, source, LiveWorld::worldState().clock.seconds, seconds);
}

const World* faunaWorld() noexcept { return sceneWorld; }

void setFaunaWorld(const World* world) noexcept { sceneWorld = world; }

void resetFaunaFeed() noexcept {
    feed.reset();
    ++generation;
}

unsigned faunaSceneGeneration() noexcept { return generation; }

void tickFaunaForScene(SceneData& scene, double dt) {
    const bool insects = faunaEnabled();
    if (!insects && !habitatRegions().usesScatter()) {
        feed.reset();
        return;
    }
    if (!feed) feed = std::make_unique<Feed>();
    auto& f = *feed;

    auto& queue = Water::WaterInteractionQueue::global();
    const auto shoreVersion = queue.shoreFieldVersion();
    if (shoreVersion != f.shoreVersion &&
        !queue.copyShoreFieldIfNewer(f.shoreVersion, f.shore, f.shoreVersion)) {
        f.shore = {};
        f.shoreVersion = shoreVersion;
    }
    const auto& groups = InstanceManager::getInstance().getGroups();
    const auto key = scatterPlacementKey(groups, f.shoreVersion);
    // At most once per second: a brush stroke changes the placement every frame.
    const auto now = std::chrono::steady_clock::now();
    if (!f.built || (key != f.scatterKey && now - f.builtAt >= std::chrono::seconds(1))) {
        f.builtAt = now;
        rebuildScatter(f, groups);
        f.scatterKey = key;
        f.built = true;
    }
    if (!insects) {
        return;
    }
    f.lights.update(scene.lights);

    HostInput in;
    if (scene.camera) in.viewer = scene.camera->lookfrom;
    in.world = sceneWorld;
    in.moonLight = moonLight(sceneWorld);
    in.scatter = &f.scatter;
    in.flowering = true; // flower points are filtered per plant by Vegetation::floweringState()
    // calendarAt() adds the clock back. LiveWorld::syncCalendar filled the hour and date.
    const auto& clock = LiveWorld::worldState().clock;
    in.dayOrigin = clock.day_fraction - clock.seconds / 86400.0;
    in.yearOrigin = clock.year_fraction - clock.seconds / (365.0 * 86400.0);
    in.lights = f.lights.points();
    in.lightRevision = f.lights.revision();
    in.lightsKnown = true;

    Threat player;
    std::vector<Threat> threats;
    gatherThreats(clock.seconds, playerThreat(player), player, threats, false);
    if (!threats.empty()) in.threats = threats;
    in.spawnFilter = habitatRegions().makeSpawnFilter(&evaluateSceneTerrainMask);
    tickFauna(dt, in);
}
} // namespace Fauna
