#include "SpeciesFiles.h"
#include "AnimalSceneFeed.h"
#include "BirdSceneFeed.h"
#include "BirdSceneObstacleFeed.h"
#include "FaunaAlerts.h"
#include "FaunaHabitatRegions.h"
#include "FaunaSceneFeed.h"
#include "Camera.h"
#include "InstanceManager.h"
#include "../LiveWorld/EngineEnvironment.h"
#include "LiveWorld/WorldState.h"
#include "Vegetation/PlantSourceIO.h"
#include "scene_data.h"
#include <algorithm>
#include <chrono>
#include <optional>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace Fauna {
namespace {
using Json = nlohmann::json;
using rtapi::Result;
struct Feed {
    double stepUs = 0;
    std::unique_ptr<BirdWorld> world;
    std::vector<BirdSpeciesInfo> species;
    std::vector<BirdPerch> perches;
    std::vector<BirdPrey> prey;
    struct Slot { int group; size_t index; };
    std::vector<Slot> slots; // the plant behind each perch
    Vegetation::ScatterCursor cursor;
    std::chrono::steady_clock::time_point builtAt{};
    uint64_t placement = 0;
    uint64_t sceneGeneration = 0;
    uint64_t perchRevision = 0;
    // Kept between frames: a new one copies the whole shore field on its first ground query.
    std::optional<LiveWorld::EngineEnvironment> environment;
    const World* environmentWorld = nullptr;
    bool restored = false;
    bool built = false;
};
Feed feed;

bool setup(std::string& error) {
    if (feed.world) return true;
    auto world = makeBirdWorld();
    if (!readSpeciesFiles("birds", *world, error)) {
        return false;
    }
    feed.species = world->species();
    feed.world = std::move(world);
    return true;
}

void updatePerches(SceneData& scene) {
    const auto& manager = InstanceManager::getInstance();
    const auto& groups = manager.getGroups();
    const auto placement = scatterPlacementKey(groups, 0);
    const auto now = std::chrono::steady_clock::now();
    // Only a new placement rebuilds the list, at most once per second under a brush.
    // A cut or leafless tree only changes `active`.
    const uint64_t sceneGeneration = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (feed.built && feed.sceneGeneration == sceneGeneration &&
        (feed.placement == placement ||
                       now - feed.builtAt < std::chrono::seconds(1))) {
        bool edited = false;
        const bool all = manager.scatterEdits().read(feed.cursor, [&](const auto&) { edited = true; });
        if (!all && !edited) return;
        for (size_t i = 0; i < feed.slots.size() && i < feed.perches.size(); ++i) {
            const auto* group = manager.getGroup(feed.slots[i].group);
            feed.perches[i].active = group && manager.isScatterVisible(*group, feed.slots[i].index);
        }
        return;
    }
    manager.scatterEdits().read(feed.cursor, [](const auto&) {});
    feed.perches.clear();
    feed.slots.clear();
    for (const auto& group : groups) {
        if (group.transient) continue;
        std::vector<float> tops;
        for (const auto& src : group.sources) {
            float top = 0;
            // From the pivot, not from world zero: a scene may keep its source plants far below ground.
            if (src.has_local_bbox && (group.wind_settings.enabled || PlantSourceIO::linked(src)))
                top = src.local_bbox.max.y - src.mesh_center.y;
            tops.push_back(top);
        }
        const auto& rest = group.initial_instances.size() == group.instances.size()
            ? group.initial_instances : group.instances;
        for (size_t i = 0; i < rest.size() && i < group.scatter.keys.size(); ++i) {
            const auto& t = rest[i];
            if (size_t(t.source_index) >= tops.size()) continue;
            const float h = tops[t.source_index] * t.scale.y;
            if (h < 3) continue;
            feed.perches.push_back({group.scatter.keys[i], t.position + Vec3(0, h, 0),
                                    manager.isScatterVisible(group, i)});
            auto& crown = feed.perches.back();
            const auto& box = group.sources[t.source_index].local_bbox;
            const Vec3 size = box.max - box.min;
            crown.radius_m = .5f * std::hypot(size.x * t.scale.x, size.z * t.scale.z);
            crown.base_y = t.position.y;
            crown.thickness_m = std::clamp(h * .006f, .012f, .18f);
            feed.slots.push_back({group.id, i});
        }
    }
    gatherSceneObstaclePerches(scene, feed.perches, feed.perchRevision);
    feed.built = true;
    ++feed.perchRevision;
    feed.placement = placement;
    feed.sceneGeneration = sceneGeneration;
    feed.builtAt = now;
}
}

bool refreshBirdCatalog(std::string& error) {
    auto fresh = makeBirdWorld();
    std::string last;
    if (!readSpeciesFiles("birds", *fresh, error, true, &last)) {
        return false;
    }
    if (feed.world) {
        if (!fresh->loadState(feed.world->saveState())) {
            error = "birds: could not migrate live state";
            return false;
        }
        // Replacing an existing definition requests a key-preserving density merge.
        if (!last.empty() && !fresh->setSpecies(last, error)) {
            return false;
        }
        feed.species = fresh->species();
        feed.world = std::move(fresh);
        feed.restored = true;
    }
    return true;
}

void resetBirds() {
    feed = {};
    detail::birdObstacleCache() = {};
}
std::span<const BirdPose> birdPoses() {
    return feed.world && feed.world->settings().enabled ? feed.world->poses()
                                                       : std::span<const BirdPose>{};
}
std::span<const BirdSpeciesInfo> birdSpecies() { return feed.species; }

void tickBirdsForScene(SceneData& scene, double dt) {
    if (!feed.world || !feed.world->settings().enabled || !(dt > 0)) return;
    const auto& state = LiveWorld::worldState();
    updatePerches(scene);
    if (!feed.environment || feed.environmentWorld != faunaWorld()) {
        feed.environmentWorld = faunaWorld();
        feed.environment.emplace(faunaWorld());
    }
    BirdInput input;
    input.clock = state.clock;
    if (feed.restored) input.clock.jumped = false;
    feed.restored = false;
    if (scene.camera) input.viewer.at = scene.camera->lookfrom;
    input.environment = &*feed.environment;
    input.habitat = sceneHabitat();
    input.moon_light = moonLight(faunaWorld());
    input.perches = feed.perches;
    input.perch_revision = feed.perchRevision;
    feed.prey.clear();
    const auto species = animalSpecies();
    for (const auto& pose : animalPoses()) {
        if (pose.species >= species.size()) continue;
        const auto& animal = species[pose.species];
        if (animal.predator || animal.mass_kg * pose.scale * pose.scale * pose.scale > 6.f) {
            continue;
        }
        const float height = .65f * animal.shoulder_m * pose.scale;
        feed.prey.push_back({pose.key, pose.at + Vec3(0.f, height, 0.f)});
    }
    input.prey = feed.prey;
    input.strike = [](const BirdPrey& prey, double now) {
        birdStrike(prey.key, 55.f);
        pushAlert(prey.at, 8.f, AlertSource::Npc, now, 2.f);
    };
    Threat player;
    std::vector<Threat> threats;
    gatherThreats(state.clock.seconds, playerThreat(player), player, threats);
    if (!threats.empty()) input.threats = threats;
    input.spawnFilter = habitatRegions().makeSpawnFilter(&evaluateSceneTerrainMask);
    const auto start = std::chrono::steady_clock::now();
    feed.world->advance(input);
    feed.stepUs = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count();
}

Result birdGet(Json& out) {
    std::string error;
    if (!setup(error)) return Result::fail(error);
    out = Json::parse(feed.world->settingsJson());
    appendSpeciesFlags("birds", out);
    // Keep the editable flight recipe visible to tools without duplicating it in
    // BirdSpeciesInfo.  The catalog owns these definitions and may include
    // project overrides, so this remains useful even before a flock is enabled.
    if (catalogDefinitions.contains("birds") && catalogDefinitions.at("birds").is_object()) {
        Json catalog = Json::object();
        static constexpr const char* kFlightFields[] = {
            "glide_ratio", "beats_min", "beats_max", "glide_s", "thermal",
            "hunter", "mob", "wind_sway", "group_size"};
        for (const auto& [id, definition] : catalogDefinitions.at("birds").items()) {
            if (!definition.is_object()) continue;
            Json row = Json::object();
            row["name"] = definition.value("name", id);
            for (const char* field : kFlightFields) {
                if (definition.contains(field)) row[field] = definition.at(field);
            }
            catalog[id] = std::move(row);
        }
        out["species_catalog"] = std::move(catalog);
    }
    return Result::success();
}
Result birdSet(const Json& patch, Json& out) {
    std::string error;
    if (!patch.is_object()) return Result::fail("birds: expected object");
    if (!setup(error)) return Result::fail(error);
    Json settings = patch;
    settings.erase("species_catalog"); // read-only metadata returned by birdGet
    if (settings.erase("species")) {
        auto fresh = makeBirdWorld();
        fresh->configure(feed.world->settings());
        if (!fresh->applySettingsJson(settings.dump(), error) ||
            !selectSpecies("birds", patch.at("species"), *fresh, error)) {
            return Result::fail(error);
        }
        feed.species = fresh->species();
        feed.world = std::move(fresh);
    } else if (!feed.world->applySettingsJson(settings.dump(), error)) {
        return Result::fail(error);
    }
    return birdGet(out);
}
Result birdStatus(Json& out) {
    const bool on = feed.world && feed.world->settings().enabled;
    auto s = on ? feed.world->stats() : BirdStats{};
    uint32_t ground = 0;
    if (on)
        for (const auto& pose : feed.world->poses()) ground += pose.state == BirdState::GroundFeed;
    out = {{"enabled", on}, {"total", s.total}, {"perched", s.perched}, {"on_ground", ground},
           {"flying", s.flying - (std::min)(ground, s.flying)}, {"gliding", s.gliding},
           {"perches", on ? feed.perches.size() : size_t(0)}, {"steps", s.steps},
           {"step_us_last", on ? feed.stepUs : 0.0}};
    return Result::success();
}
Result birdAround(const Json& p, Json& out) {
    if (!p.is_object() || !p.contains("at") || !p.at("at").is_array() ||
        p.at("at").size() != 3 || !p.contains("radius") || !p.at("radius").is_number())
        return Result::fail("expected at:[x,y,z] and radius");
    for (const auto& [k, v] : p.items())
        if (k != "at" && k != "radius" && k != "limit") return Result::fail(k + ": unknown field");
    for (const auto& v : p.at("at"))
        if (!v.is_number() || !(std::abs(v.get<double>()) <= 1e10)) return Result::fail("invalid at");
    const auto& a = p.at("at");
    Vec3 at(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
    const float radius = p.at("radius").get<float>();
    if (!(radius > 0 && radius <= 1e7)) return Result::fail("invalid radius");
    if (p.contains("limit") && (!p.at("limit").is_number_integer() ||
        p.at("limit") < 1 || p.at("limit") > 32)) return Result::fail("limit: expected 1..32");
    const size_t limit = p.value("limit", 32);
    std::vector<const BirdPose*> nearBirds;
    for (const auto& b : birdPoses())
        if ((at - b.at).length() <= radius) nearBirds.push_back(&b);
    std::stable_sort(nearBirds.begin(), nearBirds.end(), [&](auto l, auto r) {
        return (l->at - at).length() < (r->at - at).length();
    });
    Json rows = Json::array();
    for (auto b : nearBirds) {
        if (rows.size() == limit) break;
        rows.push_back({{"key", {b->key.source, b->key.cell.x, b->key.cell.z, b->key.candidate}},
                        {"species", feed.species[b->species].id}, {"state", int(b->state)},
                        {"action", int(b->action)}, {"speed_mps", b->speed_mps},
                        {"at", {b->at.x, b->at.y, b->at.z}}, {"yaw", b->yaw},
                        {"pitch", b->pitch}, {"roll", b->roll},
                        {"wing_phase", b->wing_phase}, {"flap_power", b->flap_power},
                        {"wing_fold", b->wing_fold}, {"tail_fan", b->tail_fan},
                        {"legs_down", b->legs_down}, {"head_yaw", b->head_yaw},
                        {"head_pitch", b->head_pitch}, {"flock", b->flock}});
    }
    out = {{"birds", std::move(rows)}, {"total", nearBirds.size()}};
    return Result::success();
}

void saveBirds(Json& project) {
    if (!feed.world) return;
    auto& section = project["fauna"]["birds"];
    section = Json::parse(feed.world->settingsJson());
    if (feed.world->settings().enabled) section["state"] = feed.world->saveState();
}
bool loadBirds(const Json& project, std::string& error) {
    resetBirds();
    if (!project.contains("fauna") || !project.at("fauna").contains("birds")) return true;
    Json section = project.at("fauna").at("birds");
    if (!section.is_object()) {
        error = "birds: expected object";
        return false;
    }
    Json state;
    if (section.contains("state")) {
        state = std::move(section["state"]);
        section.erase("state");
    }
    Json out;
    auto result = birdSet(section, out);
    if (!result.ok) {
        error = result.error;
        return false;
    }
    if (state.is_array() && state.size() >= 1000000) {
        error = "birds: state too large";
        return false;
    }
    if (state.is_array()) {
        for (const auto& v : state)
            if (!v.is_number_integer() || v < 0 || v > 255) {
                error = "birds: invalid state byte";
                return false;
            }
        auto bytes = state.get<std::vector<uint8_t>>();
        feed.restored = feed.world->loadState(bytes);
        if (!feed.restored) error = "birds: incompatible saved flock";
        return feed.restored;
    }
    return true;
}
}
