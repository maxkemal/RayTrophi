#include "FishSceneFeed.h"
#include "FaunaSceneFeed.h"
#include "Camera.h"
#include "LiveWorld/WorldState.h"
#include "TerrainManager.h"
#include "Water/WaterQuery.h"
#include "scene_data.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace Fauna {
namespace {
using Json = nlohmann::json;
using rtapi::Result;

struct Feed {
    std::unique_ptr<FishWorld> world;
    std::vector<FishSpeciesInfo> species;
    std::vector<WaterVolume> volumes;
    uint64_t layout = 0;
    Vec3 anchor{0.f};
    bool restored = false;
    bool sampled = false;
};
Feed feed;

struct SceneWater final : WaterQuery {
    struct Ground {
        const Heightmap* map;
        Matrix4x4 toLocal;
        bool moved;
    };
    std::vector<Ground> grounds; // inverted once per tick, not once per fish

    SceneWater() {
        for (const auto& terrain : TerrainManager::getInstance().getTerrains()) {
            if (terrain.heightmap.data.empty()) continue;
            Ground g{&terrain.heightmap, {}, terrain.transform != nullptr};
            if (g.moved) g.toLocal = terrain.transform->getFinal().inverse();
            grounds.push_back(g);
        }
    }

    WaterSample sample(float x, float z) const override {
        Water::WaterQueryOptions options;
        options.includeWaves = false;
        const auto hit = Water::queryWaterAt(Water::WaterWorld::global(), {x, 0, z}, options);
        if (!hit.valid || hit.clipped || hit.bodyKind == Water::WaterBodyKind::Volume) return {};
        float bed = hit.surfaceElevation - hit.depth;
        auto& manager = TerrainManager::getInstance();
        for (const auto& ground : grounds) {
            const auto& map = *ground.map;
            Vec3 local(x, 0, z);
            if (ground.moved) local = ground.toLocal.multiplyVector(Vec4(x, 0, z, 1)).xyz();
            if (local.x < 0 || local.z < 0 || local.x > map.scale_xz || local.z > map.scale_xz)
                continue;
            bed = (std::max)(bed, manager.sampleHeight(x, z));
            break;
        }
        return {hit.surfaceElevation - bed >= 0.35f, hit.surfaceElevation, bed, hit.flowVelocity};
    }
};

void gather(const Vec3& eye, const SceneWater& water) {
    const auto& scene = Water::WaterWorld::global();
    feed.layout = scene.layoutVersion();
    feed.anchor = eye;
    feed.sampled = true;
    feed.volumes.clear();
    constexpr float radius = 96.f;
    for (const auto& body : scene.bodies()) {
        if (!body.enabled || body.kind == Water::WaterBodyKind::Volume) continue;
        Vec3 lo = eye - Vec3(radius);
        Vec3 hi = eye + Vec3(radius);
        if (!body.isInfinite) {
            lo.x = (std::max)(lo.x, body.boundsMin.x);
            lo.z = (std::max)(lo.z, body.boundsMin.z);
            hi.x = (std::min)(hi.x, body.boundsMax.x);
            hi.z = (std::min)(hi.z, body.boundsMax.z);
        }
        if (lo.x >= hi.x || lo.z >= hi.z) continue;
        WaterVolume v;
        v.center = (lo + hi) * 0.5f;
        v.half_extent = (hi - lo) * 0.5f;
        v.surface_y = body.elevation;
        v.bed_y = body.elevation - body.defaultDepth;
        v.current_mps = water.sample(v.center.x, v.center.z).current_mps;
        feed.volumes.push_back(v);
    }
}

bool setup(std::string& error) {
    if (feed.world) return true;
    namespace fs = std::filesystem;
    fs::path root = "assets/fauna/fish";
    std::error_code ec;
    if (!fs::is_directory(root, ec)) root = fs::path("RayTrophiStudio") / root;
    std::vector<fs::path> files;
    for (fs::directory_iterator i(root, ec), end; !ec && i != end; i.increment(ec)) {
        if (i->path().extension() == ".json") files.push_back(i->path());
    }
    if (ec || files.empty()) {
        error = "fish: cannot read " + root.string();
        return false;
    }
    std::sort(files.begin(), files.end());
    auto world = makeFishWorld();
    for (const auto& path : files) {
        std::ifstream file(path, std::ios::binary);
        std::string data((std::istreambuf_iterator<char>(file)), {});
        if (!world->setSpecies(data, error)) return false;
    }
    feed.species = world->species();
    feed.world = std::move(world);
    return true;
}

}

void resetFish() { feed = {}; }
std::span<const FishPose> fishPoses() {
    if (!feed.world || !feed.world->settings().enabled || feed.volumes.empty() ||
        feed.layout != Water::WaterWorld::global().layoutVersion()) return {};
    return feed.world->poses();
}
std::span<const FishSpeciesInfo> fishSpecies() { return feed.species; }

void tickFishForScene(SceneData& scene, double dt) {
    if (!feed.world || !feed.world->settings().enabled || !scene.camera) return;
    const auto eye = scene.camera->lookfrom;
    const bool changed = feed.layout != Water::WaterWorld::global().layoutVersion();
    const bool moved = std::hypot(eye.x - feed.anchor.x, eye.z - feed.anchor.z) > 48.f;
    SceneWater water;
    const bool update = !feed.sampled || changed || moved;
    if (update) gather(eye, water);
    if (feed.volumes.empty() || (!update && !(dt > 0))) return;
    FishInput input;
    input.clock = LiveWorld::worldState().clock;
    // The volumes follow the viewer. Schools still in water stay where they are, a saved flock
    // included; only the others look for a new place.
    input.relocate = update;
    input.viewer = eye;
    if (feed.restored) input.clock.jumped = false;
    feed.restored = false;
    input.water = &water;
    input.volumes = feed.volumes;
    Threat player;
    if (playerThreat(player)) input.threats = std::span<const Threat>(&player, 1);
    feed.world->advance(input);
}

Result fishGet(Json& out) {
    out = Json::parse(feed.world ? feed.world->settingsJson() : makeFishWorld()->settingsJson());
    return Result::success();
}
Result fishSet(const Json& patch, Json& out) {
    std::string error;
    if (!patch.is_object()) return Result::fail("fish: expected object");
    if (!setup(error)) return Result::fail(error);
    if (patch.contains("max_fish") && (!patch.at("max_fish").is_number_integer() ||
        patch.at("max_fish") < 0 || patch.at("max_fish") > 2000))
        return Result::fail("max_fish: expected 0..2000");
    if (!feed.world->applySettingsJson(patch.dump(), error)) return Result::fail(error);
    return fishGet(out);
}
Result fishStatus(Json& out) {
    const bool on = feed.world && feed.world->settings().enabled;
    const auto s = fishPoses().empty() ? FishStats{} : feed.world->stats();
    out = {{"enabled", on}, {"total", s.total}, {"schooling", s.schooling},
           {"resting", s.resting}, {"fleeing", s.fleeing}, {"steps", s.steps}};
    return Result::success();
}
Result fishAround(const Json& p, Json& out) {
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
    std::vector<const FishPose*> nearFish;
    for (const auto& b : fishPoses())
        if ((at - b.at).length() <= radius) nearFish.push_back(&b);
    std::stable_sort(nearFish.begin(), nearFish.end(), [&](auto l, auto r) {
        return (l->at - at).length() < (r->at - at).length();
    });
    Json rows = Json::array();
    for (auto b : nearFish) {
        if (rows.size() == limit) break;
        rows.push_back({{"species", feed.species[b->species].id}, {"state", int(b->state)},
                        {"at", {b->at.x, b->at.y, b->at.z}}, {"tail_phase", b->tail_phase}});
    }
    out = {{"items", std::move(rows)}, {"total", nearFish.size()}};
    return Result::success();
}

void saveFish(Json& project) {
    if (!feed.world) return;
    auto& section = project["fauna"]["fish"];
    fishGet(section);
    if (feed.world->settings().enabled) section["state"] = feed.world->saveState();
}
bool loadFish(const Json& project, std::string& error) {
    resetFish();
    if (!project.contains("fauna") || !project.at("fauna").contains("fish")) return true;
    Json section = project.at("fauna").at("fish");
    if (!section.is_object()) {
        error = "fish: expected object";
        return false;
    }
    Json state;
    if (section.contains("state")) {
        state = std::move(section["state"]);
        section.erase("state");
    }
    Json out;
    auto result = fishSet(section, out);
    if (!result.ok) {
        error = result.error;
        return false;
    }
    if (!state.is_null() && (!state.is_array() || state.size() >= 500000)) {
        error = "fish: invalid saved school";
        return false;
    }
    if (state.is_array()) {
        for (const auto& v : state)
            if (!v.is_number_integer() || v < 0 || v > 255) {
                error = "fish: invalid state byte";
                return false;
            }
        auto bytes = state.get<std::vector<uint8_t>>();
        feed.restored = feed.world->loadState(bytes);
        if (!feed.restored || Json::parse(feed.world->settingsJson()) != out) {
            error = "fish: incompatible saved school";
            resetFish();
            return false;
        }
        return feed.restored;
    }
    return true;
}
}
