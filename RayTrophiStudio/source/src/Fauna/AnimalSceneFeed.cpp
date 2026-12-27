#include "AnimalSceneFeed.h"
#include "../LiveWorld/WorldEventModule.h"
#include "FaunaAlerts.h"
#include "FaunaHabitatRegions.h"
#include "../LiveWorld/Regrowth.h"
#include "../Api/EcosystemWhy.h"
#include "AnimalHost.h"
#include "FaunaBehaviors.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Camera.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "FaunaSceneFeed.h"
#include "InstanceManager.h"
#include "LiveWorld/EngineEnvironment.h"
#include "LiveWorld/WorldState.h"
#include "TerrainManager.h"
#include "Vegetation/PastureMap.h"
#include "Vegetation/PlantSourceIO.h"
#include "Water/WaterInteractionQueue.h"
#include "scene_data.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace Fauna {
namespace {
constexpr float kCellMetres = 4.0f;
constexpr float kMaxHalfSide = 1000.0f;

struct Region {
    Vec3 centre{0.0f, 0.0f, 0.0f};
    float half = 1000.0f;
};

struct Feed {
    Vegetation::PastureMap map;
    Vegetation::ScatterCursor trunkCursor;
    std::vector<Behaviors::TrunkTarget> trunks;
    uint64_t trunkPlacement = 0;
    std::unique_ptr<Tracks::TrackBuffer> tracks;
    std::vector<Tracks::TrackInput> strikes;
    uint8_t surface = 0;
    std::optional<LiveWorld::EngineEnvironment> environment;
    const World* world = nullptr;
    Water::ShoreFieldData shore;
    uint64_t shoreVersion = 0;
    uint64_t mapKey = 0;
    std::chrono::steady_clock::time_point builtAt{}, eatenAt{};
    bool built = false;
    bool jump = true;
};
std::unique_ptr<Feed> feed;

void mix(uint64_t& h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); }
void mixFloat(uint64_t& h, float v) { mix(h, std::hash<float>{}(v)); }

// The first terrain decides where animals live; without one, the default square at the origin.
Region regionOf(const std::vector<TerrainObject>& terrains) {
    Region r;
    for (const auto& t : terrains) {
        const auto& hm = t.heightmap;
        if (hm.data.empty() || hm.width < 2 || hm.height < 2 || !(hm.scale_xz > 0)) continue;
        const float s = hm.scale_xz;
        Vec3 centre(s * 0.5f, 0.0f, s * 0.5f), corner(s, 0.0f, s);
        if (t.transform) {
            const Matrix4x4 m = t.transform->getFinal();
            centre = m.multiplyVector(Vec4(centre.x, 0.0f, centre.z, 1.0f)).xyz();
            corner = m.multiplyVector(Vec4(s, 0.0f, s, 1.0f)).xyz();
        }
        const float half = (std::max)(std::abs(corner.x - centre.x), std::abs(corner.z - centre.z));
        if (!std::isfinite(half) || !(half >= 1.0f)) continue;
        r.centre = Vec3(centre.x, 0.0f, centre.z);
        r.half = (std::min)(half, kMaxHalfSide);
        break;
    }
    return r;
}

// A few height samples stand for each terrain: the cost does not grow with its resolution.
uint64_t landKey(const std::vector<TerrainObject>& terrains,
                 const std::vector<InstanceGroup>& groups, uint64_t shoreVersion) {
    uint64_t h = scatterPlacementKey(groups, shoreVersion);
    for (const auto& group : groups) mix(h, group.wind_settings.enabled);
    for (const auto& t : terrains) {
        const auto& hm = t.heightmap;
        mix(h, static_cast<uint64_t>(t.id));
        mix(h, hm.data.size());
        mixFloat(h, hm.scale_xz);
        mixFloat(h, hm.scale_y);
        if (t.transform) {
            const Vec3 o = t.transform->getFinal().multiplyVector(Vec4(0, 0, 0, 1)).xyz();
            mixFloat(h, o.x);
            mixFloat(h, o.y);
            mixFloat(h, o.z);
        }
        for (size_t i = 0, step = (std::max)(size_t(1), hm.data.size() / 61); i < hm.data.size(); i += step)
            mixFloat(h, hm.data[i]);
    }
    return h;
}

struct Ground {
    const Heightmap* map;
    Matrix4x4 toWorld, toLocal;
    bool moved;
};

std::vector<Vegetation::PastureMap::Terrain> sampleLand(const std::vector<TerrainObject>& terrains,
                                                        const Water::ShoreFieldData& shore,
                                                        const Vec3& origin, unsigned side) {
    std::vector<Ground> grounds;
    for (const auto& t : terrains) {
        const auto& hm = t.heightmap;
        if (hm.data.size() < size_t(hm.width) * hm.height || hm.width < 2 || hm.height < 2 ||
            !(hm.scale_xz > 0)) continue;
        Ground g{&hm, {}, {}, t.transform != nullptr};
        if (g.moved) {
            g.toWorld = t.transform->getFinal();
            g.toLocal = g.toWorld.inverse();
        }
        grounds.push_back(g);
    }
    std::vector<Vegetation::PastureMap::Terrain> land(size_t(side) * side);
    std::vector<uint8_t> known(land.size(), 0);
    for (unsigned z = 0; z < side; ++z) {
        for (unsigned x = 0; x < side; ++x) {
            const size_t i = size_t(z) * side + x;
            const float wx = origin.x + (x + 0.5f) * kCellMetres;
            const float wz = origin.z + (z + 0.5f) * kCellMetres;
            auto& cell = land[i];
            for (const auto& g : grounds) {
                const auto& hm = *g.map;
                Vec3 p(wx, 0.0f, wz);
                if (g.moved) p = g.toLocal.multiplyVector(Vec4(wx, 0.0f, wz, 1.0f)).xyz();
                if (p.x < 0 || p.z < 0 || p.x > hm.scale_xz || p.z > hm.scale_xz) continue;
                const float gx = p.x / hm.scale_xz * (hm.width - 1);
                const float gz = p.z / hm.scale_xz * (hm.height - 1);
                const int x0 = (std::min)(int(gx), hm.width - 2);
                const int z0 = (std::min)(int(gz), hm.height - 2);
                const float fx = gx - x0, fz = gz - z0;
                const auto at = [&](int c, int r) { return hm.data[size_t(r) * hm.width + c]; };
                float y = ((at(x0, z0) * (1 - fx) + at(x0 + 1, z0) * fx) * (1 - fz) +
                           (at(x0, z0 + 1) * (1 - fx) + at(x0 + 1, z0 + 1) * fx) * fz) * hm.scale_y;
                if (g.moved) y = g.toWorld.multiplyVector(Vec4(p.x, y, p.z, 1.0f)).xyz().y;
                cell.height = y;
                known[i] = 1;
                break;
            }
            const auto& d = shore.desc;
            if (shore.valid() && wx >= d.worldOriginX && wz >= d.worldOriginZ &&
                wx <= d.worldOriginX + d.worldSizeX && wz <= d.worldOriginZ + d.worldSizeZ) {
                const auto w = shore.sampleWorld(wx, wz);
                cell.waterDepth = w.signedDistance < 0 ? (std::max)(0.0f, w.depth) : 0.0f;
            }
        }
    }
    for (unsigned z = 0; z < side; ++z) {
        for (unsigned x = 0; x < side; ++x) {
            const size_t i = size_t(z) * side + x;
            if (!known[i]) continue;
            const auto rise = [&](size_t lo, size_t hi) {
                if (!known[lo]) lo = i;
                if (!known[hi]) hi = i;
                const float run = (lo != i && hi != i ? 2.0f : 1.0f) * kCellMetres;
                return (land[hi].height - land[lo].height) / run;
            };
            const float dx = rise(x ? i - 1 : i, x + 1 < side ? i + 1 : i);
            const float dz = rise(z ? i - side : i, z + 1 < side ? i + side : i);
            land[i].slopeDeg = std::atan(std::hypot(dx, dz)) * 57.2957795f;
        }
    }
    return land;
}

// Forage by the plant's size, never by its name. Only sources the scene treats as vegetation
// (generated plants, or a group that sways) count; rocks and props stay unknown.
Vegetation::PastureMap::Yield yieldOf(const InstanceGroup& group, const ScatterSource& source) {
    bool plant = group.wind_settings.enabled || PlantSourceIO::linked(source);
    float low = 1e30f, high = -1e30f;
    for (const auto& mesh : source.flat_meshes) {
        if (!mesh || !mesh->geometry) continue;
        const auto* p = mesh->geometry->get_positions();
        if (!p) continue;
        plant = plant || PlantSourceIO::flowers(mesh);
        for (size_t i = 0, n = mesh->geometry->get_vertex_count(); i < n; ++i) {
            low = (std::min)(low, p[i].y);
            high = (std::max)(high, p[i].y);
        }
    }
    if (!plant || high < low) return {-1.0f, -1.0f, -1.0f};
    const float metres = (high - low) * 0.5f * (source.settings.scale_min + source.settings.scale_max);
    if (metres < 0.8f) return {0.05f, 0.0f, metres > 0.4f ? 0.02f : 0.0f};
    if (metres < 3.0f) return {0.0f, 0.5f, 0.15f};
    return {0.0f, 0.0f, 0.3f};
}

// Use the same rest transforms and vegetation eligibility as bird perches. The base
// radius is measured from the lowest 4% of the flat source geometry by ScatterSource.
void updateTrunks(Feed& f, const InstanceManager& manager) {
    const auto& groups = manager.getGroups();
    auto placement = scatterPlacementKey(groups, 0);
    for (const auto& group : groups) {
        mix(placement, group.wind_settings.enabled);
        for (const auto& source : group.sources) {
            mixFloat(placement, source.base_radius);
        }
    }
    bool edited = false;
    const bool refresh = manager.scatterEdits().read(f.trunkCursor, [&](const auto&) {
        edited = true;
    });
    if (!refresh && !edited && f.trunkPlacement == placement) {
        return;
    }
    f.trunkPlacement = placement;
    f.trunks.clear();
    for (const auto& group : groups) {
        if (group.transient) {
            continue;
        }
        const auto& rest = group.initial_instances.size() == group.instances.size()
            ? group.initial_instances : group.instances;
        for (size_t i = 0; i < rest.size() && i < group.scatter.keys.size(); ++i) {
            const auto& t = rest[i];
            if (size_t(t.source_index) >= group.sources.size()) {
                continue;
            }
            const auto& source = group.sources[t.source_index];
            if (!source.has_local_bbox || source.flat_meshes.empty() ||
                !(group.wind_settings.enabled || PlantSourceIO::linked(source))) {
                continue;
            }
            const float height = (source.local_bbox.max.y - source.mesh_center.y) * t.scale.y;
            const float radius = source.base_radius *
                (std::min)(std::abs(t.scale.x), std::abs(t.scale.z));
            if (!(height >= 3.f && radius > 0.04f && radius < height * 0.2f) ||
                !manager.isScatterVisible(group, i)) {
                continue;
            }
            const Vec3 axis = t.toMatrix().transform_vector(Vec3(0, 1, 0));
            const float length = axis.length();
            if (length > 0 && axis.y > 0.9f * length) {
                f.trunks.push_back({t.position, radius, height * 0.45f, axis * (1.f / length)});
            }
        }
    }
    std::stable_sort(f.trunks.begin(), f.trunks.end(), [](const auto& a, const auto& b) {
        return a.base.x < b.base.x;
    });
}

// False: nothing is known about the land (no terrain, no scatter).
bool updateMap(Feed& f, const Region& region, const std::vector<TerrainObject>& terrains) {
    auto& queue = Water::WaterInteractionQueue::global();
    const auto shoreVersion = queue.shoreFieldVersion();
    if (shoreVersion != f.shoreVersion &&
        !queue.copyShoreFieldIfNewer(f.shoreVersion, f.shore, f.shoreVersion)) {
        f.shore = {};
        f.shoreVersion = shoreVersion;
    }
    const auto& manager = InstanceManager::getInstance();
    const auto& groups = manager.getGroups();
    if (terrains.empty() && groups.empty()) {
        f.built = false;
        return false;
    }
    const auto key = landKey(terrains, groups, f.shoreVersion);
    const auto now = std::chrono::steady_clock::now();
    // At most one rebuild per second: a brush stroke changes the placement every frame.
    if (f.built && (key == f.mapKey || now - f.builtAt < std::chrono::seconds(1))) return true;

    const unsigned side = static_cast<unsigned>(std::ceil(2.0f * region.half / kCellMetres));
    const Vec3 origin(region.centre.x - region.half, 0.0f, region.centre.z - region.half);
    std::vector<Vegetation::PastureMap::Plant> plants;
    std::vector<Vegetation::PastureMap::Yield> yields;
    for (const auto& group : groups) {
        if (group.transient) continue;
        yields.clear();
        for (const auto& source : group.sources) yields.push_back(yieldOf(group, source));
        Vegetation::PastureMap::appendGroup(plants, group, yields,
            [&](const InstanceGroup& g, size_t i) { return manager.isScatterVisible(g, i); });
    }
    const auto land = sampleLand(terrains, f.shore, origin, side);
    f.built = f.map.build(origin, kCellMetres, side, land, plants, manager.scatterEdits());
    f.mapKey = key;
    f.builtAt = now;
    return f.built;
}
} // namespace

std::span<const Tracks::TrackPoint> animalTracks() noexcept {
    return feed && feed->tracks ? feed->tracks->points() : std::span<const Tracks::TrackPoint>{};
}

void resetAnimals() noexcept {
    feed.reset();
    resetAnimalHost();
}

void birdStrike(const LiveWorld::EntityKey& key, float damage) {
    if (auto* world = animalWorld()) {
        auto& state = LiveWorld::worldState();
        world->birdStrike(key, damage, state.ledger, state.clock.seconds);
    }
}

std::span<const AnimalPose> animalPoses() noexcept {
    const auto* world = animalWorld();
    return world ? world->poses() : std::span<const AnimalPose>{};
}

std::span<const AnimalSpeciesInfo> animalSpecies() noexcept { return animalSpeciesList(); }

FootSurface footSurface(const Vec3& at) {
    const auto contact = atmosphere::surface::sampleContact(at.x, at.y, at.z);
    auto& terrain = TerrainManager::getInstance();
    auto field = [&](const char* name) {
        return terrain.sampleAnalysisField(at.x, at.z, name);
    };
    if (field("Flow") > 0.35f || field("Ice") > 0.35f) return FootSurface::Unknown;
    const float moisture = (std::max)(field("terrain.wetness"), field("Wetness"));
    const float wet = (std::max)(moisture, contact.covered ? contact.wetness : 0.f);
    bool coast = false;
    if (feed && feed->shore.valid()) {
        const auto& d = feed->shore.desc;
        if (at.x >= d.worldOriginX && at.z >= d.worldOriginZ &&
            at.x <= d.worldOriginX + d.worldSizeX && at.z <= d.worldOriginZ + d.worldSizeZ) {
            const float distance = feed->shore.sampleWorld(at.x, at.z).signedDistance;
            if (distance < 0) return FootSurface::Unknown;
            coast = distance < 2.f;
        }
    }
    if ((contact.covered && contact.snow_depth_m >= 0.002f) || field("SnowDepth") > 0.25f)
        return FootSurface::Snow;
    const float grass = terrain.sampleSplatChannel(at.x, at.z, 0);
    const float rock = terrain.sampleSplatChannel(at.x, at.z, 1);
    if (rock > grass && rock > 0.35f) return FootSurface::Rock;
    if (coast && wet > 0.25f) return FootSurface::Sand;
    if (wet > 0.5f && (grass > 0 || moisture > 0.5f)) return FootSurface::Mud;
    return grass > 0 ? FootSurface::Grass : FootSurface::Unknown;
}

void tickAnimalsForScene(SceneData& scene, double dt) {
    // Read on demand: no map pointer outlives a disable, a rebuild or the scene.
    rtapi::setEcosystemHabitatReader([]() -> const LiveWorld::Habitat* {
        return feed && feed->built ? &feed->map : nullptr;
    });
    if (!animalsEnabled()) {
        feed.reset();
        return;
    }
    if (!feed) feed = std::make_unique<Feed>();
    auto& f = *feed;
    auto& state = LiveWorld::worldState();
    f.jump |= state.clock.jumped;
    if (!(dt > 0) || !std::isfinite(dt)) return;

    const auto& terrains = TerrainManager::getInstance().getTerrains();
    const Region region = regionOf(terrains);
    const bool land = updateMap(f, region, terrains);
    const auto& manager = InstanceManager::getInstance();
    if (land) {
        f.map.sync(manager.scatterEdits(), [&](int id, size_t index) {
            const auto* group = manager.getGroup(id);
            return group && manager.isScatterVisible(*group, index);
        });
    }

    const World* world = faunaWorld();
    if (!f.environment || f.world != world) {
        f.world = world;
        f.environment.emplace(world);
    }

    AnimalInput in;
    in.clock = state.clock; // hour and date come from LiveWorld::syncCalendar
    in.clock.jumped = f.jump;
    f.jump = false;
    if (scene.camera) in.viewer.at = scene.camera->lookfrom;
    const auto species = animalSpeciesList();
    if (std::any_of(species.begin(), species.end(), [](const auto& sp) {
            return sp.enabled && sp.id == "animal.squirrel";
        })) {
        updateTrunks(f, manager);
        in.trunks = f.trunks;
        in.trunks_sorted_x = true;
    }
    in.environment = &*f.environment;
    if (scene.rigid_body_system) {
        in.sight_scene = scene.rigid_body_system->sharedWorld();
        if (in.sight_scene) {
            in.occluded = [](const Vec3& from, const Vec3& to, const void* context) {
                using namespace RayTrophiSim::JoltIntegration;
                const auto* physics = static_cast<const JoltWorld*>(context);
                const Vec3 delta = to - from;
                const float distance = delta.length();
                if (distance <= 0.8f) {
                    return false;
                }
                const auto direction = delta * (1.f / distance);
                RaycastHit hit;
                return physics->raycast(from + Vec3(0, 0.55f, 0) + direction * 0.3f,
                                        direction, distance - 0.8f, hit);
            };
        }
    }
    in.moon_light = moonLight(world);
    in.habitat = land ? &f.map : nullptr;
    in.ledger = &state.ledger;
    in.huntLedger = &state.ledger;
    Threat player;
    std::vector<Threat> threats;
    in.player_present = playerThreat(player);
    if (in.player_present) {
        in.player_at = player.at;
    }
    gatherThreats(state.clock.seconds, in.player_present, player, threats);
    LiveWorld::bindCombat(in);
    if (!threats.empty()) in.threats = threats;
    in.spawnFilter = habitatRegions().makeSpawnFilter(&evaluateSceneTerrainMask);
    const Vec3 forward = scene.camera ? scene.camera->lookat - scene.camera->lookfrom : Vec3(0);
    const bool advanced = advanceAnimals(in, region.centre, region.half, forward);

    const auto* animals = animalWorld();
    const auto surface = animalSettings().tracks;
    if (surface != f.surface || in.clock.jumped) {
        f.tracks.reset();
        f.surface = surface;
    }
    if (surface && animals) {
        if (!f.tracks) f.tracks = std::make_unique<Tracks::TrackBuffer>(4096);
        f.strikes.clear();
        for (const auto& p : animals->poses()) {
            if (p.climbing || p.speed_mps < 0.05f) {
                continue;
            }
            f.strikes.push_back({p.key, p.at, p.yaw, p.species, p.stride, p.up, 0.12f * p.scale});
        }
        const auto weather = in.environment->sample(in.viewer.at, in.clock, LiveWorld::kRain);
        // Only sample on a new foot strike. A print keeps its original surface.
        auto material = [&](const Vec3& at) -> uint8_t {
            if (surface != 4) return surface;
            const auto ground = footSurface(at);
            return ground <= FootSurface::Sand ? static_cast<uint8_t>(ground) : 0;
        };
        f.tracks->update(f.strikes, float(dt * in.clock.rate),
                         weather.rain_mm_per_h.valueOr(0), material);
    }
    if (!advanced || !land || !animals) return;
    for (const auto& intake : animals->intakes()) {
        if (intake.what != LiveWorld::Resource::Pasture) continue;
        f.map.applyIntake(intake.at, intake.kg, in.clock);
    }
    // A bite is grams; a plant leaves only once its whole mass is eaten. Every ledger write
    // rescans the placed plants, so the removals go in together, at most once per second.
    const auto now = std::chrono::steady_clock::now();
    if (LiveWorld::plantGrowth().enabled && now - f.eatenAt >= std::chrono::seconds(1)) {
        f.eatenAt = now;
        f.map.eatenPlants(in.clock, [&](const LiveWorld::EntityKey& key) {
            return LiveWorld::plantGrowth().record(state.ledger, key, LiveWorld::PlantKind::Grass,
                                                   LiveWorld::Harvest::Grazed, in.clock);
        });
    }
}

const LiveWorld::Habitat* sceneHabitat() noexcept {
    return feed && feed->built ? &feed->map : nullptr;
}
} // namespace Fauna
