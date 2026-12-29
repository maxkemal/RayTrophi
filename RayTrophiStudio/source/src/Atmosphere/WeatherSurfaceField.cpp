#include "Atmosphere/WeatherSurfaceField.h"
#include "Atmosphere/SurfaceShelter.h"
#include "TerrainManager.h"
#include "TriangleMesh.h"
#include "SnowTracks.h"
#include "SnowTrail.h"
#include "NpcSnowContact.h"
#include "ObjectSnowGrid.h"
#include "World.h"
#include "Atmosphere/AtmosphereClouds.h"
#include "PerfProfile.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace atmosphere::surface {
namespace {
using Json = nlohmann::json;
constexpr float trackFillScale = 2400.f;
constexpr float maxWaterMm = 12.0f;

// Millimetre-scale drainage relief below the terrain mesh resolution. Keep
// world height untouched for contact, roof rejection and footprint queries.
float drainageReliefMm(float x, float z) {
    return 2.7f * std::sin(2.31f * x + 1.06f * z) * std::cos(1.78f * z - 0.63f * x) +
           1.3f * std::sin(4.77f * x - 3.51f * z) + 0.6f * std::cos(8.1f * z + 6.7f * x);
}

struct Cell {
    float ground = 0;
    float reliefMm = 0;
    float film = 0;
    float water = 0;
    float snow = 0;
    float dust = 0;
    SnowTracks tracks;
    bool covered = false;
};

struct Grid {
    int size;
    float spacing;
    int left = 0;
    int top = 0;
    std::vector<Cell> cells;
    std::vector<Cell> scratch;
    std::vector<float> flux;

    Grid(int n, float dx) : size(n), spacing(dx), scratch(n * n), flux(n * n) {}

    int index(int x, int z) const {
        x -= left;
        z -= top;
        return x >= 0 && z >= 0 && x < size && z < size ? z * size + x : -1;
    }

    const Cell* sample(float x, float z) const {
        const int id = index(int(std::floor(x / spacing)), int(std::floor(z / spacing)));
        return id >= 0 && !cells.empty() ? &cells[id] : nullptr;
    }

    void scroll(float x, float z, const CloudShelter& roof, const Grid* parent,
                const Cell& initial) {
        const int nx = int(std::floor(x / spacing)) - size / 2;
        const int nz = int(std::floor(z / spacing)) - size / 2;
        if (!cells.empty() && nx == left && nz == top) {
            return;
        }
        auto& terrain = TerrainManager::getInstance();
        scratch.resize(size * size);
        for (int j = 0; j < size; ++j) {
            for (int i = 0; i < size; ++i) {
                const int old = index(nx + i, nz + j);
                Cell& dst = scratch[j * size + i];
                if (!cells.empty() && old >= 0) {
                    dst = cells[old];
                    continue;
                }
                const float wx = (nx + i + 0.5f) * spacing;
                const float wz = (nz + j + 0.5f) * spacing;
                const Cell* coarse = parent ? parent->sample(wx, wz) : nullptr;
                dst = coarse && !coarse->covered ? *coarse : initial;
                dst.ground = terrain.sampleHeight(wx, wz);
                dst.reliefMm = drainageReliefMm(wx, wz);
                dst.covered = roof.covered(Vec3(wx, dst.ground, wz));
                if (dst.covered) {
                    dst.film = dst.water = dst.snow = dst.dust = 0;
                }
            }
        }
        cells.swap(scratch);
        left = nx;
        top = nz;
    }

    void advance(float dt, float rain, float snowRate, float temp, const Cell& target,
                 bool automatic) {
        std::fill(flux.begin(), flux.end(), 0.0f);
        for (auto& c : cells) {
            if (c.covered) {
                continue;
            }
            const float melt = (std::min)(c.snow, dt * (std::max)(0.f, temp) * 0.008f);
            c.snow -= melt;
            if (!automatic) {
                c.film = target.film;
                c.dust = target.dust;
            } else {
                c.film = std::clamp(c.film + dt * (rain / 240.f - 0.002f) + melt, 0.f, 1.f);
            }
            c.snow = std::clamp(c.snow + snowRate * dt / 240.f, 0.f, 1.f);
            if (size == 64) {
                if (c.snow <= 0.f) {
                    c.tracks = {};
                } else if (snowRate > 0.f || melt > 0.f) {
                    c.tracks.fill(snowRate * dt / trackFillScale + melt);
                }
            }
            // Water is in millimetres. Accelerate precipitation to the game clock.
            const float waterIn = rain * dt / 60.f + melt * 4.f;
            c.dust = (std::max)(0.f, c.dust - waterIn * 0.5f);
            // High spots drain as a thin film even during prolonged storms.
            const float retained = std::clamp(1.0f - c.reliefMm * 1.8f, 0.2f, 9.0f);
            const float drainage = (std::max)(0.f, c.water - retained) * 0.85f;
            c.water = (std::max)(0.f, c.water + waterIn - dt * (0.014f + drainage));
        }
        // Conservative two-pass downhill transport. A cell can spend at most
        // its original water, independent of iteration order or frame rate.
        for (int i = 0; i < size * size; ++i) {
            const auto& c = cells[i];
            if (c.water < 0.02f || c.covered) {
                continue;
            }
            const int x = i % size;
            const int neighbours[] = {x > 0 ? i - 1 : -1, x + 1 < size ? i + 1 : -1,
                                      i - size, i + size};
            for (int j : neighbours) {
                if (j < 0 || j >= size * size || cells[j].covered) {
                    continue;
                }
                const auto& other = cells[j];
                const float drop = (c.ground - other.ground) * 1000.f +
                    (c.reliefMm - other.reliefMm) + c.water - other.water;
                if (drop > 0) {
                    const float amount = (std::min)(c.water * 0.24f, drop * dt * 0.24f);
                    flux[i] -= amount;
                    flux[j] += amount;
                }
            }
        }
        for (int i = 0; i < size * size; ++i) {
            auto& c = cells[i];
            c.water = std::clamp(c.water + flux[i], 0.f, maxWaterMm);
            c.film = (std::max)(c.film, (std::min)(1.f, c.water));
        }
    }
};

struct Field {
    Grid grids[3] = {{64, 0.10f}, {40, 0.50f}, {32, 2.0f}};
    float x = 0;
    float z = 0;
    float elapsed = 0;
    float time = 0;
    float rain = 0;
    float footX = 0;
    float footZ = 0;
    bool hasFoot = false;
    bool left = false;
    int type = 0;
    float amount = 0;
    bool automatic = false;
    int shelter = -1;
    bool reduced = false;
    bool objectSnow = true;
    SnowTrail trail;
    unsigned npcBudget = 0;
    unsigned npcMarks = 0;
    unsigned npcSkipped = 0;
    unsigned npcUpdates = 0;
};

Field field;
ObjectSnowGrid objectGrid;
std::mutex objectMutex;
std::shared_ptr<const ObjectSnow> objectPacket;

void storeObjects(std::shared_ptr<const ObjectSnow> packet) {
    std::lock_guard<std::mutex> lock(objectMutex);
    objectPacket.swap(packet);
}
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
std::atomic<std::shared_ptr<const Packet>> published{};

void storePacket(std::shared_ptr<const Packet> packet) {
    published.store(std::move(packet), std::memory_order_release);
}
#else
// Some Android libc++ versions lack the C++20 shared_ptr specialization.
std::mutex packetMutex;
std::shared_ptr<const Packet> published;

void storePacket(std::shared_ptr<const Packet> packet) {
    std::lock_guard<std::mutex> lock(packetMutex);
    published.swap(packet);
}
#endif

uint32_t bits(float value) {
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

uint32_t pack(const Cell& c) {
    const auto byte = [](float v) {
        return uint32_t(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f);
    };
    return byte(c.film) | (byte(c.water / maxWaterMm) << 8u) |
           (byte(c.snow) << 16u) | (byte(c.dust) << 24u);
}

bool describeSnowPatch(Packet& packet) {
    if (field.type != WEATHER_SNOW || field.reduced) {
        return false;
    }
    const Grid& grid = field.grids[0];
    if (std::none_of(grid.cells.begin(), grid.cells.end(), [](const Cell& cell) {
            return !cell.covered && cell.snow > 0.05f;
        })) {
        return false;
    }
    for (const auto& terrain : TerrainManager::getInstance().getTerrains()) {
        const auto& hm = terrain.heightmap;
        if (!terrain.flatMesh || !terrain.flatMesh->visible || hm.data.empty() ||
            !(hm.scale_xz > 0.f)) {
            continue;
        }
        const auto uv = [&](float x, float z) {
            return Vec3(x / hm.scale_xz, 0.f, z / hm.scale_xz);
        };
        Vec3 center = uv(field.x, field.z);
        Vec3 dx = uv(1.f, 0.f);
        Vec3 dz = uv(0.f, 1.f);
        if (terrain.transform) {
            const auto inverse = terrain.transform->getFinal().inverse();
            center = inverse.transform_point(Vec3(field.x, 0.f, field.z)) / hm.scale_xz;
            dx = inverse.transform_vector(Vec3(1.f, 0.f, 0.f)) / hm.scale_xz;
            dz = inverse.transform_vector(Vec3(0.f, 0.f, 1.f)) / hm.scale_xz;
        }
        if (center.x < 0.f || center.x > 1.f || center.z < 0.f || center.z > 1.f) {
            continue;
        }
        auto* meta = packet.words.data() + Packet::patch;
        meta[0] = unsigned(terrain.material_id) + 1u;
        meta[1] = bits(float(grid.left) * grid.spacing);
        meta[2] = bits(float(grid.top) * grid.spacing);
        meta[3] = bits(0.08f);
        meta[4] = bits(center.x);
        meta[5] = bits(center.z);
        meta[6] = bits(dx.x);
        meta[7] = bits(dx.z);
        meta[8] = bits(dz.x);
        meta[9] = bits(dz.z);
        field.trail.encode(packet, field.x, field.z);
        // Add wind relief to the render copy only. Footprints, capture/restore
        // and the melt solver retain the original amount of compacted snow.
        const auto renderTracks = [&](unsigned i) {
            auto tracks = grid.cells[i].tracks;
            if (field.objectSnow && !grid.cells[i].covered) {
                const float drift = objectGrid.groundDrift(grid.left + int(i % 64),
                                                          grid.top + int(i / 64));
                for (float& relief : tracks.relief) {
                    relief += drift * (1.f + relief);
                }
            }
            return unsigned(tracks.encode());
        };
        for (unsigned i = 0; i < grid.cells.size(); i += 2) {
            packet.words[Packet::tracks + i / 2] = renderTracks(i) | (renderTracks(i + 1) << 16u);
        }
        return true;
    }
    return false;
}

void publish() {
    auto packet = std::make_shared<Packet>();
    auto& data = packet->words;
    data[0] = bits(field.x);
    data[1] = bits(field.z);
    data[2] = bits(field.time);
    data[3] = bits(field.rain);
    unsigned i = 4;
    for (const auto& grid : field.grids) {
        for (const auto& cell : grid.cells) {
            data[i++] = pack(cell);
            data[i++] = bits(cell.covered ? 1.0e20f : cell.ground);
        }
    }
    describeSnowPatch(*packet);
    data[Packet::patch + 10] = unsigned(data.size());
    storePacket(std::move(packet));
}

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}
} // namespace

void reset() {
    field = Field{};
    objectGrid = ObjectSnowGrid{};
    storeObjects(nullptr);
    storePacket(nullptr);
}

std::shared_ptr<const ObjectSnow> objectSnowSnapshot() {
    std::lock_guard<std::mutex> lock(objectMutex);
    return objectPacket;
}

std::shared_ptr<const Packet> snapshot() {
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
    return published.load(std::memory_order_acquire);
#else
    std::lock_guard<std::mutex> lock(packetMutex);
    return published;
#endif
}

static void applyContact(Grid& grid, const SnowTrail::Contact& mark, bool fresh) {
    const auto [x, y, z, fx, fz, depth, npc] = mark;
    (void)npc;
    const int ix = int(std::floor(x / grid.spacing));
    const int iz = int(std::floor(z / grid.spacing));
    for (int j = iz - 2; j <= iz + 2; ++j) {
        for (int i = ix - 2; i <= ix + 2; ++i) {
            const int id = grid.index(i, j);
            if (id < 0 || grid.cells.empty()) {
                continue;
            }
            auto& cell = grid.cells[id];
            if (cell.covered || std::abs(cell.ground - y) > 0.32f) {
                continue;
            }
            const float u = (i + 0.5f) * grid.spacing - x;
            const float v = (j + 0.5f) * grid.spacing - z;
            const float along = (u * fx + v * fz) / 0.21f;
            const float across = (u * fz - v * fx) / 0.115f;
            if (cell.snow > 0.01f) {
                if (!fresh) {
                    SnowTracks stamp;
                    stamp.stamp(u, v, fx, fz);
                    stamp.fill(0.8f - depth);
                    for (int k = 0; k < 4; ++k) {
                        float& value = cell.tracks.relief[k];
                        const float delta = stamp.relief[k];
                        if (delta < 0.f) {
                            value = (std::min)(value, delta);
                        } else if (value >= 0.f) {
                            value = (std::max)(value, delta);
                        }
                    }
                    continue;
                }
                cell.tracks.stamp(u, v, fx, fz);
                const float falloff = std::clamp(along * along + across * across, 0.f, 1.f);
                cell.snow *= 0.62f + 0.38f * falloff;
            }
        }
    }
}

void step(const World& world, float x, float z, float dt, bool automatic, bool reduced,
          const HittableList& scene) {
    const auto weather = world.getWeatherParams();
    if (!weather.enabled || !weather.surface_response_enabled || weather.type == WEATHER_NONE) {
        if (field.type != 0) {
            reset();
        }
        return;
    }
    if (!std::isfinite(x) || !std::isfinite(z) || std::abs(x) > 1.e6f || std::abs(z) > 1.e6f) {
        return;
    }
    const auto& clouds = world.getClouds();
    const float amount = weather.type == WEATHER_RAIN ? weather.surface_wetness_output :
        weather.surface_accumulation_output;
    const bool enteringSnow = field.type != WEATHER_SNOW && weather.type == WEATHER_SNOW;
    const bool shelterChanged = field.shelter != clouds.shelter_material_id;
    const bool restart = field.type == 0 || shelterChanged ||
        (!automatic && (field.automatic || field.type != weather.type || field.amount != amount));
    field.elapsed += std::clamp(dt, 0.f, 0.25f);
    // The Studio camera can move while timeline time is held. Scroll the
    // grids without advancing water flow, thaw or track filling on edits.
    const bool scrollOnly = dt == 0.0f && !restart &&
        (std::abs(x - field.x) >= 0.25f || std::abs(z - field.z) >= 0.25f);
    if (!restart && !scrollOnly && field.elapsed < (reduced ? 0.25f : 0.1f)) {
        return;
    }
    RTPERF_FRAME_SCOPE("atmosphere.surface.update");
    const float delta = scrollOnly ? 0.0f : field.elapsed;
    if (restart || field.type != weather.type) {
        field.hasFoot = false;
        field.trail.contacts.clear();
        field.npcMarks = 0;
        field.npcSkipped = 0;
        field.npcUpdates = 0;
    }
    if (!scrollOnly) {
        field.elapsed = 0;
    }
    field.x = x;
    field.z = z;
    field.time += delta;
    field.type = weather.type;
    field.amount = amount;
    field.automatic = automatic;
    field.shelter = clouds.shelter_material_id;
    field.reduced = reduced;
    field.npcBudget = reduced ? 1u : 2u;
    ++field.npcUpdates;
    const auto& pr = clouds.precipitation;
    const float rate = clouds.layers[0].enabled && clouds.layers[0].coverage > 0 ?
        pr.rate_mm_h * pr.ground_fraction : 0.f;
    field.rain = pr.snow ? 0.f : rate;
    const float temp = world.sampleClimate(Vec3(x, 0, z)).temperature_k - 273.15f;
    Cell target;
    target.film = weather.surface_wetness_output;
    target.snow = weather.type == WEATHER_SNOW ? amount : 0.f;
    target.dust = weather.type == WEATHER_DUST ? amount : 0.f;
    const auto roof = CloudShelter::fromMaterial(field.shelter);
    const float snowfall = pr.snow && automatic ? rate : 0.f;
    field.trail.advance(delta * (snowfall / trackFillScale + (std::max)(0.f, temp) * 0.008f));
    for (int i = 2; i >= 0; --i) {
        auto& grid = field.grids[i];
        const int previousLeft = grid.left;
        const int previousTop = grid.top;
        if (restart) {
            grid.cells.clear();
        }
        grid.scroll(x, z, roof, i < 2 ? &field.grids[i + 1] : nullptr, target);
        if (enteringSnow && !restart) {
            // Player transfers the old global film into its initial snow amount.
            // Match it inside the field, avoiding a bare circle around the player.
            for (auto& cell : grid.cells) {
                if (!cell.covered) {
                    cell.snow = target.snow;
                    cell.tracks = {};
                }
            }
        }
        grid.advance(delta, field.rain, snowfall, temp, target, automatic);
        if (i == 0 && (previousLeft != grid.left || previousTop != grid.top)) {
            for (const auto& mark : field.trail.contacts) {
                if (std::abs(mark.x - x) < 3.6f && std::abs(mark.z - z) < 3.6f) {
                    applyContact(grid, mark, false);
                }
            }
        }
    }
    const auto previous = objectSnowSnapshot();
    if (field.objectSnow && weather.type == WEATHER_SNOW && amount > 0.05f && !reduced) {
        if (!previous || shelterChanged) {
            objectGrid = ObjectSnowGrid{};
        }
        const auto ground = [](float wx, float wz) {
            for (const auto& grid : field.grids) {
                if (const auto* cell = grid.sample(wx, wz)) {
                    return cell->ground;
                }
            }
            return 0.f;
        };
        storeObjects(objectGrid.update(scene, x, z, field.time, roof, previous, ground));
        objectGrid.projectWind(weather.derived_wind_direction.x, weather.derived_wind_direction.z,
                               weather.derived_wind_speed_mps);
    } else if (previous) {
        objectGrid = ObjectSnowGrid{};
        storeObjects(nullptr);
    }
    publish();
}

void footsteps(float x, float y, float z) {
    if (field.type != WEATHER_SNOW || !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(z) || std::abs(x - field.x) > 4.f || std::abs(z - field.z) > 4.f) {
        return;
    }
    const float dx = x - field.footX;
    const float dz = z - field.footZ;
    const float distance = std::sqrt(dx * dx + dz * dz);
    if (field.hasFoot && distance < 0.53f) {
        return;
    }
    const bool moving = field.hasFoot && distance < 2.5f;
    field.hasFoot = true;
    field.footX = x;
    field.footZ = z;
    if (!moving) {
        return;
    }
    const float fx = dx / distance;
    const float fz = dz / distance;
    field.left = !field.left;
    const float side = field.left ? 0.11f : -0.11f;
    x += fz * side;
    z -= fx * side;
    auto& grid = field.grids[0];
    const auto* support = grid.sample(x, z);
    if (support && !support->covered && support->snow > 0.01f &&
        std::abs(support->ground - y) <= 0.32f) {
        const SnowTrail::Contact mark{x, support->ground, z, fx, fz, 0.8f};
        field.trail.add(mark);
        applyContact(grid, mark, true);
    }
}

void npcFootstep(float x, float y, float z, float fx, float fz, bool left) {
    if (field.type != WEATHER_SNOW || !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(z) || !std::isfinite(fx) || !std::isfinite(fz)) {
        return;
    }
    const float side = left ? 0.105f : -0.105f;
    x += fz * side;
    z -= fx * side;
    const float dx = x - field.x;
    const float dz = z - field.z;
    const float range = field.reduced ? 3.f : 7.5f;
    if (dx * dx + dz * dz > range * range) {
        return;
    }
    auto& nearGrid = field.grids[0];
    const Cell* support = nearGrid.sample(x, z);
    if (!support) {
        support = field.grids[1].sample(x, z);
    }
    if (!support || support->covered || support->snow <= 0.01f ||
        std::abs(support->ground - y) > 0.32f) {
        return;
    }
    if (!field.npcBudget) {
        ++field.npcSkipped;
        return;
    }
    --field.npcBudget;
    ++field.npcMarks;
    const SnowTrail::Contact mark{x, support->ground, z, fx, fz, 0.8f, true};
    field.trail.add(mark);
    applyContact(nearGrid, mark, true);
    // The next field update publishes the existing packet once for all contacts.
}

ContactWeather sampleContact(float x, float y, float z) {
    ContactWeather result;
    if (field.type == WEATHER_NONE) {
        return result;
    }
    for (const auto& grid : field.grids) {
        const auto* cell = grid.sample(x, z);
        if (!cell) {
            continue;
        }
        if (std::abs(cell->ground - y) > 0.32f) {
            break;
        }
        result.covered = cell->covered;
        if (!result.covered) {
            const float u = x / grid.spacing;
            const float v = z / grid.spacing;
            const int part = int(u - std::floor(u) >= 0.5f) +
                             2 * int(v - std::floor(v) >= 0.5f);
            result.relief = cell->tracks.relief[part];
            result.snow_depth_m = 0.08f * cell->snow * (1.f + result.relief);
            result.water_mm = cell->water;
            result.wetness = cell->film;
        }
        return result;
    }
    // Elevated decks and distant actors see the exposed global coat, never
    // puddles or footprints belonging to the terrain underneath.
    result.covered = CloudShelter::fromMaterial(field.shelter).covered(Vec3(x, y, z));
    if (!result.covered) {
        if (field.type == WEATHER_RAIN) {
            result.wetness = field.amount;
        } else if (field.type == WEATHER_SNOW) {
            result.snow_depth_m = 0.055f * field.amount;
        }
    }
    return result;
}

Json status() {
    const auto packet = snapshot();
    const auto objects = objectSnowSnapshot();
    const bool ready = packet && packet->words[Packet::patch] != 0u;
    return {{"active", field.type != 0}, {"center", {field.x, field.z}},
            {"snow_patch_ready", ready}, {"snow_patch_spacing_m", 0.05f},
            {"snow_trail_contacts", field.trail.contacts.size()},
            {"npc_snow_marks", field.npcMarks},
            {"npc_snow_budget_skips", field.npcSkipped},
            {"npc_snow_updates", field.npcUpdates},
            {"npc_snow_budget_per_update", field.reduced ? 1 : 2},
            {"object_snow_quads", objects ? objects->count() : 0u},
            {"object_snow_attachment_skips", objectGrid.attachmentSkips()},
            {"object_snow_moving_skips", objectGrid.movingSkips()},
            {"object_snow_enabled", field.objectSnow},
            {"rate_mm_h", field.rain}, {"update_hz", field.reduced ? 4 : 10},
            {"cells", Packet::cells}, {"packet_bytes", sizeof(Packet)}};
}

Json command(const std::string& operation, const Json& config) {
    require(field.type != 0, "Enable surface weather and advance the simulation first");
    if (operation == "atmosphere.field_object_snow") {
        require(config.size() == 1 && config.contains("enabled") &&
                config.at("enabled").is_boolean(), "Expected boolean enabled");
        field.objectSnow = config.at("enabled").get<bool>();
        if (!field.objectSnow) {
            storeObjects(nullptr);
            objectGrid = ObjectSnowGrid{};
            publish();
        }
        return status();
    }
    if (operation == "atmosphere.field_sample") {
        require(config.size() == 2 && config.contains("x") && config.contains("z") &&
                config.at("x").is_number() && config.at("z").is_number(), "Expected numeric x, z");
        const float x = config.at("x").get<float>();
        const float z = config.at("z").get<float>();
        require(std::abs(x - field.x) <= 34 && std::abs(z - field.z) <= 34,
                "Point outside active surface field");
        for (const auto& grid : field.grids) {
            if (const auto* c = grid.sample(x, z)) {
                const float gx = x / grid.spacing;
                const float gz = z / grid.spacing;
                const int part = (gx - std::floor(gx) >= 0.5f ? 1 : 0) +
                                 (gz - std::floor(gz) >= 0.5f ? 2 : 0);
                const float relief = c->tracks.relief[part];
                return {{"wetness", c->film}, {"water_mm", c->water}, {"snow", c->snow},
                        {"snow_depth_m", 0.08f * c->snow * (1.f + relief)},
                        {"track_relief", relief},
                        {"dust", c->dust}, {"covered", c->covered}, {"height_m", c->ground},
                        {"spacing_m", grid.spacing}};
            }
        }
        throw std::invalid_argument("Point outside active surface field");
    }
    if (operation == "atmosphere.field_capture") {
        require(config.empty(), "field_capture takes no options");
        std::vector<uint32_t> values;
        values.reserve(Packet::cells);
        for (const auto& grid : field.grids) {
            for (const auto& c : grid.cells) {
                values.push_back(pack(c));
            }
        }
        Json capture = {{"version", 1}, {"center", {field.x, field.z}}, {"cells", values}};
        if (field.type == WEATHER_SNOW) {
            std::vector<unsigned> tracks;
            tracks.reserve(64 * 64);
            for (const auto& c : field.grids[0].cells) {
                tracks.push_back(c.tracks.encode());
            }
            capture["tracks"] = std::move(tracks);
            capture["trail"] = field.trail.capture();
        }
        return capture;
    }
    require(operation == "atmosphere.field_restore", "Unknown surface field operation");
    const bool hasTracks = config.contains("tracks");
    const bool hasTrail = config.contains("trail");
    require(config.size() == (hasTracks ? 4u : 3u) + unsigned(hasTrail) &&
            (!hasTrail || hasTracks) && config.contains("version") &&
            config.at("version") == 1 &&
            config.contains("center") && config.contains("cells"), "Expected a field capture");
    if (hasTracks) {
        const auto& tracks = config.at("tracks");
        require(tracks.is_array() && tracks.size() == 64 * 64, "Invalid track dimensions");
        for (const auto& value : tracks) {
            require(value.is_number_integer() && value.get<double>() >= 0 &&
                    value.get<double>() <= 65535.0, "Expected packed uint16 tracks");
        }
    }
    SnowTrail restoredTrail;
    if (hasTrail) {
        restoredTrail.restore(config.at("trail"));
    }
    const auto& center = config.at("center");
    const auto& cells = config.at("cells");
    require(center.is_array() && center.size() == 2 && center[0].is_number() &&
            center[1].is_number() && cells.is_array() && cells.size() == Packet::cells,
            "Invalid field dimensions");
    const float x = center[0].get<float>();
    const float z = center[1].get<float>();
    require(std::abs(x) <= 1.e6f && std::abs(z) <= 1.e6f, "Invalid field center");
    for (const auto& value : cells) {
        require(value.is_number_integer() && value.get<double>() >= 0 &&
                value.get<double>() <= 4294967295.0, "Expected packed uint32 cells");
    }
    unsigned restored = 0;
    unsigned base = 0;
    for (auto& grid : field.grids) {
        const int ox = int(std::floor(x / grid.spacing)) - grid.size / 2;
        const int oz = int(std::floor(z / grid.spacing)) - grid.size / 2;
        for (int j = 0; j < grid.size; ++j) {
            for (int i = 0; i < grid.size; ++i) {
                const int id = grid.index(ox + i, oz + j);
                if (id < 0 || grid.cells[id].covered) {
                    continue;
                }
                const auto word = cells[base + j * grid.size + i].get<uint32_t>();
                auto& c = grid.cells[id];
                c.film = float(word & 255u) / 255.f;
                c.water = float((word >> 8) & 255u) * maxWaterMm / 255.f;
                c.snow = float((word >> 16) & 255u) / 255.f;
                if (base == 0) {
                    const unsigned track = hasTracks ?
                        config.at("tracks")[j * grid.size + i].get<unsigned>() : 0xccccu;
                    c.tracks.decode(track);
                }
                c.dust = float(word >> 24) / 255.f;
                ++restored;
            }
        }
        base += grid.size * grid.size;
    }
    require(restored > 0, "No exposed cells overlap the current field");
    field.trail = std::move(restoredTrail);
    field.hasFoot = false;
    publish();
    return {{"restored_cells", restored}};
}

} // namespace atmosphere::surface
