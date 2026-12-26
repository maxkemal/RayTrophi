#include "Api/RtApiFauna.h"
#include "../Fauna/FaunaHostState.h"
#include "../Fauna/Render/InsectRenderStats.h"
#include "../Fauna/Render/CreatureModelReport.h"
#include <cmath>
#include <algorithm>
#include <vector>

namespace rtapi {
namespace {
using namespace Fauna;
using namespace Fauna::detail;
using Json = nlohmann::json;
constexpr const char* kinds[] = {"flower","light","shore","shrub","canopy","carrion"};
constexpr const char* channels[] = {"temperature","humidity","rain","wind","daylight","soil_moisture","water_distance","slope","ground"};
constexpr const char* reasons[] = {"present","disabled","hour","season","temperature","rain","wind","attractor","water","density","budget"};

Json keyJson(const LiveWorld::EntityKey& key) {
    char text[17] = {};
    for (int i = 15; i >= 0; --i)
        text[15 - i] = "0123456789abcdef"[(key.source >> (i * 4)) & 15];
    return {{"source", std::string(text, 16)}, {"cell", {key.cell.x, key.cell.z}},
            {"candidate", key.candidate}};
}

template<size_t N>
Json names(uint32_t mask, const char* const (&labels)[N]) {
    Json out = Json::array();
    for (size_t i = 0; i < N; ++i) if (mask & (1u << i)) out.push_back(labels[i]);
    return out;
}

Result location(const Json& p, Vec3& at, float* radius = nullptr) {
    if (!p.is_object()) return Result::fail("params: expected object");
    for (const auto& [key,v] : p.items())
        if (key != "at" && !(radius && key == "radius")) return Result::fail(key + ": unknown field");
    if (!p.contains("at") || !p["at"].is_array() || p["at"].size() != 3)
        return Result::fail("at: expected [x,y,z]");
    float xyz[3];
    for (int i = 0; i < 3; ++i) {
        const auto& v = p["at"][i];
        if (!v.is_number() || !(std::abs(v.get<double>()) <= 1e10))
            return Result::fail("at[" + std::to_string(i) + "]: invalid coordinate");
        xyz[i] = v.get<float>();
    }
    at = Vec3(xyz[0],xyz[1],xyz[2]);
    if (radius) {
        if (!p.contains("radius") || !p["radius"].is_number() ||
            !((*radius = p["radius"].get<float>()) > 0 && *radius <= 1e10f))
            return Result::fail("radius: expected positive distance");
    }
    return Result::success();
}

// Only explicit catalog requests read species files while simulation is off.
Result catalog(const std::vector<SpeciesInfo>*& list) {
    if (running) list = &running->species;
    else {
        static std::vector<SpeciesInfo> metadata;
        if (metadata.empty()) {
            std::string error;
            auto temp = create(error);
            if (!temp) return Result::fail(error);
            metadata = std::move(temp->species);
        }
        list = &metadata;
    }
    return Result::success();
}
} // namespace

Result faunaSpecies(Json& out) {
    const std::vector<SpeciesInfo>* list;
    if (auto r = catalog(list); !r) return r;
    auto rows = Json::array();
    for (const auto& s : *list)
        rows.push_back({{"index",rows.size()},{"id",s.id},{"name",s.name},
                        {"enabled",settings.species.value(s.id,s.enabled)}});
    // Each recipe is one validated patch for the group's existing setter.
    Json presets = Json::array();
    auto recipe = [&](const char* id, const char* title, const char* group, Json patch) {
        patch["enabled"] = true;
        presets.push_back({{"id", id}, {"name", title}, {"group", group},
                           {"patch", std::move(patch)}});
    };
    recipe("meadow", "Flower meadow", "insects",
           {{"density", 1.6}, {"ring_m", 25}, {"max_individuals", 180},
            {"species", {{"insect.bee", true}, {"insect.butterfly", true}}}});
    recipe("dusk", "Firefly dusk", "insects",
           {{"density", 2.0}, {"ring_m", 32}, {"max_individuals", 240},
            {"species", {{"insect.firefly", true}}}});
    recipe("woodland", "Woodland wildlife", "animals",
           {{"density", 1.2}, {"sounds", true}, {"tracks", "auto"},
            {"adaptive_budget", true}});
    recipe("sky", "Open sky", "birds",
           {{"density", 1.5}, {"active_radius_m", 200}, {"max_birds", 120}});
    recipe("stream", "Stream schools", "fish", {{"max_fish", 160}});
    out = {{"species", std::move(rows)}, {"presets", std::move(presets)}};
    return Result::success();
}

Result faunaGet(Json& out) {
    out = encode(settings);
    if (settings.species.empty()) {
        const std::vector<SpeciesInfo>* list;
        if (auto r = catalog(list); !r) return r;
        for (const auto& s : *list) out["species"][s.id] = s.enabled;
    }
    return Result::success();
}

Result faunaSet(const Json& request, Json& out) {
    std::string error;
    Json patch = request;
    if (!running && patch.is_object() && settings.species.empty()) {
        const std::vector<SpeciesInfo>* list;
        if (auto r = catalog(list); !r) return r;
    }
    if (!apply(patch, false, error)) return Result::fail(error);
    return faunaGet(out);
}

Result faunaStatus(Json& out) {
    auto s = running ? running->insects->stats() : InsectStats{};
    out = {{"individuals",s.individuals},{"flying",s.flying},{"perched",s.perched},{"hidden",s.hidden},
           {"decisions",s.decisions},{"rebuilds",s.rebuilds},{"step_us_last",running ? running->lastUs : 0},
           {"step_us_max",running ? running->maxUs : 0},
           {"known_attractors",names(running ? running->input.known_attractors : 0,kinds)},
           {"day_fraction",running ? running->input.clock.day_fraction : 0.0f}};
    Fauna::Render::reportCreatureModels(out["models"]);
    // RT timestamps belong to a previously completed frame slot.
    const auto& rt = Fauna::Render::lastRtFrame();
    out["rt_drawing"] = {
        {"drawn", rt.drawn}, {"sun_visibility", rt.sunVisibility},
        {"sample", rt.sample}, {"gpu_us", rt.gpuUs}, {"measured_count", rt.measured},
        {"measured_visibility", rt.measuredVisibility}
    };
    const auto& g = Fauna::Render::lastRtScene();
    out["rt_scene"] = {
        {"creatures", g.creatures}, {"triangles", g.triangles}, {"dropped", g.dropped},
        {"frames", g.frames}, {"tlas_rebuilds", g.tlas_rebuilds}, {"gpu_us", g.gpu_us},
        {"issue", g.issue}
    };
    const auto& d = Fauna::Render::lastFrame();
    out["drawing"] = {{"alive",d.alive},{"drawn",d.drawn},{"dropped",d.dropped},
                      {"animals_alive",d.animals_alive},{"animals_drawn",d.animals_drawn},
                      {"vertices",d.vertices},{"cpu_us",d.cpu_us},{"reason",d.reason}};
    return Result::success();
}

Result faunaSample(const Json& request, Json& out) {
    Vec3 at;
    if (auto r = location(request, at); !r) return r;
    const std::vector<SpeciesInfo>* list;
    if (auto r = catalog(list); !r) return r;
    std::vector<Suitability> values;
    if (running) values = running->insects->suitabilityAt(at,running->input);
    auto rows = Json::array();
    for (size_t i = 0; i < list->size(); ++i) {
        auto v = i < values.size() ? values[i] : Suitability{};
        if (!running || !(*list)[i].enabled) { v.reason = Reason::Disabled; v.total = 0; }
        rows.push_back({{"id",(*list)[i].id},{"total",v.total},{"reason",reasons[static_cast<size_t>(v.reason)]},
                        {"hour",v.hour},{"season",v.season},{"temperature",v.temperature},{"rain",v.rain},
                        {"wind",v.wind},{"attractor",v.attractor},{"water",v.water},
                        {"unknown_channels",names(v.unknown_channels,channels)},
                        {"unknown_attractors",names(v.unknown_attractors,kinds)}});
    }
    out = {{"species",std::move(rows)}};
    return Result::success();
}

Result faunaDisturb(const Json& request) {
    Vec3 at;
    float radius;
    if (auto r = location(request, at, &radius); !r) return r;
    if (running) running->insects->disturb(at,radius);
    return Result::success();
}

Result faunaAround(const Json& request, Json& out) {
    Json locationRequest = request;
    locationRequest.erase("limit");
    Vec3 at;
    float radius;
    if (auto r = location(locationRequest, at, &radius); !r) return r;
    size_t limit = 32;
    if (request.contains("limit")) {
        const auto& v = request["limit"];
        if (!v.is_number_integer() || v.get<int>() < 1 || v.get<int>() > 32)
            return Result::fail("limit: expected 1..32");
        limit = static_cast<size_t>(v.get<int>());
    }
    struct Hit { const Pose* pose; float distance; };
    std::vector<Hit> hits;
    if (running) {
        const auto poses = running->insects->poses();
        const float radius2 = radius * radius;
        for (const auto& pose : poses) {
            const Vec3 d = pose.at - at;
            const float distance2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if (distance2 <= radius2) hits.push_back({&pose, std::sqrt(distance2)});
        }
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        return a.distance < b.distance;
    });
    const auto species = running ? running->species : std::vector<SpeciesInfo>{};
    Json rows = Json::array();
    for (const auto& hit : hits) {
        if (rows.size() >= limit) break;
        const auto& p = *hit.pose;
        const std::string id = p.species < species.size() ? species[p.species].id : std::string{};
        rows.push_back({{"key", keyJson(p.key)}, {"species", id},
                        {"at", {p.at.x, p.at.y, p.at.z}}, {"distance", hit.distance},
                        {"yaw", p.yaw}, {"scale", p.scale}, {"glow", p.glow}});
    }
    out = {{"insects", std::move(rows)}, {"total", hits.size()}};
    return Result::success();
}
} // namespace rtapi
