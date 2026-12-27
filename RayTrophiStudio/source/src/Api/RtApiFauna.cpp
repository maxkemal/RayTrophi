#include "../Fauna/FaunaHabitatRegions.h"
#include "../Fauna/SpeciesCatalog.h"
#include "../Fauna/SpeciesFiles.h"
#include "Api/RtApiFauna.h"
#include "Fauna/AnimalWorld.h"
#include "Fauna/Animals/AttackProbe.h"
#include "../Fauna/FaunaHostState.h"
#include "../Fauna/FaunaAlerts.h"
#include "LiveWorld/WorldState.h"
#include "InstanceManager.h"
#include "../Fauna/Render/InsectRenderStats.h"
#include "../Fauna/Render/CreatureModelReport.h"
#include <cmath>
#include <algorithm>
#include <vector>
#include <set>
#include <fstream>
#include <filesystem>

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
        static uint64_t revision = 0;
        if (metadata.empty() || revision != catalogRevision) {
            std::string error;
            auto temp = create(error);
            if (!temp) return Result::fail(error);
            metadata = std::move(temp->species);
            revision = catalogRevision;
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
    if (!catalogRows.contains("animals") || !catalogRows.contains("birds") ||
        !catalogRows.contains("fish")) {
        if (auto result = Fauna::readMissingCatalogs(); !result) {
            return result;
        }
    }
    auto selection = [&](const char* group, const Json& ids) {
        Json flags = Json::object();
        for (const auto& row : catalogRows.at(group)) {
            flags[row.at("id").get<std::string>()] = false;
        }
        for (const auto& id : ids) {
            if (id.is_string() && flags.contains(id.get<std::string>())) {
                flags[id.get<std::string>()] = true;
            }
        }
        return flags;
    };
    // Load scene-matched biome presets from assets/fauna/biome_presets.json.
    Json presets = Json::array();
    Json biomePresets = Json::object();
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path path = "assets/fauna/biome_presets.json";
        if (!fs::is_regular_file(path, ec)) {
            path = fs::path("RayTrophiStudio") / path;
        }
        std::ifstream in(path, std::ios::binary);
        if (in.is_open()) {
            const Json doc = Json::parse(in, nullptr, false);
            if (doc.is_object() && doc.contains("presets") && doc["presets"].is_object()) {
                biomePresets = doc["presets"];
                std::set<std::string> knownInsects;
                for (const auto& s : *list) {
                    knownInsects.insert(s.id);
                }
                for (const auto& [biomeId, entry] : biomePresets.items()) {
                    if (!entry.is_object()) continue;
                    const std::string label = entry.value("label", biomeId);
                    const Json dens = entry.value("density", Json::object());
                    auto pushPreset = [&](const std::string& suffix, const std::string& title,
                                          const char* group, Json patch) {
                        patch["enabled"] = true;
                        presets.push_back({{"id", biomeId + "." + suffix},
                                           {"name", title},
                                           {"group", group},
                                           {"patch", std::move(patch)}});
                    };
                    if (entry.contains("insects") && entry["insects"].is_array()) {
                        // The others go off, or a night preset would keep the bees of the last one.
                        Json spMap = Json::object();
                        for (const auto& id : knownInsects) spMap[id] = false;
                        for (const auto& id : entry["insects"]) {
                            if (id.is_string() && knownInsects.count(id.get<std::string>())) {
                                spMap[id.get<std::string>()] = true;
                            }
                        }
                        pushPreset("insects", label + " — Insects", "insects",
                                   {{"density", dens.value("insects", 1.0)},
                                    {"species", std::move(spMap)}});
                    }
                    if (entry.contains("animals") && entry["animals"].is_array()) {
                        Json spMap = selection("animals", entry.at("animals"));
                        pushPreset("animals", label + " — Wildlife", "animals",
                                   {{"density", dens.value("animals", 1.0)},
                                    {"species", std::move(spMap)},
                                    {"sounds", true},
                                    {"tracks", "auto"},
                                    {"adaptive_budget", true}});
                    }
                    if (entry.contains("birds") && entry["birds"].is_array()) {
                        Json spMap = selection("birds", entry.at("birds"));
                        pushPreset("birds", label + " — Birds", "birds",
                                   {{"density", dens.value("birds", 1.0)},
                                    {"species", std::move(spMap)},
                                    {"active_radius_m", 200},
                                    {"max_birds", 120}});
                    }
                    if (entry.contains("fish") && entry["fish"].is_array()) {
                        Json spMap = selection("fish", entry.at("fish"));
                        const double density = std::clamp(dens.value("fish", 1.0), 0.0, 50.0);
                        const auto count = std::count(spMap.begin(), spMap.end(), Json(true));
                        const int maxFish = std::min(2000, int(std::ceil(200 * density * count)));
                        pushPreset("fish", label + " — Fish", "fish",
                                   {{"density", density}, {"max_fish", maxFish},
                                    {"species", std::move(spMap)}});
                    }
                }
            }
        }
    }
    auto groups = catalogRows;
    for (auto& row : groups["insects"]) {
        const auto id = row.at("id").get<std::string>();
        row["enabled"] = settings.species.value(id, row.at("enabled").get<bool>());
    }
    out = {{"species", std::move(rows)}, {"presets", std::move(presets)},
           {"biome_presets", std::move(biomePresets)}, {"groups", std::move(groups)}};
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
    out["species_errors"] = Fauna::speciesErrors;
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
    const double now = LiveWorld::worldState().clock.seconds;
    Fauna::pushAlert(at, radius, Fauna::AlertSource::Manual, now, 4.0);
    if (running) running->insects->disturb(at,radius);
    return Result::success();
}

Result faunaBehaviorProbe(const Json& request, Json& out) {
    using namespace Fauna;
    if (!request.is_object()) {
        return Result::fail("probe: expected object");
    }
    if (request.contains("attack")) {
        if (request.size() != 1 || request["attack"] != true) {
            return Result::fail("attack probe expects only attack=true");
        }
        out = Animals::AttackProbe::run();
        return Result::success();
    }
    for (const auto& [key, value] : request.items()) {
        if (key != "species" && key != "seed" && key != "steps" &&
            key != "stimuli" && key != "obstacles") {
            return Result::fail(key + ": unknown field");
        }
    }
    const Json seed = request.value("seed", Json(1));
    const Json steps = request.value("steps", Json(10));
    const Json id = request.value("species", Json("animal.red_deer"));
    const Json stimuli = request.value("stimuli", Json::array());
    const Json obstacles = request.value("obstacles", Json::array());
    if (!seed.is_number_integer() || seed < 0 || !steps.is_number_integer() ||
        steps < 1 || steps > 600 || !id.is_string()) {
        return Result::fail("expected species ID, nonnegative seed and 1..600 steps");
    }
    if (!stimuli.is_array() || !obstacles.is_array() ||
        stimuli.size() > 64 || obstacles.size() > 64) {
        return Result::fail("stimuli and obstacles must be arrays of at most 64 entries");
    }
    auto point = [](const Json& v, Vec3& p) {
        return location({{"at", v}}, p).ok;
    };
    std::vector<AnimalStimulus> cues;
    for (const auto& item : stimuli) {
        if (!item.is_object() || !item.contains("kind") || !item.contains("at")) {
            return Result::fail("stimuli: expected kind and at");
        }
        AnimalStimulus cue;
        const auto& kind = item.at("kind");
        cue.kind = kind == "sound" ? Cue::Sound : kind == "threat" ? Cue::Threat :
                   kind == "food" ? Cue::Food : Cue::None;
        if (cue.kind == Cue::None || !point(item.at("at"), cue.at)) {
            return Result::fail("expected sound, threat or food with finite at [x,y,z]");
        }
        for (const auto& [key, value] : item.items()) {
            if (key == "kind" || key == "at") {
                continue;
            }
            if (!value.is_number() || !std::isfinite(value.get<double>())) {
                return Result::fail(key + ": expected finite number");
            }
            if (key == "intensity" && value >= 0 && value <= 1) {
                cue.intensity = value.get<float>();
            } else if (key == "start_s" && value >= 0 && value <= 60) {
                cue.start_s = value.get<double>();
            } else if (key == "duration_s" && value > 0 && value <= 60) {
                cue.duration_s = value.get<double>();
            } else {
                return Result::fail(key + ": unknown stimulus field or out of range");
            }
        }
        cues.push_back(cue);
    }
    std::vector<SightBox> boxes;
    for (const auto& pair : obstacles) {
        SightBox box;
        if (!pair.is_array() || pair.size() != 2 || !point(pair[0], box.low) ||
            !point(pair[1], box.high) || box.low.x >= box.high.x ||
            box.low.y >= box.high.y || box.low.z >= box.high.z) {
            return Result::fail("obstacles: expected ordered [minXYZ,maxXYZ] boxes");
        }
        boxes.push_back(box);
    }
    if (auto status = readMissingCatalogs(); !status) {
        return status;
    }
    const auto& definitions = catalogDefinitions.at("animals");
    const auto speciesId = id.get<std::string>();
    if (!definitions.contains(speciesId)) {
        return Result::fail("species: unknown ground animal");
    }
    auto definition = definitions.at(speciesId);
    definition["enabled"] = true;
    definition["density_per_km2"] = 1.0;
    auto world = makeAnimalWorld();
    std::string error;
    if (!world->setSpecies(definition.dump(), error)) {
        return Result::fail(error);
    }
    AnimalSettings settings;
    settings.seed = seed.get<uint64_t>();
    settings.region_m = 1.f;
    settings.light_m = 500.f;
    settings.full_m = 500.f;
    world->configure(settings);
    AnimalInput input;
    input.clock.day_fraction = 0.5;
    input.clock.seconds = 0;
    world->advance(input);
    if (world->poses().size() != 1) {
        return Result::fail("probe: could not isolate one animal");
    }
    const auto key = world->poses().front().key;
    const Vec3 origin = world->poses().front().at;
    for (auto& cue : cues) {
        cue.at = cue.at + origin;
    }
    for (auto& box : boxes) {
        box.low = box.low + origin;
        box.high = box.high + origin;
    }
    input.stimuli = cues;
    input.obstacles = boxes;
    constexpr const char* actions[] = {
        "rest", "graze", "drink", "walk", "trot", "alert", "flee", "sleep"
    };
    constexpr const char* causes[] = {
        "routine", "food", "heard", "seen", "memory", "occluded", "out_of_range", "escape", "climb"
    };
    constexpr const char* kinds[] = {"none", "food", "sound", "threat"};
    Json trace = Json::array();
    const int count = steps.get<int>();
    for (int i = 1; i <= count; ++i) {
        input.clock.seconds = double(i) / 10;
        world->advance(input);
        AnimalPose pose;
        AnimalNeeds needs;
        if (!world->inspect(key, pose, needs)) {
            return Result::fail("probe: lost animal");
        }
        const auto& d = pose.decision;
        const auto at = pose.at - origin;
        trace.push_back({{"step", i}, {"action", actions[int(pose.act)]},
                         {"reason", causes[int(d.reason)]}, {"stimulus", kinds[int(d.stimulus)]},
                         {"blocked_by_los", d.blocked_by_los}, {"memory_age_s", d.memory_age_s},
                         {"at", {at.x, at.y, at.z}}});
    }
    out = trace.back();
    out["trace"] = std::move(trace);
    return Result::success();
}

Result faunaHabitatRegionsGet(Json& out) {
    auto& registry = Fauna::habitatRegions();
    out = {{"regions", registry.toJson()}, {"revision", registry.revision()},
           {"last_error", registry.lastError()}};
    return Result::success();
}

Result faunaHabitatRegionsSet(const Json& request, Json& out) {
    if (!request.is_object() || request.size() != 1 || !request.contains("regions")) {
        return Result::fail("expected exactly one field, regions");
    }
    const auto& regions = request.at("regions");
    if (!regions.is_object()) {
        return Result::fail("regions: expected object");
    }
    for (const auto& [id, rule] : regions.items()) {
        if (id.empty() || !rule.is_object() || !rule.contains("kind")) {
            return Result::fail("regions: expected nonempty species id and rule with kind");
        }
        for (const auto& [key, value] : rule.items()) {
            const auto& kind = rule.at("kind");
            if (key == "kind" || (kind == "polygon" && key == "polygon") ||
                (kind == "terrain_mask" && key == "terrain_mask") ||
                (kind == "scatter_group" && (key == "scatter_group" ||
                    (key == "scatter_radius_m" && value.is_number())))) {
                continue;
            }
            return Result::fail("regions." + id + "." + key + ": invalid field or type");
        }
    }
    std::string error;
    if (!Fauna::habitatRegions().fromJson(regions, error)) {
        return Result::fail(error);
    }
    return faunaHabitatRegionsGet(out);
}

Result faunaHabitatTag(const Json& request, Json& out) {
    if (!request.is_object()) return Result::fail("params: expected object");
    for (const auto& [key, value] : request.items()) {
        if (key != "group" && key != "kind") return Result::fail(key + ": unknown field");
        if (!value.is_string()) return Result::fail(key + ": expected string");
    }
    if (!request.empty()) {
        if (!request.contains("group") || !request.contains("kind")) {
            return Result::fail("group, kind: both are needed");
        }
        const auto group = request["group"].get<std::string>();
        const auto kind = request["kind"].get<std::string>();
        if (kind.empty()) {
            Fauna::clearScatterHabitatTag(group);
        } else {
            Fauna::AttractorKind parsed;
            if (!Fauna::parseAttractorKind(kind, parsed)) {
                return Result::fail("kind: expected flower, light, shore, shrub, canopy, carrion or empty");
            }
            if (!InstanceManager::getInstance().findGroupByName(group)) {
                return Result::fail("group: no scatter layer named " + group);
            }
            Fauna::setScatterHabitatTag(group, parsed);
        }
    }
    out = {{"tags", Fauna::scatterHabitatTagsJson()},
           {"alerts", Fauna::activeAlertCount(LiveWorld::worldState().clock.seconds)}};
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
