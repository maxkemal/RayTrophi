#include "Api/RtApiFauna.h"
#include "../Fauna/AnimalHost.h"
#include "../Fauna/FaunaSoundHost.h"
#include <cmath>
#include <vector>

namespace rtapi {
namespace {
using Json = nlohmann::json;
constexpr const char* acts[] = {"rest","graze","drink","walk","trot","alert","flee","sleep"};
constexpr const char* forms[] = {"record","light","full"};
static_assert(std::size(acts) == size_t(Fauna::AnimalAct::Count));

Json keyJson(const LiveWorld::EntityKey& key) {
    char text[17] = {};
    for (int i = 15; i >= 0; --i) text[15 - i] = "0123456789abcdef"[(key.source >> (i * 4)) & 15];
    return {{"source", std::string(text, 16)}, {"cell", {key.cell.x, key.cell.z}},
            {"candidate", key.candidate}};
}
} // namespace

Result faunaAnimalsGet(Json& out) {
    out = Fauna::animalSettingsJson();
    return Result::success();
}

Result faunaAnimalsSet(const Json& request, Json& out) {
    std::string error;
    if (!Fauna::setAnimals(request, error)) return Result::fail(error);
    return faunaAnimalsGet(out);
}

Result faunaAnimalsStatus(Json& out) {
    Fauna::AnimalStats stats;
    if (const auto* world = Fauna::animalWorld()) stats = world->stats();
    const auto timing = Fauna::animalTiming();
    const auto* world = Fauna::animalWorld();
    out = {{"world_buffer_bytes", world ? world->memoryBytes() : 0},
           {"enabled", Fauna::animalsEnabled()}, {"records", stats.records}, {"light", stats.light},
           {"full", stats.full}, {"steps", timing.steps}, {"record_steps", timing.recordSteps},
           {"last_steps", stats.steps}, {"last_record_steps", stats.record_steps},
           {"rebuilds", stats.rebuilds}, {"last_us", timing.last_us}, {"max_us", timing.max_us},
           {"day_fraction", timing.advanced ? Json(timing.day_fraction) : Json(nullptr)}};
    const auto audio = Fauna::wildlifePlayback();
    out["sound_events"] = {{"voices", audio.voices}, {"started", audio.started},
                           {"steps", audio.steps}, {"howls", audio.howls}};
    out["budget_stage"] = timing.budgetStage;
    out["population"] = Fauna::populationReport();
    return Result::success();
}

Result faunaAnimalsAround(const Json& p, Json& out) {
    if (!p.is_object()) return Result::fail("params: expected object");
    for (const auto& [key, value] : p.items())
        if (key != "at" && key != "radius" && key != "limit") return Result::fail(key + ": unknown field");
    if (!p.contains("at") || !p["at"].is_array() || p["at"].size() != 3)
        return Result::fail("at: expected [x,y,z]");
    float xyz[3];
    for (int i = 0; i < 3; ++i) {
        const auto& v = p["at"][i];
        if (!v.is_number() || !(std::abs(v.get<double>()) <= 1e10))
            return Result::fail("at[" + std::to_string(i) + "]: invalid coordinate");
        xyz[i] = v.get<float>();
    }
    if (!p.contains("radius") || !p["radius"].is_number()) return Result::fail("radius: expected positive distance");
    const double radius = p["radius"].get<double>();
    if (!(radius > 0 && radius <= 1e7)) return Result::fail("radius: expected positive distance");
    size_t limit = 32;
    if (p.contains("limit")) {
        const auto& v = p["limit"];
        if (!v.is_number_integer() || v.get<double>() < 1 || v.get<double>() > 32)
            return Result::fail("limit: expected 1..32");
        limit = static_cast<size_t>(v.get<int>());
    }
    Json rows = Json::array();
    size_t total = 0;
    if (const auto* world = Fauna::animalWorld()) {
        std::vector<LiveWorld::EntityKey> keys;
        world->around(Vec3(xyz[0], xyz[1], xyz[2]), static_cast<float>(radius), keys);
        total = keys.size();
        const auto species = Fauna::animalSpeciesList();
        for (const auto& key : keys) {
            if (rows.size() >= limit) break;
            Fauna::AnimalPose pose;
            Fauna::AnimalNeeds needs;
            if (!world->inspect(key, pose, needs) || pose.species >= species.size()) continue;
            rows.push_back({{"key", keyJson(key)}, {"species", species[pose.species].id},
                            {"speed_mps", pose.speed_mps}, {"act", acts[static_cast<size_t>(pose.act)]},
                            {"form", forms[static_cast<size_t>(pose.form)]},
                            {"climbing", pose.climbing},
                            {"up", {pose.up.x, pose.up.y, pose.up.z}},
                            {"blocked_by_los", pose.decision.blocked_by_los},
                            {"memory_age_s", pose.decision.memory_age_s},
                            {"at", {pose.at.x, pose.at.y, pose.at.z}},
                            {"needs", {{"hunger", needs.hunger}, {"thirst", needs.thirst},
                                       {"tiredness", needs.tiredness}, {"fear", needs.fear}}}});
            if (pose.varied) {
                rows.back()["sex"] = pose.female ? "female" : "male";
                rows.back()["scale"] = pose.scale;
                rows.back()["coat_tint"] = pose.coatTint;
            }
        }
    }
    out = {{"animals", std::move(rows)}, {"total", total}};
    return Result::success();
}
} // namespace rtapi
