#include "SpeciesFiles.h"
#include "AnimalHost.h"
#include "PerfProfile.h"
#include "Fauna/Population.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

namespace Fauna {
namespace {
using Json = nlohmann::json;
constexpr size_t kMaxSavedState = 1u << 20;

AnimalSettings defaults() {
    AnimalSettings s;
    s.enabled = false;
    return s;
}

struct Demography {
    Population::PopulationModel model;
    double day = -1;
    float baseline = 0;
    float factor = 1;
    std::vector<Population::RegionInput> regions;
};

struct Host {
    Demography ecology;
    unsigned slow = 0, fast = 0;
    bool adaptive = false, skip = false;
    AnimalSettings settings = defaults();
    std::unique_ptr<AnimalWorld> world;
    std::vector<AnimalSpeciesInfo> species;
    // Loaded population waiting for the first tick, when the region is known.
    std::vector<uint8_t> pending;
    double pendingSeconds = 0.0;
    double seconds = 0.0; // clock of the last advance
    AnimalTiming timing;
    bool jump = true;
};
Host host;

bool createWorld(std::unique_ptr<AnimalWorld>& world, std::vector<AnimalSpeciesInfo>& species,
                 std::string& error) {
    auto fresh = makeAnimalWorld();
    if (!readSpeciesFiles("animals", *fresh, error)) {
        return false;
    }
    species = fresh->species();
    world = std::move(fresh);
    return true;
}

Json encode(const AnimalSettings& s) {
    return {{"adaptive_budget", host.adaptive}, {"tracks", s.tracks == 4 ? Json("auto") : Json(s.tracks)}, {"sounds", s.sounds}, {"attack_player", s.attack_player}, {"population", s.population}, {"enabled", s.enabled},     {"density", s.density},   {"light_m", s.light_m},
            {"full_m", s.full_m},       {"max_light", s.max_light},
            {"max_full", s.max_full},   {"seed", s.seed}};
}

bool apply(const Json& patch, AnimalSettings next, std::string& error) {
    const auto bad = [&](const std::string& field) {
        error = field + ": invalid value";
        return false;
    };
    bool adaptive = host.adaptive;
    if (!patch.is_object()) return bad("animals");
    for (const auto& [k, v] : patch.items()) {
        if (k == "adaptive_budget") {
            if (!v.is_boolean()) return bad(k);
            adaptive = v.get<bool>();
        } else if (k == "tracks") {
            if (v == "auto") {
                next.tracks = 4;
            } else {
                if (!v.is_number_integer() || v < 0 || v > 3) return bad(k);
                next.tracks = v.get<uint8_t>();
            }
        } else if (k == "sounds") {
            if (!v.is_boolean()) return bad(k);
            next.sounds = v.get<bool>();
        } else if (k == "attack_player") {
            if (!v.is_boolean()) return bad(k);
            next.attack_player = v.get<bool>();
        } else if (k == "population") {
            if (!v.is_boolean()) return bad(k);
            next.population = v.get<bool>();
        } else if (k == "enabled") {
            if (!v.is_boolean()) return bad(k);
            next.enabled = v.get<bool>();
        } else if (k == "seed" || k == "max_light" || k == "max_full") {
            if (!v.is_number_integer() || (!v.is_number_unsigned() && v.get<int64_t>() < 0))
                return bad(k);
            const auto n = v.get<uint64_t>();
            if (k == "seed") next.seed = n;
            else if (k == "max_light" && n <= 5000) next.max_light = static_cast<uint32_t>(n);
            else if (k == "max_full" && n <= 500) next.max_full = static_cast<uint32_t>(n);
            else return bad(k);
        } else if (k == "density" || k == "light_m" || k == "full_m") {
            if (!v.is_number()) return bad(k);
            const double n = v.get<double>();
            if (!std::isfinite(n)) return bad(k);
            if (k == "density" && n >= 0 && n <= 4) next.density = static_cast<float>(n);
            else if (k == "light_m" && n >= 1 && n <= 2000) next.light_m = static_cast<float>(n);
            else if (k == "full_m" && n >= 0 && n <= 2000) next.full_m = static_cast<float>(n);
            else return bad(k);
        } else if (k == "species") {
            if (!v.is_object()) {
                return bad(k);
            }
        } else {
            error = k + ": unknown field";
            return false;
        }
    }
    if (next.full_m > next.light_m) {
        error = "full_m: must not exceed light_m";
        return false;
    }
    std::unique_ptr<AnimalWorld> fresh;
    std::vector<AnimalSpeciesInfo> species;
    if (patch.contains("species")) {
        fresh = makeAnimalWorld();
        if (!selectSpecies("animals", patch.at("species"), *fresh, error)) {
            return false;
        }
        species = fresh->species();
        host.pending.clear();
        host.ecology = {};
    } else if (next.enabled && !host.world && !createWorld(fresh, species, error)) {
        return false;
    }
    // A new population makes a loaded one meaningless.
    if (next.seed != host.settings.seed || next.density != host.settings.density) host.pending.clear();
    if (!next.enabled || !next.population || next.seed != host.settings.seed)
        host.ecology = {};
    if (!adaptive || !next.enabled) {
        host.slow = host.fast = host.timing.budgetStage = 0;
        host.skip = false;
    }
    host.adaptive = adaptive;
    host.settings = next;
    if (!next.enabled) {
        host.world.reset();
        host.species.clear();
        host.pending.clear();
        host.timing = {};
    } else if (fresh) {
        host.world = std::move(fresh);
        host.species = std::move(species);
        host.jump = true;
    }
    return true;
}

constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string toBase64(const std::vector<uint8_t>& in) {
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const size_t left = in.size() - i;
        uint32_t v = uint32_t(in[i]) << 16;
        if (left > 1) v |= uint32_t(in[i + 1]) << 8;
        if (left > 2) v |= uint32_t(in[i + 2]);
        out += kDigits[(v >> 18) & 63];
        out += kDigits[(v >> 12) & 63];
        out += left > 1 ? kDigits[(v >> 6) & 63] : '=';
        out += left > 2 ? kDigits[v & 63] : '=';
    }
    return out;
}

// Empty on anything that is not base64: a broken state only loses the population.
std::vector<uint8_t> fromBase64(const std::string& in) {
    std::vector<uint8_t> out;
    uint32_t bits = 0;
    int count = 0;
    for (const char c : in) {
        if (c == '=') break;
        const char* at = std::char_traits<char>::find(kDigits, 64, c);
        if (!at) return {};
        bits = (bits << 6) | uint32_t(at - kDigits);
        count += 6;
        if (count >= 8) {
            count -= 8;
            out.push_back(uint8_t(bits >> count));
        }
    }
    return out;
}
} // namespace

bool refreshAnimalCatalog(std::string& error) {
    auto fresh = makeAnimalWorld();
    std::string last;
    if (!readSpeciesFiles("animals", *fresh, error, true, &last)) {
        return false;
    }
    if (host.world) {
        if (!fresh->restore(host.world->snapshot())) {
            error = "animals: could not migrate live state";
            return false;
        }
        if (!last.empty() && !fresh->setSpecies(last, error)) {
            return false;
        }
        host.species = fresh->species();
        host.world = std::move(fresh);
        host.ecology = {};
    }
    return true;
}

bool animalsEnabled() noexcept { return host.world != nullptr; }
AnimalWorld* animalWorld() noexcept { return host.world.get(); }
std::span<const AnimalSpeciesInfo> animalSpeciesList() noexcept { return host.species; }
AnimalSettings animalSettings() noexcept { return host.settings; }
AnimalTiming animalTiming() noexcept { return host.timing; }
Json animalSettingsJson() {
    Json out = encode(host.settings);
    appendSpeciesFlags("animals", out);
    return out;
}
bool setAnimals(const Json& patch, std::string& error) { return apply(patch, host.settings, error); }
void resetAnimalHost() noexcept { host = Host{}; }

void saveAnimals(Json& project) {
    Json section = encode(host.settings);
    std::vector<uint8_t> state;
    double seconds = 0.0;
    if (!host.pending.empty()) {
        state = host.pending;
        seconds = host.pendingSeconds;
    } else if (host.world && host.timing.advanced) {
        state = host.world->snapshot();
        seconds = host.seconds;
    }
    if (!state.empty() && state.size() < kMaxSavedState) {
        section["state"] = toBase64(state);
        section["state_seconds"] = seconds;
    }
    const auto& e = host.ecology;
    if (e.day >= 0) {
        section["regional"] = {{"day", e.day}, {"baseline", e.baseline},
            {"factor", e.factor}, {"model", toBase64(e.model.saveState())}};
    }
    project["fauna"]["animals"] = std::move(section);
}

bool loadAnimals(const Json& project, std::string& error) {
    resetAnimalHost();
    if (!project.is_object() || !project.contains("fauna")) return true;
    const Json& fauna = project.at("fauna");
    if (!fauna.is_object() || !fauna.contains("animals")) return true;
    Json section = fauna.at("animals");
    if (!section.is_object()) {
        error = "animals: expected object";
        return false;
    }
    std::vector<uint8_t> state;
    double seconds = 0.0;
    if (section.contains("state") && section["state"].is_string())
        state = fromBase64(section["state"].get_ref<const std::string&>());
    if (section.contains("state_seconds") && section["state_seconds"].is_number())
        seconds = section["state_seconds"].get<double>();
    section.erase("state");
    section.erase("state_seconds");
    Json saved = section.contains("regional") ? section["regional"] : Json();
    section.erase("regional");
    if (!apply(section, defaults(), error)) return false;
    if (host.settings.population && saved.is_object() && saved["day"].is_number() &&
        saved["baseline"].is_number() && saved["factor"].is_number() &&
        saved["model"].is_string() && saved["model"].get_ref<const std::string&>().size() < kMaxSavedState) {
        auto bytes = fromBase64(saved["model"].get<std::string>());
        auto& e = host.ecology;
        if (e.model.loadState(bytes) && e.model.speciesCount() == host.species.size()) {
            e.day = saved["day"].get<double>();
            e.baseline = saved["baseline"].get<float>();
            e.factor = std::clamp(saved["factor"].get<float>(), 0.0f, 1.0f);
        }
    }
    if (host.world) {
        host.pending = std::move(state);
        host.pendingSeconds = seconds;
    }
    return true;
}

Json populationReport() {
    const auto& e = host.ecology;
    Json rows = Json::array();
    for (size_t i = 0; i < e.regions.size(); ++i) {
        float count = 0;
        for (size_t j = 0; j < e.model.speciesCount(); ++j)
            count += e.model.state(i, j).count;
        rows.push_back({{"grass_kg", e.regions[i].grass_kg}, {"count", count},
                        {"water", e.regions[i].has_water}});
    }
    return {{"day", e.day}, {"factor", e.factor}, {"regions", std::move(rows)}};
}

static float populationFactor(const AnimalInput& in, const Vec3& centre, float half) {
    using namespace Population;
    auto& e = host.ecology;
    const double day = std::floor(in.clock.seconds / 86400.0);
    if (day == e.day && !e.regions.empty()) return e.factor;
    e.regions.clear();
    const int side = int(std::ceil(2 * half / kRegionCellMeters));
    const float width = 2 * half / side;
    for (int z = 0; z < side; ++z) {
        for (int x = 0; x < side; ++x) {
            Vec3 p(centre.x - half + (x + 0.5f) * width, 0,
                   centre.z - half + (z + 0.5f) * width);
            RegionInput r{x, z, 0, true};
            for (float dz = 2; dz < width; dz += 4) {
                for (float dx = 2; dx < width; dx += 4) {
                    Vec3 at = p + Vec3(dx - width / 2, 0, dz - width / 2);
                    r.grass_kg += 16 * in.habitat->sample(at, in.clock).pasture_kg_m2.valueOr(0);
                }
            }
            auto water = in.habitat->find(LiveWorld::Resource::Water, p, width, in.clock);
            r.has_water = !water.known || water.found;
            e.regions.push_back(r);
        }
    }
    if (e.day < 0 || day < e.day || e.model.regionCount() != e.regions.size()) {
        std::vector<SpeciesDef> defs;
        for (const auto& sp : host.species)
            defs.push_back({LiveWorld::sourceId(sp.id), sp.predator ? Role::Predator : Role::Herbivore});
        e.model.reset(host.settings.seed, defs, e.regions);
        e.baseline = 0;
    } else {
        // AnimalWorld already excludes individual ledger deaths. Never deduct them again.
        e.model.stepDays(int((std::min)(3650.0, day - e.day)), e.regions);
    }
    float total = 0;
    for (size_t r = 0; r < e.model.regionCount(); ++r)
        for (size_t s = 0; s < e.model.speciesCount(); ++s)
            total += e.model.state(r, s).count;
    if (!(e.baseline > 0)) e.baseline = (std::max)(1.0f, total);
    e.day = day;
    return e.factor = std::clamp(total / e.baseline, 0.0f, 1.0f);
}

bool advanceAnimals(AnimalInput input, const Vec3& region_centre, float region_m,
                    const Vec3& forward) {
    if (!host.world) return false;
    auto& stage = host.timing.budgetStage;
    if (stage && !input.clock.jumped && !host.jump) {
        host.skip = !host.skip;
        if (host.skip) return false;
    }
    const auto start = std::chrono::steady_clock::now();
    auto next = host.settings;
    if (stage >= 2) {
        // Preserve the nearest-first prefix through the farthest animal in front.
        float keep = next.full_m;
        for (const auto& pose : host.world->poses()) {
            const Vec3 delta = pose.at - input.viewer.at;
            if (delta.dot(forward) >= 0)
                keep = (std::max)(keep, std::hypot(delta.x, delta.z));
        }
        uint32_t protectedCount = 0;
        for (const auto& pose : host.world->poses()) {
            const Vec3 delta = pose.at - input.viewer.at;
            if (std::hypot(delta.x, delta.z) <= keep) ++protectedCount;
        }
        const uint32_t oldFull = next.max_full;
        if (stage == 3) next.max_full /= 2;
        next.max_light = (std::min)(next.max_light + oldFull - next.max_full,
            (std::max)(next.max_light * 3 / 4, protectedCount));
    }
    next.region_centre = region_centre;
    next.region_m = region_m;
    if (next.population && input.habitat)
        next.density *= populationFactor(input, region_centre, region_m);
    host.world->configure(next);
    input.clock.jumped = input.clock.jumped || host.jump;
    host.jump = false;
    if (!host.pending.empty()) {
        // Only a population saved at this very world time continues; any other is born anew.
        if (std::abs(input.clock.seconds - host.pendingSeconds) < 0.5 &&
            host.world->restore(host.pending)) {
            host.world->configure(next);
            input.clock.jumped = false;
        }
        host.pending.clear();
    }
    host.world->advance(input);
    const auto stats = host.world->stats();
    host.timing.steps += stats.steps;
    host.timing.recordSteps += stats.record_steps;
    host.seconds = input.clock.seconds;
    host.timing.advanced = true;
    host.timing.day_fraction = input.clock.day_fraction;
    host.timing.last_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count();
    host.timing.max_us = (std::max)(host.timing.max_us, host.timing.last_us);
    rtperf::recordFast("fauna.animals.light", host.timing.last_us / 1000);
    if (host.adaptive && !input.clock.jumped) {
#ifdef __ANDROID__
        constexpr double limit = 600;
#else
        constexpr double limit = 400;
#endif
        host.slow = host.timing.last_us > limit ? host.slow + 1 : 0;
        host.fast = host.timing.last_us < limit * 0.65 ? host.fast + 1 : 0;
        if (host.slow >= 8 && stage < 3) {
            ++stage;
            host.slow = 0;
        } else if (host.fast >= 120 && stage) {
            --stage;
            host.fast = 0;
        }
    }
    return true;
}
} // namespace Fauna
