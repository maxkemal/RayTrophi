#include "SpeciesFiles.h"
#include "FaunaHostState.h"
#include "FaunaHabitatRegions.h"
#include "FaunaAlerts.h"
#include "PerfProfile.h"
#include "LiveWorld/WorldState.h"
#include "Vegetation/ScatterAttractors.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace Fauna {
using Json = nlohmann::json;
namespace detail {
Settings settings;
std::unique_ptr<Runtime> running;

std::unique_ptr<Runtime> create(std::string& error) {
    auto r = std::make_unique<Runtime>();
    if (!readSpeciesFiles("insects", *r->insects, error)) {
        return {};
    }
    r->species = r->insects->species();
    for (const auto& s : r->species) r->looks.push_back(s.look);
    return r;
}

Json encode(const Settings& s) {
    return {{"enabled",s.core.enabled},{"seed",s.core.seed},{"density",s.core.density},
            {"ring_m",s.ring},{"max_individuals",s.limit},{"fur_nearest",s.furNearest},
            {"species",s.species}};
}

bool apply(const Json& patch, bool replace, std::string& error) {
    auto bad = [&](std::string field) { error = field + ": invalid value"; return false; };
    if (!patch.is_object()) return bad("fauna");
    Settings next = replace ? Settings{} : settings;
    for (const auto& [k,v] : patch.items()) {
        if (k == "enabled") {
            if (!v.is_boolean()) return bad(k);
            next.core.enabled = v.get<bool>();
        } else if (k == "fur_nearest") {
            if (!v.is_number_integer() || v.get<uint64_t>() > 512) {
                return bad(k);
            }
            next.furNearest = v.get<uint32_t>();
        } else if (k == "seed" || k == "max_individuals") {
            if (!v.is_number_integer() || (!v.is_number_unsigned() && v.get<int64_t>() < 0)) return bad(k);
            auto n = v.get<uint64_t>();
            if (k == "seed") next.core.seed = n;
            else if (n <= 5000) next.limit = static_cast<uint32_t>(n);
            else return bad(k);
        } else if (k == "density" || k == "ring_m") {
            if (!v.is_number()) return bad(k);
            double n = v.get<double>();
            if (!std::isfinite(n)) return bad(k);
            if (k == "density" && n >= 0 && n <= 4) next.core.density = static_cast<float>(n);
            else if (k == "ring_m" && n >= 1 && n <= 200) next.ring = static_cast<float>(n);
            else return bad(k);
        } else if (k == "species") {
            if (!v.is_object()) return bad(k);
            for (const auto& [id,on] : v.items()) {
                if (!on.is_boolean()) return bad("species." + id);
                next.species[id] = on;
            }
        } else {
            error = k + ": unknown field";
            return false;
        }
    }
    // Do not touch the live ring until the entire request and catalog are valid.
    std::unique_ptr<Runtime> fresh;
    Runtime* r = replace ? nullptr : running.get();
    if (!r && (next.core.enabled || !next.species.empty())) {
        fresh = create(error);
        if (!fresh) return false;
        r = fresh.get();
    }
    if (r) {
        if (replace) {
            Json known = Json::object();
            for (const auto& entry : r->species) {
                if (next.species.contains(entry.id)) {
                    known[entry.id] = next.species.at(entry.id);
                }
            }
            next.species = std::move(known);
        }
        for (const auto& [id,on] : next.species.items()) {
            if (std::none_of(r->species.begin(), r->species.end(), [&](const auto& s){ return s.id == id; }))
                return bad("species." + id);
        }
        for (auto& s : r->species) {
            bool on = next.species.value(s.id, s.enabled);
            next.species[s.id] = on;
            if (s.enabled != on) r->insects->enableSpecies(s.id, on);
            s.enabled = on;
        }
        r->jump |= next.ring != settings.ring || next.limit != settings.limit;
        r->insects->configure(next.core);
    }
    if (!next.core.enabled) running.reset();
    else if (fresh) running = std::move(fresh);
    if (!replace && patch.contains("species") && projectSpecies.contains("insects")) {
        for (const auto& [id, enabled] : patch["species"].items()) {
            if (projectSpecies["insects"].contains(id)) {
                projectSpecies["insects"][id]["enabled"] = enabled;
            }
        }
    }
    settings = std::move(next);
    return true;
}
} // namespace detail

using namespace detail;
bool faunaEnabled() noexcept { return running != nullptr; }

DrawFrame drawFrame() noexcept {
    if (!running) return {};
    return {running->insects->poses(), running->looks, running->species};
}

bool refreshInsectCatalog(std::string& error) {
    auto fresh = makeInsectWorld();
    std::string last;
    if (!readSpeciesFiles("insects", *fresh, error, true, &last)) {
        return false;
    }
    Json flags = Json::object();
    const auto edits = projectSpecies.value("insects", Json::object());
    for (const auto& info : fresh->species()) {
        const auto edit = edits.value(info.id, Json::object());
        const bool enabled = edit.value("enabled", settings.species.value(info.id, info.enabled));
        flags[info.id] = enabled;
        fresh->enableSpecies(info.id, enabled);
    }
    if (running) {
        fresh->configure(settings.core);
        // Insect snapshots are transient and require the same ordered IDs.
        if (fresh->restore(running->insects->snapshot()) && !last.empty()) {
            if (!fresh->setSpecies(last, error)) {
                return false;
            }
            for (const auto& [id, enabled] : flags.items()) {
                fresh->enableSpecies(id, enabled.get<bool>());
            }
        }
        running->species = fresh->species();
        running->looks.clear();
        for (const auto& entry : running->species) {
            running->looks.push_back(entry.look);
        }
        running->insects = std::move(fresh);
    }
    settings.species = std::move(flags);
    return true;
}

void saveFauna(Json& project) {
    project["fauna"] = encode(settings);
    if (!projectSpecies.empty()) {
        project["fauna"]["catalog"] = projectSpecies;
    }
    const Json habitats = habitatRegions().toJson();
    if (!habitats.empty()) {
        project["fauna"]["habitats"] = habitats;
    }
    const Json tags = scatterHabitatTagsJson();
    if (!tags.empty()) {
        project["fauna"]["habitat_tags"] = tags;
    }
}

bool loadFauna(const Json& project, std::string& error) {
    if (!project.is_object()) { error = "project: expected object"; return false; }
    Json section = project.contains("fauna") ? project.at("fauna") : Json::object();
    projectSpecies = Json::object();
    catalogRows = Json::object();
    catalogDefinitions = Json::object();
    speciesErrors.clear();
    ++catalogRevision;
    if (section.is_object() && section.contains("catalog")) {
        const auto& saved = section.at("catalog");
        if (!saved.is_object()) {
            error = "fauna.catalog: expected object";
            return false;
        }
        for (const auto& [group, entries] : saved.items()) {
            if ((group != "birds" && group != "fish" && group != "animals" && group != "insects") ||
                !entries.is_object()) {
                error = "fauna.catalog." + group + ": invalid group";
                return false;
            }
            for (const auto& [id, edit] : entries.items()) {
                if (!validSpeciesEdit(edit, id, error)) {
                    return false;
                }
            }
        }
        projectSpecies = saved;
        section.erase("catalog");
    }
    clearAlerts();
    clearAllScatterHabitatTags();
    if (section.is_object() && section.contains("habitat_tags")) {
        if (!loadScatterHabitatTags(section.at("habitat_tags"), error)) {
            return false;
        }
        section.erase("habitat_tags");
    }
    habitatRegions().clearAll();
    if (section.is_object() && section.contains("habitats")) {
        if (!habitatRegions().fromJson(section.at("habitats"), error)) {
            return false;
        }
        section.erase("habitats");
    }
    if (section.is_object()) section.erase("fish");
    if (section.is_object()) section.erase("birds");
    if (section.is_object()) section.erase("animals"); // loadAnimals() reads that part
    return apply(section, true, error);
}

void tickFauna(double dt, const HostInput& h) {
    if (!running) return;
    auto& r = *running;
    const auto& world = LiveWorld::worldState();
    r.jump |= world.clock.jumped;
    if (!(dt > 0) || !std::isfinite(dt)) return;
    const auto start = std::chrono::steady_clock::now();
    auto& in = r.input;
    in.clock = LiveWorld::calendarAt(world.clock, h.dayOrigin, h.yearOrigin);
    in.clock.jumped = r.jump;
    in.moon_light = h.moonLight;
    r.jump = false;
    in.viewer = {h.viewer, settings.ring, settings.limit};
    in.ledger = &world.ledger;
    if (!r.environment || r.world != h.world) {
        r.world = h.world;
        r.environment.emplace(h.world);
        in.environment = &*r.environment;
    }
    auto* p = h.scatter;
    if (p) p->update(in.viewer, world.ledger, in.clock, h.flowering);
    uint32_t known = p ? p->known_attractors : 0;
    if (h.lightsKnown) known |= kindBit(AttractorKind::Light);
    auto rev = p ? p->attractor_revision : 0;
    if (in.clock.jumped || p != r.publisher || rev != r.scatterRevision ||
        known != in.known_attractors || h.lightRevision != r.lightRevision) {
        r.points.clear();
        if (p && !p->points().empty()) r.points.assign(p->points().begin(), p->points().end());
        if (h.lightsKnown && !h.lights.empty())
            r.points.insert(r.points.end(), h.lights.begin(), h.lights.end());
        in.attractors = r.points;
        in.known_attractors = known;
        ++in.attractor_revision;
        r.scatterRevision = rev;
        r.lightRevision = h.lightRevision;
        r.publisher = p;
    }
    in.threats = h.threats;
    in.spawnFilter = h.spawnFilter;
    r.insects->advance(in);
    in.threats = {};
    in.spawnFilter = {};
    r.lastUs = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    rtperf::recordFast("fauna.insects.step", r.lastUs / 1000);
    r.maxUs = (std::max)(r.lastUs, r.maxUs);
}
} // namespace Fauna
