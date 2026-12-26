#include "SpeciesCatalog.h"
#include "SpeciesFiles.h"
#include "Api/RtApiFauna.h"
#include "Fauna/AnimalWorld.h"
#include "Fauna/BirdWorld.h"
#include "Fauna/FishWorld.h"
#include "Fauna/InsectWorld.h"

namespace Fauna {
using Json = nlohmann::json;
using rtapi::Result;
namespace {
struct Group {
    const char* name;
    const char* prefix;
    bool (*refresh)(std::string&);
};

constexpr Group groups[] = {
    {"animals", "animal.", refreshAnimalCatalog},
    {"birds", "bird.", refreshBirdCatalog},
    {"fish", "fish.", refreshFishCatalog},
    {"insects", "insect.", refreshInsectCatalog}
};

const Group* findGroup(const Json& request) {
    if (request.is_object() && request.contains("group")) {
        for (const auto& g : groups) {
            if (request.at("group") == g.name) {
                return &g;
            }
        }
    }
    return nullptr;
}

Result edit(const Json& request, Json& out, bool remove) {
    const auto* g = findGroup(request);
    if (!g || !request.contains("id") || !request.at("id").is_string()) {
        return Result::fail("species: expected group and id");
    }
    const auto id = request.at("id").get<std::string>();
    if (!id.starts_with(g->prefix) || id.size() == std::char_traits<char>::length(g->prefix)) {
        return Result::fail("species.id: expected " + std::string(g->prefix) + "<name>");
    }
    Json patch = request;
    patch.erase("group");
    patch.erase("id");
    std::string error;
    if (!remove && !validSpeciesEdit(patch, id, error)) {
        return Result::fail(error);
    }
    Json next = projectSpecies;
    if (remove) {
        if (!patch.empty() || !next.contains(g->name) || !next.at(g->name).contains(id)) {
            return Result::fail("species_remove: expected an existing project override");
        }
        next[g->name].erase(id);
        if (next.at(g->name).empty()) {
            next.erase(g->name);
        }
    } else {
        next[g->name][id].update(patch);
    }
    projectSpecies.swap(next);
    if (!g->refresh(error)) {
        projectSpecies.swap(next);
        return Result::fail(error);
    }
    ++catalogRevision;
    out = {{"group", g->name}, {"id", id}, {"removed", remove},
           {"species", catalogRows.at(g->name)}};
    return Result::success();
}
} // namespace

Result readMissingCatalogs() {
    std::string error;
    auto scan = [&](const std::string& name, auto factory) {
        if (catalogRows.contains(name)) {
            return true;
        }
        auto world = factory();
        return readSpeciesFiles(name, *world, error);
    };
    if (!scan("animals", makeAnimalWorld) || !scan("birds", makeBirdWorld) ||
        !scan("fish", makeFishWorld) || !scan("insects", makeInsectWorld)) {
        return Result::fail(error);
    }
    return Result::success();
}

Result reloadCatalog(const Json& request, Json& out) {
    if (!request.is_object() || (!request.empty() && (request.size() != 1 || !findGroup(request)))) {
        return Result::fail("reload: expected optional group");
    }
    std::string error;
    for (const auto& g : groups) {
        if (!request.empty() && request.at("group") != g.name) {
            continue;
        }
        if (!g.refresh(error)) {
            return Result::fail(error);
        }
        ++catalogRevision;
    }
    return rtapi::faunaSpecies(out);
}
} // namespace Fauna

namespace rtapi {
Result faunaSpeciesSet(const nlohmann::json& request, nlohmann::json& out) {
    return Fauna::edit(request, out, false);
}

Result faunaSpeciesRemove(const nlohmann::json& request, nlohmann::json& out) {
    return Fauna::edit(request, out, true);
}

Result faunaReload(const nlohmann::json& request, nlohmann::json& out) {
    return Fauna::reloadCatalog(request, out);
}
} // namespace rtapi
