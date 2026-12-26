#pragma once

#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace Fauna {

// Main-thread project state. No authoring request writes into the installation directory.
inline std::map<std::string, std::vector<std::string>> speciesErrors;
inline nlohmann::json projectSpecies = nlohmann::json::object();
inline nlohmann::json catalogRows = nlohmann::json::object();
inline nlohmann::json catalogDefinitions = nlohmann::json::object();
inline uint64_t catalogRevision = 0;

inline bool validSpeciesEdit(const nlohmann::json& row, const std::string& id, std::string& error) {
    if (id.empty() || !row.is_object() || row.empty()) {
        error = "species: expected id and at least one field";
        return false;
    }
    for (const auto& [key, value] : row.items()) {
        if (key == "enabled" && value.is_boolean()) {
            continue;
        }
        if (key == "density" && value.is_number() && value >= 0 && value <= 10) {
            continue;
        }
        if (key == "definition" && value.is_object() && value.contains("id") &&
            value.at("id") == id) {
            continue;
        }
        error = "species." + id + "." + key + ": invalid value";
        return false;
    }
    return true;
}

template<class World>
bool readSpeciesFiles(const std::string& group, World& world, std::string& error,
                      bool strict = false, std::string* last = nullptr) {
    namespace fs = std::filesystem;
    using Json = nlohmann::json;
    std::error_code ec;
    fs::path root = fs::path("assets/fauna") / group;
    if (!fs::is_directory(root, ec)) {
        root = fs::path("RayTrophiStudio") / root;
    }
    std::vector<fs::path> files;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() == ".json") {
            files.push_back(it->path());
        }
    }
    if (ec || files.empty()) {
        error = group + ": cannot read " + root.string();
        return false;
    }
    std::sort(files.begin(), files.end());
    std::vector<std::string> errors;
    std::set<std::string> accepted;
    Json rows = Json::array();
    Json definitions = Json::object();
    const Json edits = projectSpecies.value(group, Json::object());
    auto add = [&](Json doc, const std::string& file, bool local) {
        std::string reason;
        try {
            if (!doc.is_object() || !doc.contains("id") || !doc["id"].is_string()) {
                reason = "invalid JSON or missing species.id";
            } else {
                const auto id = doc["id"].get<std::string>();
                const Json edit = edits.value(id, Json::object());
                if (accepted.contains(id)) {
                    reason = "duplicate species.id " + id;
                } else if (edit.contains("definition") && !local) {
                    reason = "project definition shadows installed species " + id;
                } else if (!edit.empty() && !validSpeciesEdit(edit, id, reason)) {
                    // Keep the field-specific diagnostic.
                } else {
                    const auto original = doc;
                    if (edit.contains("enabled")) {
                        doc["enabled"] = edit["enabled"];
                    }
                    const double factor = edit.value("density", 1.0);
                    if (group == "birds" || group == "fish") {
                        doc["catalog_density"] = factor;
                    } else if (edit.contains("density")) {
                        const char* key = group == "animals" ? "density_per_km2" : "density";
                        doc[key] = doc.at(key).get<double>() * factor;
                        if (factor == 0) {
                            doc["enabled"] = false;
                        }
                    }
                    const auto data = doc.dump();
                    if (world.setSpecies(data, reason)) {
                        accepted.insert(id);
                        definitions[id] = original;
                        rows.push_back({{"id", id}, {"name", doc.value("name", id)},
                            {"index", rows.size()}, {"enabled", doc.value("enabled", true)},
                            {"density", factor}, {"project", local}});
                        if (last) {
                            *last = data;
                        }
                        return true;
                    }
                }
            }
        } catch (const std::exception& ex) {
            reason = ex.what();
        }
        errors.push_back(file + ": " + reason);
        return false;
    };
    for (const auto& path : files) {
        std::ifstream stream(path, std::ios::binary);
        std::string data((std::istreambuf_iterator<char>(stream)), {});
        auto doc = Json::parse(data, nullptr, false);
        if (strict && doc.is_object() && doc.contains("id") && doc["id"].is_string() &&
            edits.contains(doc["id"].get<std::string>()) &&
            edits.at(doc["id"].get<std::string>()).contains("definition")) {
            error = "definition.id: installed species already exists";
            return false;
        }
        add(std::move(doc), path.filename().string(), false);
    }
    for (const auto& [id, edit] : edits.items()) {
        if (edit.contains("definition") && !add(edit["definition"], id, true) && strict) {
            error = errors.back();
            return false;
        }
        if (strict && !accepted.contains(id)) {
            error = group + "." + id + ": missing or invalid species";
            return false;
        }
    }
    speciesErrors[group] = std::move(errors);
    catalogRows[group] = std::move(rows);
    catalogDefinitions[group] = std::move(definitions);
    return true;
}

inline void appendSpeciesFlags(const char* group, nlohmann::json& out) {
    if (!catalogRows.contains(group)) {
        return;
    }
    auto flags = nlohmann::json::object();
    for (const auto& row : catalogRows.at(group)) {
        flags[row.at("id").get<std::string>()] = row.at("enabled");
    }
    out["species"] = std::move(flags);
}

// Stage a whole biome in one catalog pass. The project owns the flags, so RTP and
// subsequent single-species edits see the same overrides.
template<class World>
bool selectSpecies(const std::string& group, const nlohmann::json& flags, World& world,
                   std::string& error) {
    if (!flags.is_object()) {
        error = "species: expected object";
        return false;
    }
    auto next = projectSpecies;
    for (const auto& [id, enabled] : flags.items()) {
        if (!enabled.is_boolean() || id.empty()) {
            error = "species." + id + ": expected nonempty id and boolean";
            return false;
        }
        next[group][id]["enabled"] = enabled;
    }
    projectSpecies.swap(next);
    if (!readSpeciesFiles(group, world, error, true)) {
        projectSpecies.swap(next);
        return false;
    }
    ++catalogRevision;
    return true;
}

bool refreshBirdCatalog(std::string& error);
bool refreshFishCatalog(std::string& error);
bool refreshAnimalCatalog(std::string& error);
bool refreshInsectCatalog(std::string& error);
} // namespace Fauna
