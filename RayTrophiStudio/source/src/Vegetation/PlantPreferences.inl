// Included by RtApiVegetation.cpp. Store UI preferences separately from project and draft.
namespace {
json catalogDefaults() {
    return {{"grid", true}, {"category", "all"}, {"sort", "catalog"},
            {"favorites_only", false}, {"height_em", 15.0}, {"favorites", json::array()}};
}

Result validateCatalogPreferences(const json& patch, json& next, json& out) {
    if (!patch.is_object()) {
        return refuse("patch", "expected an object", out);
    }
    for (const auto& [key, value] : patch.items()) {
        if (key == "grid" || key == "favorites_only") {
            if (!value.is_boolean()) {
                return refuse(key, "expected true or false", out);
            }
        } else if (key == "category" || key == "sort") {
            if (!value.is_string()) {
                return refuse(key, "expected text", out);
            }
        } else if (key == "height_em") {
            if (!value.is_number() || !std::isfinite(value.get<double>()) ||
                value < 5 || value > 48) {
                return refuse(key, "expected 5 to 48 font heights", out);
            }
        } else if (key == "favorites") {
            if (!value.is_array()) {
                return refuse(key, "expected a list of plant names", out);
            }
            const auto& names = Vegetation::catalogNames();
            std::set<std::string> seen;
            for (const auto& item : value) {
                if (!item.is_string() || !seen.insert(item.get<std::string>()).second ||
                    std::find(names.begin(), names.end(), item.get<std::string>()) == names.end()) {
                    return refuse(key, "use unique names from vegetation.species", out);
                }
            }
        } else {
            return refuse(key, "unknown catalog preference", out);
        }
        next[key] = value;
    }
    if (patch.contains("sort") || patch.contains("category")) {
        json check;
        const auto result = vegetationSpecies(check, "", next.at("category").get<std::string>(),
                                               next.at("sort").get<std::string>());
        if (!result.ok) {
            out = std::move(check);
            return result;
        }
    }
    return Result::success();
}
} // namespace

Result vegetationCatalogPreferences(const json& patch, json& out) {
    static std::mutex lock;
    static json current;
    static std::filesystem::path path;
    std::lock_guard guard(lock);
    if (current.is_null()) {
        char* folder = SDL_GetPrefPath("RayTrophi", "Studio");
        if (folder) {
            const std::u8string utf8(folder, folder + std::char_traits<char>::length(folder));
            path = std::filesystem::path(utf8) / "vegetation-library.json";
            SDL_free(folder);
        }
        current = catalogDefaults();
        std::ifstream input(path, std::ios::binary);
        if (input) {
            const auto saved = json::parse(input, nullptr, false);
            if (saved.is_object()) {
                for (const auto& [field, value] : saved.items()) {
                    auto trial = current;
                    json ignored;
                    if (validateCatalogPreferences({{field, value}}, trial, ignored).ok) {
                        current = std::move(trial);
                    }
                }
            }
        }
    }
    if (patch.is_object() && patch.empty()) {
        out = current;
        return Result::success();
    }
    auto next = current;
    auto result = validateCatalogPreferences(patch, next, out);
    if (!result.ok) {
        return result;
    }
    if (next != current) {
        if (path.empty()) {
            return Result::fail("Cannot access Studio preferences.");
        }
        auto temp = path;
        temp += ".tmp";
        std::ofstream file(temp, std::ios::binary | std::ios::trunc);
        file << next.dump(2);
        file.close();
        if (!file) {
            return Result::fail("Cannot write catalog preferences. Check the Studio profile folder.");
        }
        std::error_code ec;
        std::filesystem::rename(temp, path, ec);
        if (ec) {
            return Result::fail("Cannot replace catalog preferences. " + ec.message());
        }
        current = std::move(next);
    }
    out = current;
    return Result::success();
}
