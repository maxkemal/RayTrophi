#pragma once
// Included in RtApiVegetation.cpp after the shared recipe and preset validators.
namespace recovery {
std::mutex library;
constexpr const char* parts[] = {".recipe.json", ".asset.json", ".jpg", ".glb"};

std::string utf8(const fs::path& path) {
    const auto bytes = path.generic_u8string();
    return std::string(bytes.begin(), bytes.end());
}

fs::path vault(const fs::path& directory) {
    if (directory.empty()) {
        throw std::runtime_error("Asset library unavailable. Restore its root and retry.");
    }
    // Keep installations and alternate asset libraries independent.
    uint64_t key = 14695981039346656037ull;
    for (auto c : directory.lexically_normal().generic_u8string()) {
        key = (key ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    }
    char* raw = SDL_GetPrefPath("RayTrophi", "RayTrophiStudio");
    if (!raw) {
        throw std::runtime_error("Cannot access the user recipe backup folder.");
    }
    const std::string path(raw);
    SDL_free(raw);
    const std::u8string utf8Path(path.begin(), path.end());
    return fs::path(utf8Path) / "VegetationBackups" / std::to_string(key);
}

bool present(const fs::path& path) {
    const auto status = fs::symlink_status(path);
    if (!fs::exists(status)) {
        return false;
    }
    if (!fs::is_regular_file(status)) {
        throw std::runtime_error("Expected a regular file. Check links and permissions.");
    }
    return true;
}

json document(const fs::path& path) {
    if (!present(path) || fs::file_size(path) > 1024 * 1024) {
        throw std::runtime_error("Missing recipe or document larger than 1 MiB.");
    }
    const auto value = readJson(path);
    if (!value.is_object()) {
        throw std::runtime_error("Damaged JSON. Inspect the original and its backup.");
    }
    return value;
}

// A private staging directory prevents races with shared .tmp names. Cleanup
// only touches files directly created by this job, never a library subtree.
struct Stage {
    fs::path dir;
    explicit Stage(const fs::path& parent) {
        fs::create_directories(parent);
        std::random_device random;
        dir = parent / (".plant-stage-" + std::to_string(random()));
        if (!fs::create_directory(dir)) {
            throw std::runtime_error("Cannot stage plant files. Retry the scan.");
        }
    }
    ~Stage() {
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_regular_file(ec)) {
                fs::remove(it->path(), ec);
            }
        }
        fs::remove(dir, ec);
    }
};

void archive(const fs::path& path, const json& value, bool replace = false) {
    Stage stage(path.parent_path());
    const auto temp = stage.dir / "recipe";
    std::ofstream file(temp, std::ios::binary);
    // Presets must stay within the reader's 64 KiB limit after restoration.
    file << value.dump() << '\n';
    file.close();
    if (!file) {
        throw std::runtime_error("Recipe backup failed. Check free space.");
    }
    if (present(path)) {
        if (document(path) == value) {
            return;
        }
        if (!replace) {
            throw std::runtime_error("Recipe differs from backup. Check both versions.");
        }
        auto previous = path;
        previous += ".previous";
        (void)present(previous);
        const auto old = stage.dir / "previous";
        fs::copy_file(path, old);
        fs::rename(old, previous);
    }
    fs::rename(temp, path);
}

void install(const fs::path& source, const fs::path& target) {
    // create_hard_link fails if a file appeared since the scan. FAT/exFAT
    // falls back to exclusive copy. Neither path replaces a surviving file.
    std::error_code ec;
    fs::create_hard_link(source, target, ec);
    if (ec) {
        fs::copy_file(source, target, fs::copy_options::none);
    }
}

bool sameBytes(const fs::path& a, const fs::path& b) {
    if (fs::file_size(a) != fs::file_size(b)) {
        return false;
    }
    std::ifstream left(a, std::ios::binary), right(b, std::ios::binary);
    std::array<char, 32768> x{}, y{};
    while (left && right) {
        left.read(x.data(), x.size());
        right.read(y.data(), y.size());
        if (left.gcount() != right.gcount() ||
            !std::equal(x.begin(), x.begin() + left.gcount(), y.begin())) {
            return false;
        }
    }
    return left.eof() && right.eof() && !left.bad() && !right.bad();
}

struct Scan {
    fs::path dir;
    fs::path backup;
    bool dry;
    const std::atomic<bool>* cancel;
    json& out;

    bool stopped() const {
        return cancel && cancel->load();
    }

    void plant(const std::string& stem) {
        const auto local = dir / (stem + ".recipe.json");
        const auto copy = backup / local.filename();
        const bool saved = present(copy);
        const bool hasRecipe = present(local);
        const auto doc = document(hasRecipe ? local : copy);
        if (saved && hasRecipe && document(copy) != doc) {
            throw std::runtime_error("Recipe and backup differ. Review before restoring.");
        }
        const auto name = text(doc, "name");
        if (!doc.contains("format") || doc.at("format") != 1 || name.empty() ||
            Vegetation::assetStem(name) != stem || !doc.contains("recipe") ||
            !doc.at("recipe").is_object()) {
            throw std::runtime_error("Invalid format, name or recipe.");
        }
        const auto& params = doc.at("recipe");
        const auto species = text(params, "species");
        if (text(doc, "generator") != Vegetation::generatorFor(species)) {
            throw std::runtime_error("Generator version changed. Keep the original mesh.");
        }
        std::vector<std::string> missing;
        for (const auto* suffix : parts) {
            if (!present(dir / (stem + suffix))) {
                missing.emplace_back(suffix);
            }
        }
        const auto metadata = dir / (stem + ".asset.json");
        if (present(metadata)) {
            const auto meta = document(metadata);
            if (text(meta, "source") != "vegetation-studio" ||
                text(meta, "entry") != stem + ".glb" || text(meta, "name") != name) {
                throw std::runtime_error("Existing metadata belongs to a different asset.");
            }
        }
        if (saved && missing.empty()) {
            return;
        }
        Vegetation::Recipe recipe;
        json why;
        const auto checked = resolve(species, params, recipe, why);
        if (!checked.ok) {
            throw std::runtime_error(checked.error);
        }
        if (recipeJson(recipe) != params) {
            throw std::runtime_error("Recipe requires conversion. Check parameter ranges and version.");
        }
        if (!saved && !dry) {
            archive(copy, doc);
            out["backed_up"].push_back(stem);
        }
        if (missing.empty()) {
            return;
        }
        if (dry) {
            out["pending"].push_back(stem);
            return;
        }
        Stage stage(dir);
        const auto model = Vegetation::build(recipe, cancel);
        if (stopped()) {
            return;
        }
        Vegetation::AssetRequest target{stage.dir, name, stem, false};
        const auto info = Vegetation::writeAsset(model, target);
        if (!info.ok()) {
            throw std::runtime_error(info.error);
        }
        const auto mesh = dir / (stem + ".glb");
        if (present(mesh) && !sameBytes(mesh, info.path)) {
            throw std::runtime_error("GLB differs from regenerated mesh. Existing files kept.");
        }
        if (stopped()) {
            return;
        }
        for (const auto& suffix : missing) {
            const auto file = stem + suffix;
            if (suffix == ".recipe.json") {
                // Never hard-link the independent backup to an editable sidecar.
                fs::copy_file(copy, stage.dir / "original.json");
                install(stage.dir / "original.json", dir / file);
            } else {
                install(stage.dir / file, dir / file);
            }
            ++writes;
        }
        out["repaired"].push_back(stem);
    }

    size_t writes = 0;

    void preset(const std::string& file) {
        const auto local = presetFolder() / file;
        const auto copy = backup / "presets" / file;
        const bool exists = present(local);
        json doc, why;
        const auto status = readPreset(exists ? local : copy, doc, why);
        if (!status.ok) {
            throw std::runtime_error(status.error);
        }
        if (!exists) {
            if (!dry) {
                Stage stage(local.parent_path());
                fs::copy_file(copy, stage.dir / file);
                install(stage.dir / file, local);
                ++writes;
            }
            out[dry ? "pending" : "repaired"].push_back(file);
        } else if (!present(copy)) {
            if (!dry) {
                archive(copy, doc);
                out["backed_up"].push_back(file);
            }
        } else if (document(copy) != doc) {
            throw std::runtime_error("Preset differs from backup. Both kept.");
        }
    }

    void run(const std::string& asset) {
        std::set<std::string> names, presets;
        if (!asset.empty()) {
            names.insert(asset);
        } else {
            for (const auto& path : {dir, backup, presetFolder(), backup / "presets"}) {
                if (!fs::exists(path)) {
                    continue;
                }
                if (!fs::is_directory(fs::symlink_status(path))) {
                    throw std::runtime_error("Expected a regular plant directory.");
                }
                const bool isPreset = path.filename() == "presets";
                for (const auto& entry : fs::directory_iterator(path)) {
                    if (stopped()) {
                        return;
                    }
                    const auto file = utf8(entry.path().filename());
                    if (isPreset && file.size() > 11 && file.rfind("plant-", 0) == 0 &&
                        file.substr(file.size() - 5) == ".json" &&
                        validPresetName(file.substr(6, file.size() - 11))) {
                        presets.insert(file);
                    } else if (!isPreset && file.size() > 12 &&
                               file.substr(file.size() - 12) == ".recipe.json") {
                        const auto stem = file.substr(0, file.size() - 12);
                        if (Vegetation::assetStem(stem) == stem) {
                            names.insert(stem);
                        }
                    }
                }
            }
        }
        for (const auto* group : {&names, &presets}) {
            for (const auto& key : *group) {
                if (stopped()) {
                    return;
                }
                try {
                    if (group == &names) {
                        plant(key);
                    } else {
                        preset(key);
                    }
                } catch (const std::exception& error) {
                    out["errors"].push_back({{"asset", key}, {"error", error.what()}});
                }
            }
        }
    }
};
} // namespace recovery

Result vegetationRepair(const json& request, json& out, const std::atomic<bool>* cancel) {
    if (!request.is_object() || (request.contains("asset") && !request.at("asset").is_string())) {
        return refuse("asset", "expected a generated stem", out);
    }
    if (request.contains("dry_run") && !request.at("dry_run").is_boolean()) {
        return refuse("dry_run", "expected a boolean", out);
    }
    const auto stem = text(request, "asset");
    if (!stem.empty() && stem != Vegetation::assetStem(stem)) {
        return refuse("asset", "use the file stem without a path or extension", out);
    }
    for (const auto& item : request.items()) {
        if (item.key() != "asset" && item.key() != "dry_run") {
            return refuse(item.key(), "unknown recovery option", out);
        }
    }
    try {
        const std::lock_guard lock(recovery::library);
        const auto dir = folder();
        recovery::Scan scan{dir, recovery::vault(dir), request.value("dry_run", false), cancel, out};
        out = {{"repaired", json::array()}, {"pending", json::array()},
               {"backed_up", json::array()}, {"errors", json::array()},
               {"backup_directory", recovery::utf8(scan.backup)}};
        scan.run(stem);
        out["cancelled"] = scan.stopped();
        out["writes"] = scan.writes;
        return Result::success();
    } catch (const std::exception& error) {
        return Result::fail(error.what());
    }
}
