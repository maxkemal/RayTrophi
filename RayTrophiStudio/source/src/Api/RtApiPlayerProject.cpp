#include "Api/RtApiProject.h"
#include "Core/FastEmbeddedTextureCache.h"
#include "Core/MappedReadOnlyFile.h"
#include "../Game/VfxDependencies.h"
#include "PlayerTextureBin.h"
#include "ProjectManager.h"
#include "TextureBakeService.h"
#include "globals.h"
#include "../Utils/TextureCacheStore.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace rtapi {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Roles = std::map<std::string, std::set<TextureType>>;
using Mapping = RayTrophi::Core::MappedReadOnlyFile;

fs::path playerPathFromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

fs::path sidecar(fs::path path, const char* suffix) {
    path += suffix;
    return path;
}

Json readDocument(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Save the source RTP and its sidecars before exporting.");
    }
    auto doc = Json::parse(input, nullptr, false);
    if (!doc.is_object()) {
        throw std::runtime_error("Invalid RTP or shared manifest.");
    }
    return doc;
}

void writeDocument(const fs::path& path, const Json& doc) {
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output << doc.dump();
    output.close();
}

void keepOtherUses(const Json& value, Roles& roles) {
    if (value.is_string()) {
        const auto it = roles.find(value.get_ref<const std::string&>());
        if (it != roles.end()) {
            it->second.insert(TextureType::Unknown);
        }
    } else if (value.is_structured()) {
        for (const auto& child : value) {
            keepOtherUses(child, roles);
        }
    }
}

Roles collectRoles(const Json& root, Json& shared) {
    static const std::map<std::string, TextureType> slots = {
        {"albedoProperty", TextureType::Albedo}, {"normalProperty", TextureType::Normal},
        {"roughnessProperty", TextureType::Roughness}, {"metallicProperty", TextureType::Metallic},
        {"opacityProperty", TextureType::Opacity}, {"emissionProperty", TextureType::Emission},
        {"transmissionProperty", TextureType::Transmission}, {"specularProperty", TextureType::Specular}
    };
    Roles roles;
    if (!shared.contains("materials") || !shared["materials"].is_object() ||
        !shared["materials"].contains("materials") ||
        !shared["materials"]["materials"].is_array()) {
        throw std::runtime_error("No saved material library available.");
    }
    const Json::json_pointer shelterPath("/world/atmosphere/clouds/shelter_material_id");
    const int shelter = root.contains(shelterPath) ? root.at(shelterPath).get<int>() : -1;
    for (auto& material : shared["materials"]["materials"]) {
        if (!material.is_object()) {
            continue;
        }
        // weather_shelter.glsl reads two height bytes and a blue validity byte.
        // An explicit selector keeps the full linear image even on earlier Players
        // with a cached BC4 variant. Only the exported manifest is changed.
        if (shelter >= 0 && material.value("id", -1) == shelter) {
            material["roughnessTexChannel"] = 1;
        }
        for (auto it = material.begin(); it != material.end(); ++it) {
            const auto& prop = it.value();
            if (!prop.is_object() || !prop.contains("texture") || !prop["texture"].is_string()) {
                continue;
            }
            const auto slot = slots.find(it.key());
            auto role = slot == slots.end() ? TextureType::Unknown : slot->second;
            if ((role == TextureType::Roughness && material.contains("roughnessTexChannel") &&
                 material["roughnessTexChannel"] != 0) ||
                (role == TextureType::Metallic && material.contains("metallicTexChannel") &&
                 material["metallicTexChannel"] != 0)) {
                role = TextureType::Unknown;
            }
            roles[prop["texture"].get<std::string>()].insert(role);
        }
    }
    // Material graphs, paint layers, hair and other non-material consumers can
    // require channels discarded by BC4/5. Preserve their original bytes.
    keepOtherUses(root, roles);
    return roles;
}

struct Stats {
    size_t packed = 0;
    size_t retained = 0;
    size_t duplicates = 0;
    uint64_t bytes = 0;
};

Stats rewriteBin(const fs::path& source, const fs::path& destination,
                 const Json& root, Json& shared) {
    Mapping bin;
    if (!bin.open(source) || !shared.contains("textures") || !shared["textures"].is_array()) {
        throw std::runtime_error("Missing project BIN or texture manifest.");
    }
    auto& entries = shared["textures"];
    std::map<uint64_t, uint64_t> ranges;
    std::set<std::string> names;
    for (const auto& entry : entries) {
        if (!entry.is_object() || !entry.contains("mode") || entry["mode"] != "embed" ||
            !entry.contains("original_name") || !entry["original_name"].is_string() ||
            !entry.contains("offset") || !entry["offset"].is_number_unsigned() ||
            !entry.contains("size") || !entry["size"].is_number_unsigned()) {
            throw std::runtime_error("Save the source with Embedded textures before exporting.");
        }
        const auto name = entry["original_name"].get<std::string>();
        const auto offset = entry["offset"].get<uint64_t>();
        const auto length = entry["size"].get<uint64_t>();
        if (name.empty() || !names.insert(name).second || !length || length > INT_MAX ||
            offset > bin.size() || length > bin.size() - offset ||
            !ranges.emplace(offset, length).second) {
            throw std::runtime_error("Ambiguous embedded texture or invalid BIN range.");
        }
    }
    if (ranges.empty()) {
        throw std::runtime_error("No embedded textures to package. Use the standard RTP.");
    }
    // The current writer emits textures last. Never discard gaps or move
    // geometry, animation or other binary sections with unknown references.
    const auto prefix = ranges.begin()->first;
    uint64_t cursor = prefix;
    for (const auto& [offset, length] : ranges) {
        if (offset != cursor) {
            throw std::runtime_error("Unsupported BIN texture layout. Save the project again.");
        }
        cursor += length;
    }
    if (cursor != bin.size()) {
        throw std::runtime_error("Textures must form the final BIN section.");
    }

    const auto roles = collectRoles(root, shared);
    std::ofstream output(destination, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(bin.data(), static_cast<std::streamsize>(prefix));
    Stats stats;
    stats.bytes = prefix;
    std::map<std::string, uint64_t> offsets;
    for (auto& entry : entries) {
        const auto name = entry["original_name"].get<std::string>();
        const char* data = bin.data() + entry["offset"].get<uint64_t>();
        size_t length = entry["size"].get<size_t>();
        const auto usage = roles.find(name);
        std::vector<uint8_t> packed;
        if (usage != roles.end() && !usage->second.count(TextureType::Unknown) &&
            entry.contains("format") && (entry["format"] == ".png" ||
            entry["format"] == ".jpg" || entry["format"] == ".jpeg")) {
            auto tex = RayTrophi::Core::decodeTextureFromMemoryFast(
                data, length, *usage->second.begin(), name);
            if (tex) {
                packed = PlayerTextureBin::pack(*tex, usage->second);
                if (!packed.empty()) {
                    entry["width"] = tex->width;
                    entry["height"] = tex->height;
                    entry["format"] = ".rtdds";
                    data = reinterpret_cast<const char*>(packed.data());
                    length = packed.size();
                }
            }
        }
        if (packed.empty()) {
            ++stats.retained;
        } else {
            ++stats.packed;
        }
        TextureCacheStore::Sha256 hash;
        hash.add(data, length);
        const auto [it, inserted] = offsets.emplace(hash.finish(), stats.bytes);
        entry["offset"] = it->second;
        entry["size"] = length;
        if (inserted) {
            output.write(data, static_cast<std::streamsize>(length));
            stats.bytes += length;
        } else {
            ++stats.duplicates;
        }
    }
    output.close();
    if (!stats.packed) {
        throw std::runtime_error("No matching DDS found. Run Bake Texture Cache first.");
    }
    return stats;
}

std::set<fs::path> dependencyPaths(const Json& root) {
    std::set<fs::path> copied;
    const auto copy = [&](const Json& object, const char* key) {
        if (!object.is_object() || !object.contains(key) || !object[key].is_string()) {
            return;
        }
        const auto value = object[key].get<std::string>();
        if (value.empty()) {
            return;
        }
        if (std::strcmp(key, "cache_asset") == 0 &&
            !Game::TransientVfx::validAssetPath(value)) {
            throw std::runtime_error("Player VFX dependency must be a valid project-relative "
                                     "fx/*.rtvfx path: " + value);
        }
        const auto path = playerPathFromUtf8(value).lexically_normal();
        if (path.has_root_path() || path.empty() || *path.begin() == ".." ||
            value.find(':') != std::string::npos || value.find('\0') != std::string::npos) {
            throw std::runtime_error("Player dependency must be project-relative: " + value);
        }
        copied.insert(path);
    };
    if (root.contains("audio") && root["audio"].contains("assets")) {
        for (const auto& asset : root["audio"]["assets"]) {
            copy(asset, "path");
        }
    }
    if (root.contains("world")) {
        const auto& world = root["world"];
        copy(world, "hdri_path");
        if (world.contains("advanced")) {
            copy(world["advanced"], "env_overlay_path");
        }
    }
    if (root.contains("terrain_system") && root["terrain_system"].contains("terrains")) {
        for (const auto& terrain : root["terrain_system"]["terrains"]) {
            copy(terrain, "splatmap_file");
            if (terrain.contains("heightmap")) {
                for (const char* key : {"binary_file", "source_binary_file", "file"}) {
                    copy(terrain["heightmap"], key);
                }
            }
        }
    }
    if (root.contains("game_design")) {
        const auto& game = root["game_design"];
        const auto collectVfx = [&](const auto& visit, const Json& item) -> void {
            if (item.is_object() && item.contains("type") && item["type"] == "vfx.spawn") {
                copy(item, "cache_asset");
            }
            if (item.is_structured()) {
                for (const auto& child : item) {
                    visit(visit, child);
                }
            }
        };
        collectVfx(collectVfx, game);
        if (game.contains("hud")) {
            for (const auto& widget : game["hud"]) {
                copy(widget, "icon");
                copy(widget, "empty_icon");
            }
        }
        if (game.contains("dynamic_textures")) {
            for (const auto& display : game["dynamic_textures"]) {
                copy(display, "path");
                if (display.contains("paths") && display["paths"].is_array()) {
                    for (const auto& frame : display["paths"]) {
                        copy(Json{{"path", frame}}, "path");
                    }
                }
            }
        }
    }
    return copied;
}

// Keep the old entry point unavailable while its sidecars change. All moves
// stay on the destination volume. Roll back in reverse order, restoring RTP last.
struct ExportFiles {
    struct Item {
        fs::path target;
        fs::path pending;
        fs::path backup;
        bool replace = false;
        bool saved = false;
        bool installed = false;
    };

    fs::path staging;
    fs::path folder;
    std::set<fs::path> owned;
    std::map<fs::path, fs::file_time_type> previousTimes;
    std::vector<Item> items;
    bool preserve = false;

    ExportFiles(const fs::path& target, bool overwrite) : folder(target.parent_path()) {
        const auto bin = sidecar(target, ".bin");
        const auto shared = sidecar(target, ".shared");
        if (fs::exists(sidecar(target, ".aux.json"))) {
            throw std::runtime_error("Destination has an auxiliary file. Choose another RTP.");
        }
        if (fs::exists(target)) {
            if (!overwrite) {
                throw std::runtime_error("Player project exists. Confirm overwrite or choose another RTP.");
            }
            const auto timestamp = fs::last_write_time(target);
            const auto previous = readDocument(target);
            if (previous.value("player_texture_package", 0) != 1 ||
                !fs::is_regular_file(bin) || !fs::is_regular_file(shared)) {
                throw std::runtime_error("Only a complete Player package can be replaced.");
            }
            owned = dependencyPaths(previous);
            owned.insert(target.filename());
            owned.insert(bin.filename());
            owned.insert(shared.filename());
            previousTimes.emplace(target, timestamp);
            previousTimes.emplace(bin, fs::last_write_time(bin));
            previousTimes.emplace(shared, fs::last_write_time(shared));
        } else if (fs::exists(bin) || fs::exists(shared)) {
            throw std::runtime_error("Destination has orphaned sidecars. Choose another RTP.");
        }
        fs::create_directories(folder);
        staging = folder / (L".rt-player-" + std::to_wstring(GetCurrentProcessId()) +
                            L"-" + std::to_wstring(GetTickCount64()));
        if (!fs::create_directory(staging)) {
            throw std::runtime_error("Cannot create a private export folder.");
        }
    }

    ~ExportFiles() {
        if (!preserve) {
            std::error_code ignored;
            fs::remove_all(staging, ignored);
        }
    }

    fs::path add(const fs::path& relative) {
        const auto target = folder / relative;
        const auto parent = fs::weakly_canonical(target.parent_path());
        const auto inside = parent.lexically_relative(fs::canonical(folder));
        if (inside.empty() || *inside.begin() == "..") {
            throw std::runtime_error("Player dependency escapes the destination folder.");
        }
        const bool replace = fs::exists(target);
        if (replace && (!owned.count(relative) || !fs::is_regular_file(target) ||
                        fs::is_symlink(target))) {
            throw std::runtime_error("Destination file is not owned by this Player package: " +
                                     relative.string());
        }
        const auto path = staging / "new" / relative;
        const auto backup = staging / "old" / relative;
        fs::create_directories(path.parent_path());
        if (replace) {
            previousTimes.emplace(target, fs::last_write_time(target));
            fs::create_directories(backup.parent_path());
        }
        items.push_back({target, path, backup, replace});
        return path;
    }

    static bool moveFile(const fs::path& from, const fs::path& to) {
        return MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH) != 0;
    }

    void publish() {
        for (const auto& [path, timestamp] : previousTimes) {
            if (!fs::is_regular_file(path) || fs::is_symlink(path) ||
                fs::last_write_time(path) != timestamp) {
                throw std::runtime_error("Destination changed during export. Please retry.");
            }
        }
        try {
            for (auto it = items.rbegin(); it != items.rend(); ++it) {
                if (it->replace) {
                    if (!moveFile(it->target, it->backup)) {
                        throw std::runtime_error("Cannot replace " + it->target.string() +
                                                 ". Close the Player and check write access.");
                    }
                    it->saved = true;
                }
            }
            for (auto& item : items) {
                if (!moveFile(item.pending, item.target)) {
                    throw std::runtime_error("Cannot publish " + item.target.string());
                }
                item.installed = true;
            }
        } catch (...) {
            for (auto it = items.rbegin(); it != items.rend(); ++it) {
                if (it->installed && !moveFile(it->target, it->pending)) {
                    preserve = true;
                }
            }
            for (const auto& item : items) {
                if (preserve && &item == &items.back()) {
                    break; // Do not expose an incomplete package after failed recovery.
                }
                if (item.saved && !moveFile(item.backup, item.target)) {
                    preserve = true;
                }
            }
            if (preserve) {
                throw std::runtime_error("Recovery incomplete. Backup folder: " + staging.string());
            }
            throw;
        }
    }
};

void copyDependencies(const Json& root, const fs::path& source, ExportFiles& output) {
    if (root.contains("game_design")) {
        Game::VfxDependencies::verify(root.at("game_design"), source);
    }
    if (fs::equivalent(source, output.folder)) {
        return;
    }
    for (const auto& path : dependencyPaths(root)) {
        const auto input = source / path;
        if (!fs::is_regular_file(input)) {
            throw std::runtime_error("Missing Player dependency: " + path.string());
        }
        const auto relative = fs::canonical(input).lexically_relative(fs::canonical(source));
        if (relative.empty() || *relative.begin() == "..") {
            throw std::runtime_error("Dependency points outside project: " + path.string());
        }
        fs::copy_file(input, output.add(path));
    }
}

std::future<Result> menuExport;

Result prepareExport(std::string& current) {
    auto& manager = ProjectManager::getInstance();
    if (menuExport.valid()) {
        return Result::fail("A Player export is already running.");
    }
    if (TextureBakeService::locked() || TextureBakeService::status().running) {
        return Result::fail("Stop Playtest and wait for scene setup and texture baking.");
    }
    current = manager.getCurrentFilePath();
    if (current.empty() || manager.hasUnsavedChanges()) {
        return Result::fail("Save the source project before exporting a Player copy.");
    }
    return Result::success();
}

Result exportSnapshot(const std::string& current, const std::string& filepath, bool overwrite) {
    try {
        const auto source = fs::absolute(playerPathFromUtf8(current)).lexically_normal();
        const auto target = fs::absolute(playerPathFromUtf8(filepath)).lexically_normal();
        if (filepath.empty() || filepath.find('\0') != std::string::npos ||
            _wcsicmp(target.extension().c_str(), L".rtp") != 0 ||
            (fs::exists(target) && fs::equivalent(source, target))) {
            return Result::fail("Choose a separate .rtp destination for the Player project.");
        }
        const auto version = [&]() {
            return std::array<fs::file_time_type, 3>{
                fs::last_write_time(source), fs::last_write_time(sidecar(source, ".bin")),
                fs::last_write_time(sidecar(source, ".shared"))};
        };
        const auto original = version();
        auto root = readDocument(source);
        auto shared = readDocument(sidecar(source, ".shared"));
        if (root.contains("player_texture_package")) {
            return Result::fail("Select the editable source RTP.");
        }
        ExportFiles files(target, overwrite);
        const auto filename = target.filename();
        const auto binPath = files.add(sidecar(filename, ".bin"));
        const auto stats = rewriteBin(sidecar(source, ".bin"), binPath, root, shared);
        {
            Mapping mapped;
            if (!mapped.open(binPath) ||
                !PlayerTextureBin::validate(shared, mapped.data(), mapped.size())) {
                return Result::fail("Player BIN verification failed.");
            }
        }
        root["player_texture_package"] = 1;
        copyDependencies(root, source.parent_path(), files);
        writeDocument(files.add(sidecar(filename, ".shared")), shared);
        writeDocument(files.add(filename), root);
        if (version() != original) {
            return Result::fail("The saved project changed during export. Please retry.");
        }
        files.publish();
        SCENE_LOG_INFO("[PlayerPackage] DDS records=" + std::to_string(stats.packed) +
                       " source=" + std::to_string(stats.retained) +
                       " deduplicated=" + std::to_string(stats.duplicates) +
                       " BIN bytes=" + std::to_string(stats.bytes));
        return Result::success();
    } catch (const std::exception& e) {
        return Result::fail(std::string("Player export failed. ") + e.what());
    }
}
} // namespace

Result savePlayerProject(const std::string& filepath, bool overwrite) {
    std::string current;
    const auto ready = prepareExport(current);
    return ready ? exportSnapshot(current, filepath, overwrite) : ready;
}

Result beginPlayerProjectSave(const std::string& filepath) {
    std::string current;
    const auto ready = prepareExport(current);
    if (!ready) {
        return ready;
    }
    try {
        menuExport = std::async(std::launch::async, exportSnapshot, current, filepath, true);
        return Result::success();
    } catch (const std::exception& e) {
        return Result::fail(e.what());
    }
}

bool playerProjectSaveRunning() {
    return menuExport.valid();
}

std::optional<Result> pollPlayerProjectSave() {
    if (menuExport.valid() &&
        menuExport.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        return menuExport.get();
    }
    return std::nullopt;
}
} // namespace rtapi
