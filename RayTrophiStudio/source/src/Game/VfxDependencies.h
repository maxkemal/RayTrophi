#pragma once

#include "Game/VfxAsset.h"
#include "globals.h"
#include <iterator>
#include <stdexcept>

namespace Game::VfxDependencies {
namespace fs = std::filesystem;
using Json = nlohmann::json;

inline void checkFile(const fs::path& file, const std::string& kind) {
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    TransientVfx::Asset clip;
    if (const auto error = TransientVfx::readAsset(input, clip)) {
        throw std::runtime_error(file.string() + " " + error);
    }
    if (clip.metadata.at("kind") != kind) {
        throw std::runtime_error("vfx_asset_kind_mismatch " + file.string());
    }
#ifndef __ANDROID__
    if (clip.stream) {
        std::vector<uint8_t> data;
        uint32_t count = 0;
        for (uint32_t frame = 0; frame < clip.frames; ++frame) {
            if (auto error = TransientVfx::readStreamFrame(clip, frame, data, count)) {
                throw std::runtime_error(file.string() + " " + error);
            }
        }
    }
#endif
}

inline void collect(const Json& doc, std::map<std::string, std::string>& clips) {
    if (doc.is_object() && doc.contains("cache_asset") && doc.contains("type") &&
        doc.at("type") == "vfx.spawn") {
        const auto path = doc.at("cache_asset").get<std::string>();
        const auto kind = doc.at("kind").get<std::string>();
        if (!TransientVfx::validAssetPath(path) ||
            (clips.count(path) && clips.at(path) != kind)) {
            throw std::runtime_error("Invalid VFX dependency " + path);
        }
        clips[path] = kind;
    }
    if (doc.is_structured()) {
        for (const auto& child : doc) {
            collect(child, clips);
        }
    }
}

inline void verify(const Json& design, const fs::path& source, const fs::path& target = {}) {
#ifndef __ANDROID__
    std::map<std::string, std::string> clips;
    collect(design, clips);
    if (clips.empty()) {
        return;
    }
    if (source.empty()) {
        throw std::runtime_error("Save the project before linking VFX clips.");
    }
    const auto root = fs::canonical(source);
    for (const auto& [name, kind] : clips) {
        const auto file = fs::canonical(root / name);
        if (file != root / name || !fs::is_regular_file(file)) {
            throw std::runtime_error("VFX path escapes project " + name);
        }
        checkFile(file, kind);
    }
    if (target.empty() || fs::equivalent(root, target)) {
        return;
    }
    const auto dest = fs::canonical(target);
    std::vector<fs::path> created;
    try {
        for (const auto& [name, kind] : clips) {
            auto parent = dest;
            const auto relative = fs::path(name).parent_path();
            for (const auto& part : relative) {
                parent /= part;
                fs::create_directory(parent);
                if (fs::canonical(parent) != parent) {
                    throw std::runtime_error("Invalid VFX destination " + name);
                }
            }
            const auto file = dest / name;
            if (fs::exists(file)) {
                if (fs::canonical(file) != file || !fs::is_regular_file(file) ||
                    fs::file_size(root / name) != fs::file_size(file)) {
                    throw std::runtime_error("VFX destination conflict " + name);
                }
                std::ifstream a(root / name, std::ios::binary), b(file, std::ios::binary);
                if (!a || !b || !std::equal(std::istreambuf_iterator<char>(a),
                    std::istreambuf_iterator<char>(), std::istreambuf_iterator<char>(b),
                    std::istreambuf_iterator<char>())) {
                    throw std::runtime_error("VFX destination conflict " + name);
                }
            } else {
                fs::copy_file(root / name, file);
                created.push_back(file);
            }
        }
    } catch (...) {
        std::error_code ec;
        for (const auto& file : created) {
            fs::remove(file, ec);
        }
        throw;
    }
#endif
}

inline bool preflight(const Json& design, const std::string& project,
                      const std::string& destination = {}) {
    try {
        const auto folder = [](const std::string& path) {
            return fs::absolute(AppRuntime::projectPathFromUtf8(path)).parent_path();
        };
        verify(design, folder(project.empty() ? destination : project),
               destination.empty() ? fs::path{} : folder(destination));
        return true;
    } catch (const std::exception& e) {
        SCENE_LOG_ERROR(std::string("VFX project dependency: ") + e.what());
        return false;
    }
}
} // namespace Game::VfxDependencies
