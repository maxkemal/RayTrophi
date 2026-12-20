#pragma once

#include "Api/RtApiProject.h"
#include "Core/RuntimeProjectHost.h"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Game::TransientVfx {

struct StreamReader;
struct Asset {
    std::string path;
    uint32_t kind{}, edge{}, frames{}, format{}, crc{};
    bool loop{};
    float duration{};
    nlohmann::json metadata;
    std::vector<uint8_t> data;
    std::shared_ptr<StreamReader> stream;
    uint64_t packedBytes{};
};

#ifndef __ANDROID__
const char* openStream(std::ifstream& file, Asset& asset, std::array<uint8_t, 32> header,
                       uint64_t length);
const char* readStreamFrame(const Asset& asset, uint32_t frame, std::vector<uint8_t>& data,
                            uint32_t& count);
#endif

inline bool validAssetPath(const std::string& path) {
    if (path.size() < 10 || path.size() > 240 || path.compare(0, 3, "fx/") != 0 ||
        path.compare(path.size() - 6, 6, ".rtvfx") != 0 ||
        path.find("..") != std::string::npos || path.find("//") != std::string::npos) {
        return false;
    }
    return path.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-./") == std::string::npos;
}

inline uint32_t assetCrc(const uint8_t* data, size_t size, uint32_t initial = 0) {
    static const auto table = [] {
        std::array<uint32_t, 256> values{};
        for (uint32_t i = 0; i < values.size(); ++i) {
            uint32_t v = i;
            for (unsigned bit = 0; bit < 8; ++bit) {
                v = (v >> 1) ^ ((v & 1u) ? 0xedb88320u : 0u);
            }
            values[i] = v;
        }
        return values;
    }();
    uint32_t crc = ~initial;
    for (size_t i = 0; i < size; ++i) {
        crc = table[(crc ^ data[i]) & 255u] ^ (crc >> 8);
    }
    return ~crc;
}

inline const char* readAsset(std::ifstream& file, Asset& asset) {
    const auto length = file.tellg();
    file.seekg(0);
    std::array<uint8_t, 32> header{};
    if (!file.read(reinterpret_cast<char*>(header.data()), header.size())) {
        return "vfx_asset_header";
    }
    const std::string magic(reinterpret_cast<char*>(header.data()), 8);
#ifndef __ANDROID__
    if (magic == "RTVFX005") {
        return openStream(file, asset, header, static_cast<uint64_t>(std::streamoff(length)));
    }
#endif
    if (magic != "RTVFX004") {
        return "vfx_asset_header";
    }
    const auto word = [&](size_t at) {
        uint32_t value = 0;
        for (unsigned i = 0; i < 4; ++i) {
            value |= uint32_t(header[at + i]) << (8 * i);
        }
        return value;
    };
    asset.edge = word(8);
    asset.frames = word(12);
    asset.crc = word(16);
    asset.kind = word(20);
    asset.format = word(24) & 65535u;
    asset.loop = (word(24) >> 16) == 1;
    const auto n = word(28);
    const bool surface = asset.kind == 8 && asset.format == 3 && asset.edge == 128;
    const bool points = !surface && (asset.kind == 8 || asset.kind == 9);
    if ((!points && !surface && asset.kind > 3) || asset.edge % 8 ||
        asset.edge > (points ? 512u : 256u) ||
        asset.edge < (points ? 8u : 128u) || asset.frames < 2 || asset.frames > 80 ||
        (!surface && (points ? asset.format != 2 : asset.format > 1)) ||
        (word(24) >> 16) > 1 ||
        !n || n > 16384) {
        return "vfx_asset_dimensions";
    }
    const size_t size = size_t(asset.edge) * asset.edge * asset.frames *
                        (asset.format == 1 ? 2 : 8);
    if (size > 64u * 1024 * 1024 || length != std::streampos(32 + n + size)) {
        return "vfx_asset_size";
    }
    std::string meta(n, '\0');
    asset.data.resize(size);
    if (!file.read(meta.data(), n) ||
        !file.read(reinterpret_cast<char*>(asset.data.data()), size) ||
        assetCrc(asset.data.data(), size,
                 assetCrc(reinterpret_cast<const uint8_t*>(meta.data()), n)) != asset.crc) {
        return "vfx_asset_crc";
    }
    auto& doc = asset.metadata;
    doc = nlohmann::json::parse(meta, nullptr, false);
    constexpr const char* names[] = {"fire", "smoke", "explosion", "steam",
                                     "", "", "", "", "liquid", "dem"};
    if (!doc.is_object() || doc["kind"] != names[asset.kind] || !doc["recipe"].is_object() ||
        !doc["duration_s"].is_number() || !doc["sha256"].is_string() ||
        doc["sha256"].get_ref<const std::string&>().size() != 64) {
        return "vfx_asset_metadata";
    }
    asset.duration = doc["duration_s"].get<float>();
    if (!std::isfinite(asset.duration) || asset.duration <= 0.f || asset.duration > 600.f) {
        return "vfx_asset_duration";
    }
    if (points) {
        for (size_t i = 1; i < size; i += 2) {
            if ((asset.data[i] & 0x7c) == 0x7c) {
                return "vfx_asset_nonfinite_particle";
            }
        }
    }
    return nullptr;
}

// Only the project-relative name enters the RTP. Resolve symlinks before opening.
// Weak references let a clip leave memory once its instances and GPU slot retire.
inline const char* openAsset(const std::string& path, std::shared_ptr<const Asset>& result,
                             bool reload = false) {
    namespace fs = std::filesystem;
    if (!validAssetPath(path)) {
        return "vfx_asset_path";
    }
#ifdef __ANDROID__
    return "vfx_asset_mobile_fallback";
#else
    const auto project = rtapi::currentProjectPath();
    if (project.empty()) {
        return "vfx_asset_project_required";
    }
    std::error_code ec;
    const auto root = fs::canonical(AppRuntime::projectPathFromUtf8(project), ec).parent_path();
    if (ec || root.empty()) {
        return "vfx_asset_project_required";
    }
    const auto file = fs::canonical(root / path, ec);
    if (ec || !fs::is_regular_file(file, ec)) {
        return "vfx_asset_missing";
    }
    const auto relative = file.lexically_relative(root);
    if (relative.empty() || *relative.begin() != "fx") {
        return "vfx_asset_outside_project";
    }
    static std::mutex mutex;
    static std::map<fs::path, std::weak_ptr<const Asset>> entries;
    const std::lock_guard<std::mutex> lock(mutex);
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->second.expired()) {
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
    auto found = entries.find(file);
    if (!reload && found != entries.end()) {
        result = found->second.lock();
        if (result) {
            return nullptr;
        }
    }
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    if (!input) {
        return "vfx_asset_missing";
    }
    auto clip = std::make_shared<Asset>();
    clip->path = path;
    if (auto issue = readAsset(input, *clip)) {
        return issue;
    }
    entries[file] = clip;
    result = std::move(clip);
    return nullptr;
#endif
}
} // namespace Game::TransientVfx
