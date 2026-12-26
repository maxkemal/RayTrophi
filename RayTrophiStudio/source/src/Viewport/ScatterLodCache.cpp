#include "Viewport/ScatterLodCache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace ScatterLodCache {
namespace {

constexpr std::uint32_t kMagic = 0x444C5452u; // "RTLD"
constexpr std::uint32_t kMaxCachedVertices = 4'000'000u;
constexpr std::uint32_t kMaxCachedIndices = 12'000'000u;

struct FileHeader {
    std::uint32_t magic = kMagic;
    std::uint32_t version = kCacheFormatVersion;
    std::uint64_t key = 0;
    std::uint32_t vertexCount = 0;
    std::uint32_t indexCount = 0;
    std::uint32_t hasUvs = 0;
    std::uint32_t hasMatIds = 0;
    std::uint32_t sourceTriangles = 0;
    std::uint32_t triangles = 0;
    std::uint32_t components = 0;
    std::uint32_t keptComponents = 0;
    float keptAreaShare = 1.0f;
    float widen = 1.0f;
    std::uint32_t usedSimplifier = 0;
    std::uint32_t reserved = 0;
};

std::uint64_t fnvMixBytes(std::uint64_t h, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template <class T>
std::uint64_t fnvMixPod(std::uint64_t h, const T& value) {
    return fnvMixBytes(h, &value, sizeof(T));
}

bool cacheDisabled() {
    const char* env = std::getenv("RAYTROPHI_SCATTER_LOD_CACHE");
    return env && env[0] == '0';
}

std::filesystem::path filePathForKey(std::uint64_t key) {
    const std::string dir = cacheDirectory();
    if (dir.empty()) {
        return {};
    }
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.rtlod",
                  static_cast<unsigned long long>(key));
    return std::filesystem::path(dir) / name;
}

} // namespace

std::string cacheDirectory() {
    if (cacheDisabled()) {
        return {};
    }
    std::error_code ec;
    std::filesystem::path base;
#ifdef _WIN32
    if (const char* localAppData = std::getenv("LOCALAPPDATA");
        localAppData && localAppData[0] != '\0') {
        base = std::filesystem::path(localAppData) / "RayTrophiStudio" / "cache" / "scatter_lod";
    }
#endif
    if (base.empty()) {
        const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
        if (!ec && !tmp.empty()) {
            base = tmp / "raytrophi_scatter_lod_cache";
        }
    }
    return base.empty() ? std::string{} : base.string();
}

std::uint64_t sourceKey(const ScatterLodBuilder::Input& in, std::uint32_t seed) {
    std::uint64_t h = 1469598103934665603ull;
    h = fnvMixPod(h, kCacheFormatVersion);
    h = fnvMixPod(h, static_cast<std::uint8_t>(in.foliage));
    h = fnvMixPod(h, static_cast<std::uint8_t>(in.tree));
    h = fnvMixPod(h, seed);
    h = fnvMixPod(h, static_cast<std::uint64_t>(in.vertexCount));
    h = fnvMixPod(h, static_cast<std::uint64_t>(in.indexCount));
    const std::uint8_t flags =
        (in.normals ? 1u : 0u) | (in.uvs ? 2u : 0u) | (in.matIds ? 4u : 0u) | (in.indices ? 8u : 0u);
    h = fnvMixPod(h, flags);

    if (in.positions && in.vertexCount > 0) {
        h = fnvMixBytes(h, in.positions, in.vertexCount * 3u * sizeof(float));
    }
    if (in.normals && in.vertexCount > 0) {
        h = fnvMixBytes(h, in.normals, in.vertexCount * 3u * sizeof(float));
    }
    if (in.uvs && in.vertexCount > 0) {
        h = fnvMixBytes(h, in.uvs, in.vertexCount * 2u * sizeof(float));
    }
    if (in.matIds && in.vertexCount > 0) {
        h = fnvMixBytes(h, in.matIds, in.vertexCount * sizeof(std::uint32_t));
    }
    if (in.indices && in.indexCount > 0) {
        h = fnvMixBytes(h, in.indices, in.indexCount * sizeof(std::uint32_t));
    }
    return h;
}

std::uint64_t levelKey(std::uint64_t source, float keep) {
    return fnvMixPod(source, keep);
}

std::uint64_t computeKey(const ScatterLodBuilder::Input& in, float keep, std::uint32_t seed) {
    return levelKey(sourceKey(in, seed), keep);
}

bool load(std::uint64_t key, ScatterLodBuilder::Output& out) {
    out = ScatterLodBuilder::Output{};
    const std::filesystem::path path = filePathForKey(key);
    if (path.empty()) {
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }

    FileHeader hdr{};
    if (!file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return false;
    }
    if (hdr.magic != kMagic || hdr.version != kCacheFormatVersion || hdr.key != key) {
        return false;
    }
    if (hdr.vertexCount == 0 || hdr.indexCount == 0 ||
        hdr.vertexCount > kMaxCachedVertices || hdr.indexCount > kMaxCachedIndices ||
        (hdr.indexCount % 3u) != 0u) {
        return false;
    }

    out.positions.resize(static_cast<std::size_t>(hdr.vertexCount) * 3u);
    out.normals.resize(static_cast<std::size_t>(hdr.vertexCount) * 3u);
    if (hdr.hasUvs) {
        out.uvs.resize(static_cast<std::size_t>(hdr.vertexCount) * 2u);
    }
    if (hdr.hasMatIds) {
        out.matIds.resize(hdr.vertexCount);
    }
    out.indices.resize(hdr.indexCount);

    auto readVec = [&](auto& vec) -> bool {
        if (vec.empty()) {
            return true;
        }
        const auto bytes = static_cast<std::streamsize>(vec.size() * sizeof(vec[0]));
        return static_cast<bool>(file.read(reinterpret_cast<char*>(vec.data()), bytes));
    };

    if (!readVec(out.positions) || !readVec(out.normals) || !readVec(out.uvs) ||
        !readVec(out.matIds) || !readVec(out.indices)) {
        out = ScatterLodBuilder::Output{};
        return false;
    }

    out.sourceTriangles = hdr.sourceTriangles;
    out.triangles = hdr.triangles;
    out.components = hdr.components;
    out.keptComponents = hdr.keptComponents;
    out.keptAreaShare = hdr.keptAreaShare;
    out.widen = hdr.widen;
    out.usedSimplifier = hdr.usedSimplifier != 0u;
    return true;
}

bool save(std::uint64_t key, const ScatterLodBuilder::Output& data) {
    const std::filesystem::path path = filePathForKey(key);
    if (path.empty() || data.positions.empty() || data.indices.empty()) {
        return false;
    }
    const std::size_t vertexCount = data.positions.size() / 3u;
    if (vertexCount == 0 || vertexCount > kMaxCachedVertices ||
        data.indices.size() > kMaxCachedIndices) {
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        return false;
    }

    FileHeader hdr{};
    hdr.magic = kMagic;
    hdr.version = kCacheFormatVersion;
    hdr.key = key;
    hdr.vertexCount = static_cast<std::uint32_t>(vertexCount);
    hdr.indexCount = static_cast<std::uint32_t>(data.indices.size());
    hdr.hasUvs = (data.uvs.size() == vertexCount * 2u) ? 1u : 0u;
    hdr.hasMatIds = (data.matIds.size() == vertexCount) ? 1u : 0u;
    hdr.sourceTriangles = static_cast<std::uint32_t>(data.sourceTriangles);
    hdr.triangles = static_cast<std::uint32_t>(data.triangles);
    hdr.components = static_cast<std::uint32_t>(data.components);
    hdr.keptComponents = static_cast<std::uint32_t>(data.keptComponents);
    hdr.keptAreaShare = data.keptAreaShare;
    hdr.widen = data.widen;
    hdr.usedSimplifier = data.usedSimplifier ? 1u : 0u;

    std::filesystem::path tmpPath = path;
    tmpPath += ".tmp";
    {
        std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
        if (!file.is_open()) {
            return false;
        }
        auto writeVec = [&](const auto& vec) -> bool {
            if (vec.empty()) {
                return true;
            }
            const auto bytes = static_cast<std::streamsize>(vec.size() * sizeof(vec[0]));
            return static_cast<bool>(file.write(reinterpret_cast<const char*>(vec.data()), bytes));
        };
        if (!file.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr)) ||
            !writeVec(data.positions) || !writeVec(data.normals) ||
            (hdr.hasUvs && !writeVec(data.uvs)) ||
            (hdr.hasMatIds && !writeVec(data.matIds)) ||
            !writeVec(data.indices)) {
            file.close();
            std::filesystem::remove(tmpPath, ec);
            return false;
        }
    }

    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmpPath, path, ec);
        if (ec) {
            std::filesystem::remove(tmpPath, ec);
            return false;
        }
    }
    return true;
}

} // namespace ScatterLodCache
