#include "Viewport/MeshletCache.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace MeshletCache {
namespace {

constexpr std::uint32_t kMagic = 0x4C4D5452u; // "RTML"
constexpr std::uint32_t kMaxVerts = 8'000'000u;
constexpr std::uint32_t kMaxMeshlets = 500'000u;

static_assert(sizeof(MeshletBuilder::MeshletDesc) == 68, "Update .rtmlt v2 layout");

struct FileHeader {
    std::uint32_t magic = kMagic;
    std::uint32_t version = kFormatVersion;
    std::uint64_t key = 0;
    std::uint32_t vertexCount = 0;
    std::uint32_t hasUvs = 0;
    std::uint32_t hasMatIds = 0;
    std::uint32_t uniqueVertIdxCount = 0;
    std::uint32_t localTriIdxCount = 0;
    std::uint32_t meshletCount = 0;
    std::uint32_t sourceTriangles = 0;
    std::uint32_t lod0Meshlets = 0;
    std::uint32_t lod1Meshlets = 0;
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
std::uint64_t fnvMixPod(std::uint64_t h, const T& v) {
    return fnvMixBytes(h, &v, sizeof(T));
}

std::filesystem::path filePathForKey(std::uint64_t key) {
    const std::string dir = cacheDirectory();
    if (dir.empty()) return {};
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.rtmlt",
                  static_cast<unsigned long long>(key));
    return std::filesystem::path(dir) / name;
}

} // namespace

std::string cacheDirectory() {
    if (const char* env = std::getenv("RAYTROPHI_MESHLET_CACHE"); env && env[0] == '0') {
        return {};
    }
    std::error_code ec;
    std::filesystem::path base;
#ifdef _WIN32
    if (const char* localAppData = std::getenv("LOCALAPPDATA");
        localAppData && localAppData[0] != '\0') {
        base = std::filesystem::path(localAppData) / "RayTrophiStudio" / "cache" / "meshlets";
    }
#endif
    if (base.empty()) {
        const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
        if (!ec && !tmp.empty()) {
            base = tmp / "raytrophi_meshlet_cache";
        }
    }
    return base.empty() ? std::string{} : base.string();
}

std::uint64_t computeKey(const ScatterLodBuilder::Input& in) {
    std::uint64_t h = 1469598103934665603ull;
    h = fnvMixPod(h, kFormatVersion);
    h = fnvMixPod(h, MeshletBuilder::kMaxMeshletVertices);
    h = fnvMixPod(h, MeshletBuilder::kMaxMeshletTriangles);
    h = fnvMixPod(h, static_cast<std::uint64_t>(in.vertexCount));
    h = fnvMixPod(h, static_cast<std::uint64_t>(in.indexCount));
    if (in.positions && in.vertexCount > 0)
        h = fnvMixBytes(h, in.positions, in.vertexCount * 3u * sizeof(float));
    if (in.normals && in.vertexCount > 0)
        h = fnvMixBytes(h, in.normals, in.vertexCount * 3u * sizeof(float));
    if (in.uvs && in.vertexCount > 0)
        h = fnvMixBytes(h, in.uvs, in.vertexCount * 2u * sizeof(float));
    if (in.matIds && in.vertexCount > 0)
        h = fnvMixBytes(h, in.matIds, in.vertexCount * sizeof(std::uint32_t));
    if (in.indices && in.indexCount > 0)
        h = fnvMixBytes(h, in.indices, in.indexCount * sizeof(std::uint32_t));
    return h;
}

bool load(std::uint64_t key, MeshletBuilder::DagOutput& out) {
    out = MeshletBuilder::DagOutput{};
    const std::filesystem::path path = filePathForKey(key);
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    FileHeader hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (hdr.magic != kMagic || hdr.version != kFormatVersion || hdr.key != key) return false;
    if (hdr.vertexCount == 0 || hdr.vertexCount > kMaxVerts ||
        hdr.meshletCount == 0 || hdr.meshletCount > kMaxMeshlets) return false;

    if (hdr.uniqueVertIdxCount > hdr.meshletCount * MeshletBuilder::kMaxMeshletVertices ||
        hdr.localTriIdxCount > hdr.meshletCount * MeshletBuilder::kMaxMeshletTriangles * 3u) {
        return false;
    }
    out.positions.resize(static_cast<std::size_t>(hdr.vertexCount) * 3u);
    out.normals.resize(static_cast<std::size_t>(hdr.vertexCount) * 3u);
    if (hdr.hasUvs) out.uvs.resize(static_cast<std::size_t>(hdr.vertexCount) * 2u);
    if (hdr.hasMatIds) out.matIds.resize(hdr.vertexCount);
    out.uniqueVertexIndices.resize(hdr.uniqueVertIdxCount);
    out.localTriangleIndices.resize(hdr.localTriIdxCount);
    out.meshlets.resize(hdr.meshletCount);

    auto readVec = [&](auto& vec) -> bool {
        if (vec.empty()) return true;
        return static_cast<bool>(f.read(reinterpret_cast<char*>(vec.data()),
            static_cast<std::streamsize>(vec.size() * sizeof(vec[0]))));
    };
    if (!readVec(out.positions) || !readVec(out.normals) || !readVec(out.uvs) ||
        !readVec(out.matIds) || !readVec(out.uniqueVertexIndices) ||
        !readVec(out.localTriangleIndices) || !readVec(out.meshlets)) {
        out = MeshletBuilder::DagOutput{};
        return false;
    }

    for (const auto& m : out.meshlets) {
        if (m.groupAnchor >= out.meshlets.size() ||
            out.meshlets[m.groupAnchor].lodLevel != 0u ||
            out.meshlets[m.groupAnchor].groupAnchor != m.groupAnchor ||
            m.lodLevel >= MeshletBuilder::kMaxLevels ||
            m.vertexCount > MeshletBuilder::kMaxMeshletVertices ||
            m.triangleCount > MeshletBuilder::kMaxMeshletTriangles ||
            size_t(m.vertexOffset) + m.vertexCount > out.uniqueVertexIndices.size() ||
            size_t(m.triangleOffset) + m.triangleCount * 3u > out.localTriangleIndices.size()) {
            return false;
        }
        for (std::uint32_t i = 0; i < m.triangleCount * 3u; ++i) {
            const auto local = out.localTriangleIndices[m.triangleOffset + i];
            if (local >= m.vertexCount ||
                out.uniqueVertexIndices[m.vertexOffset + local] >= hdr.vertexCount) {
                return false;
            }
        }
    }
    out.sourceTriangles = hdr.sourceTriangles;
    out.lod0Meshlets = hdr.lod0Meshlets;
    out.lod1Meshlets = hdr.lod1Meshlets;
    return true;
}

bool save(std::uint64_t key, const MeshletBuilder::DagOutput& data) {
    const std::filesystem::path path = filePathForKey(key);
    if (path.empty() || data.positions.empty() || data.meshlets.empty()) return false;
    const std::size_t vCount = data.positions.size() / 3u;
    if (vCount == 0 || vCount > kMaxVerts || data.meshlets.size() > kMaxMeshlets) return false;

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return false;

    FileHeader hdr{};
    hdr.key = key;
    hdr.vertexCount = static_cast<std::uint32_t>(vCount);
    hdr.hasUvs = (data.uvs.size() == vCount * 2u) ? 1u : 0u;
    hdr.hasMatIds = (data.matIds.size() == vCount) ? 1u : 0u;
    hdr.uniqueVertIdxCount = static_cast<std::uint32_t>(data.uniqueVertexIndices.size());
    hdr.localTriIdxCount = static_cast<std::uint32_t>(data.localTriangleIndices.size());
    hdr.meshletCount = static_cast<std::uint32_t>(data.meshlets.size());
    hdr.sourceTriangles = static_cast<std::uint32_t>(data.sourceTriangles);
    hdr.lod0Meshlets = data.lod0Meshlets;
    hdr.lod1Meshlets = data.lod1Meshlets;

    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) return false;
        auto writeVec = [&](const auto& vec) -> bool {
            if (vec.empty()) return true;
            return static_cast<bool>(f.write(reinterpret_cast<const char*>(vec.data()),
                static_cast<std::streamsize>(vec.size() * sizeof(vec[0]))));
        };
        if (!f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr)) ||
            !writeVec(data.positions) || !writeVec(data.normals) ||
            (hdr.hasUvs && !writeVec(data.uvs)) ||
            (hdr.hasMatIds && !writeVec(data.matIds)) ||
            !writeVec(data.uniqueVertexIndices) ||
            !writeVec(data.localTriangleIndices) ||
            !writeVec(data.meshlets)) {
            f.close();
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }

    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    return true;
}

} // namespace MeshletCache

#include "ScatterPageCache.inl"
