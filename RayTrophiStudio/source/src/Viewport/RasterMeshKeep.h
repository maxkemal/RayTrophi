#pragma once
// A full raster build keeps every mesh whose content did not change: its buffers, its thinned LOD
// levels, its wind records and (through MeshTopologyEdits::sceneAs) its RayFusion BLAS. Before
// this, one added object uploaded the whole scene again.
//
// Identity is content, never a name or an address: a name is reused after a delete, the allocator
// hands out old addresses, and Vulkan recycles buffer handles. Positions, normals, uvs and
// material ids are compared with the CPU copies of the mesh; what has no CPU copy (corners, skin
// weights, plant tint) is compared through the stamp below, written only by the full build.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Backend::RasterKeep {

struct Stamp {
    uint64_t indices = 0;
    uint64_t skin = 0;
    uint64_t tint = 0;
    bool terrain = false;
    bool operator==(const Stamp&) const = default;
};

// Everything the thinned levels of a scatter source were made from, beside the source itself.
struct LodInputs {
    uint64_t materials = 0;
    uint64_t uvs = 0;
    uint64_t tint = 0;
    float keep1 = 0.0f, keep2 = 0.0f;
    bool foliage = false;
    bool solidMaterial = true;
    bool operator==(const LodInputs&) const = default;
};
struct Lods {
    LodInputs inputs;
    std::array<std::string, 2> keys; // empty = not worth building, which is an answer too
};

// Lives with the viewport, across builds.
struct State {
    std::unordered_map<std::string, Stamp> stamps; // by mesh key
    std::unordered_map<std::string, Lods> lods;    // by source mesh key
    std::unordered_set<std::string> winds;         // baked wind sources
};

// RAYTROPHI_RASTER_KEEP=0 builds everything anew, to tell a stale mesh from another fault.
inline bool enabled() {
    static const bool on = [] {
        const char* value = std::getenv("RAYTROPHI_RASTER_KEEP");
        return !(value && std::strcmp(value, "0") == 0);
    }();
    return on;
}

// Calls work(begin, end) for pieces of [0, count), in parallel when it is worth it.
template <class Work>
void inPieces(size_t count, size_t piece, Work work) {
    const size_t threads = (std::min)(size_t((std::max)(1u, std::thread::hardware_concurrency())),
                                      (count + piece - 1) / (std::max)(piece, size_t(1)));
    if (threads < 2) {
        if (count) work(size_t(0), count);
        return;
    }
    const size_t step = (count + threads - 1) / threads;
    std::vector<std::future<void>> jobs;
    for (size_t begin = 0; begin < count; begin += step)
        jobs.push_back(std::async(std::launch::async, work, begin, (std::min)(begin + step, count)));
    for (auto& job : jobs) job.get();
}

inline uint64_t mix(uint64_t seed, uint64_t word) {
    seed = (seed ^ word) * 1099511628211ull;
    return seed ^ (seed >> 29);
}

inline uint64_t hash(const void* data, size_t bytes) {
    constexpr size_t block = size_t(4) << 20;
    const auto* source = static_cast<const unsigned char*>(data);
    std::vector<uint64_t> parts((bytes + block - 1) / block);
    inPieces(parts.size(), 1, [&](size_t begin, size_t end) {
        for (size_t part = begin; part < end; ++part) {
            const size_t first = part * block, last = (std::min)(first + block, bytes);
            uint64_t seed = 1469598103934665603ull;
            size_t at = first;
            uint64_t word = 0;
            for (; at + 8 <= last; at += 8) {
                std::memcpy(&word, source + at, 8);
                seed = mix(seed, word);
            }
            if (at < last) {
                word = 0;
                std::memcpy(&word, source + at, last - at);
                seed = mix(seed, word);
            }
            parts[part] = seed;
        }
    });
    uint64_t result = mix(1469598103934665603ull, bytes);
    for (const uint64_t part : parts) result = mix(result, part);
    return result;
}

template <class T, class Allocator>
uint64_t hash(const std::vector<T, Allocator>& values) {
    return hash(values.data(), values.size() * sizeof(T));
}

// Bits, not values: a NaN equals itself here.
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Drops what belongs to one build's instance table and scatter groups; geometry stays.
template <class Mesh>
void detach(Mesh& mesh) {
    mesh.instanceIndices.clear();
    mesh.cullingChunks.clear();
    mesh.visibleInstanceIndicesCache.clear();
    mesh.visibleInstancesDirty = true;
    mesh.lastVisibleFrustumRevision = 0;
    mesh.lastScatterTriangleTarget = 0;
    mesh.instanceCount = 0;
    mesh.firstInstance = 0;
    mesh.allocatedInstanceSlots = 0;
    mesh.cullMeshIndex = UINT32_MAX;
    mesh.cullDrawSlot = UINT32_MAX;
    mesh.cullOutBase = 0;
    mesh.isScatterGroup = false;
    mesh.scatterLodExempt = false;
    mesh.scatterGroupId = -1;
    mesh.proxyMeshKey.clear();
    mesh.lodMeshKeys = {};
    mesh.scatterCut = {};
    mesh.spawnShared = false;
    mesh.spawnOwned = false;
}

// The meshes of the build before this one. What nobody takes is destroyed at the end.
template <class Meshes>
class Previous {
  public:
    using Mesh = typename Meshes::mapped_type;

    explicit Previous(Meshes&& meshes) : meshes_(std::move(meshes)) {}

    // A refit in place (revision) costs a mesh its shadow groups and terrain levels; the full
    // build gives them back, so such a mesh is built anew.
    const Mesh* candidate(const std::string& key) const {
        const auto it = meshes_.find(key);
        return it != meshes_.end() && it->second.vertexBuffer.buffer &&
               !it->second.shadowGeometryRevision ? &it->second : nullptr;
    }
    bool has(const std::string& key) const { return meshes_.count(key) != 0; }
    bool taken(const std::string& key) const { return taken_.count(key) != 0; }
    size_t takenCount() const { return taken_.size(); }

    bool take(const std::string& key, Meshes& into) {
        const auto it = meshes_.find(key);
        if (it == meshes_.end()) return false;
        into[key] = std::move(it->second);
        meshes_.erase(it);
        taken_.insert(key);
        return true;
    }
    Meshes& left() { return meshes_; }

  private:
    Meshes meshes_;
    std::unordered_set<std::string> taken_;
};

} // namespace Backend::RasterKeep
