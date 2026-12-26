#pragma once
#include <cstdint>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <utility>

namespace ForestShadow {
// Keep the view and its sampling matrix together. A small direction change
// moves a point one radius away by at most half a texel. Compare against the
// last *accepted* direction so slow solar motion still accumulates.
template<class Vector>
Vector stableLight(Vector desired, Vector previous, unsigned resolution, bool eligible) {
    if (eligible && resolution) {
        const auto d = desired - previous;
        const float limit = 1.0f / float(resolution);
        if (d.x*d.x + d.y*d.y + d.z*d.z <= limit * limit) {
            return previous;
        }
    }
    return desired;
}

// Dense forests frequently exceed the sparse path's 25% survivor limit.
// Keep at most 64 spatial runs. A bin may conservatively include rejected
// neighbours, never a hidden instance. Fragmented masks fall back atomically.
template<class Ranges, class Mesh, class Instances, class Frustum>
bool dense(Ranges& result, const Mesh& mesh, const Instances& instances,
           const Frustum& frustum, unsigned capacity) {
    const unsigned count = mesh.allocatedInstanceSlots;
    if (!count || mesh.hasSkinning || mesh.scatterLodExempt || mesh.isScatterProxy ||
        !mesh.isScatterGroup || count != mesh.instanceIndices.size() ||
        mesh.firstInstance > capacity || count > capacity - mesh.firstInstance) {
        return false;
    }
    Ranges selected{};
    const unsigned span = 1u + (count - 1u) / 64u;
    unsigned first = count;
    unsigned last = 0;
    auto flush = [&]() {
        if (first != count) {
            for (unsigned j = first; j <= last; ++j) {
                if (!selected.append(mesh.firstInstance + j)) {
                    return false;
                }
            }
            first = count;
        }
        return true;
    };
    for (unsigned i = 0; i < count; ++i) {
        const auto index = mesh.instanceIndices[i];
        if (index >= instances.size()) {
            return false;
        }
        const auto& instance = instances[index];
        if ((!instance.mask || i % span == 0) && !flush()) {
            return false;
        }
        if (!instance.mask) {
            continue;
        }
        if (!instance.worldBBox.is_valid()) {
            return false;
        }
        if (!frustum.rejects(instance.worldBBox)) {
            if (first == count) {
                first = i;
            }
            last = i;
        }
    }
    if (!flush()) {
        return false;
    }
    result = selected;
    return true;
}

// Only the textured C7 card carries an alpha silhouette. Never substitute
// the generic opaque cross-ribbon for a canopy.
template<class Mesh, class Library>
const Mesh* distantMesh(const Mesh& owner, unsigned ordinal, const Library& library) {
    auto find = [&](const auto& name) -> const Mesh* {
        if (name.empty()) {
            return nullptr;
        }
        auto it = library.find(name);
        return it != library.end() && it->second.vertexBuffer.buffer && it->second.vertexCount
            ? &it->second : nullptr;
    };
    if (ordinal >= 2) {
        const auto* card = find(owner.proxyMeshKey);
        if (card && card->packedPlantIds && card->uvBuffer.buffer && card->matIdBuffer.buffer) {
            return card;
        }
    }
    return find(owner.lodMeshKeys[1]);
}

// Which instances of a plant mesh reach a cascade depends only on the cascade
// matrix and the mesh content, and both stay the same for many frames. Testing
// every tree again each frame cost 5 ms of CPU in a dense valley, even when no
// tile was redrawn.
template<class Ranges>
class RangeCache {
    struct Entry {
        std::uint64_t view = 0;
        std::uint64_t content = 0;
        std::uint64_t used = 0;
        bool accepted = false;
        Ranges ranges{};
    };
    std::unordered_map<std::uint64_t, Entry> entries;

public:
    std::uint64_t frame = 0;

    // `kind` separates the two selection rules (dense / sparse) of one mesh.
    template<class Build>
    bool get(unsigned tile, const void* mesh, unsigned kind, std::uint64_t view,
             std::uint64_t content, Ranges& out, Build&& build) {
        const std::uint64_t key = (reinterpret_cast<std::uint64_t>(mesh) * 0x9e3779b97f4a7c15ull) ^
                                  (std::uint64_t(tile) * 2u + kind);
        Entry& entry = entries[key];
        if (!entry.used || entry.view != view || entry.content != content) {
            entry.ranges = Ranges{};
            entry.accepted = build(entry.ranges);
            entry.view = view;
            entry.content = content;
        }
        entry.used = frame + 1;
        if (entry.accepted) {
            out = entry.ranges;
        }
        return entry.accepted;
    }

    void trim() {
        std::erase_if(entries, [&](const auto& item) { return item.second.used + 240u < frame; });
    }
};

// One decision for signature and draw. Derived camera LODs are skipped by
// directOwners, so their camera list and wind clock must not dirty this tile.
template<class Ranges>
class Plan {
    RangeCache<Ranges>& cache;
    using Key = std::pair<unsigned, uintptr_t>;
    std::map<Key, Ranges> batches;

    template<class Caster, class View>
    static Key key(const Caster& c, const View& v) {
        return {v.tile, reinterpret_cast<uintptr_t>(c.lodOwner ? c.lodOwner : c.mesh)};
    }

public:
    explicit Plan(RangeCache<Ranges>& ranges) : cache(ranges) {}

    template<class Caster, class View, class Instances, class Frustum, class Library>
    bool prepare(const Caster& c, const View& v, const Instances& instances,
                 const Frustum& frustum, unsigned capacity, const Library& library,
                 std::uint64_t viewHash) {
        static const bool enabled = [] {
            const char* env = std::getenv("RT_SHADOW_SCATTER_RANGES");
            return !env || env[0] != '0';
        }();
        if (!enabled || !capacity || !v.cascade || !v.ordinal || !c.shadowPolicy.autoTree) {
            return false;
        }
        if (c.lodOwner) {
            return batches.contains(key(c, v));
        }
        Ranges ranges{};
        if (!c.cameraCulled || !distantMesh(*c.mesh, v.ordinal, library) ||
            !cache.get(v.tile, c.mesh, 0u, viewHash ^ capacity, c.contentHash, ranges,
                       [&](Ranges& built) {
                           return dense(built, *c.mesh, instances, frustum, capacity);
                       })) {
            return false;
        }
        batches.emplace(key(c, v), ranges);
        return true;
    }

    template<class Caster, class View>
    bool select(const Caster& c, const View& v, Ranges& ranges) const {
        const auto it = batches.find(key(c, v));
        if (c.lodOwner || it == batches.end()) {
            return false;
        }
        ranges = it->second;
        return true;
    }

    template<class View>
    static bool restPose(bool planned, const View& v) {
        return planned && v.ordinal >= 2;
    }
};
} // namespace ForestShadow
