#include "Fauna/CreatureModel.h"

#include <algorithm>
#include <numeric>

namespace Fauna {
namespace {
struct Edge {
    float cost;
    uint32_t a, b;
};

// Collapse mesh edges onto actual animated vertices, preserving the source
// indexing across clips. Never merge two material primitives.
void reduce(const CreatureModel& model, Slice slice, unsigned divisor, Detail& out) {
    const auto& indices = model.detail[0].indices;
    std::vector<Edge> edges;
    edges.reserve(slice.count);
    uint32_t lo = UINT32_MAX, hi = 0;
    for (uint32_t i = 0; i < slice.count; i += 3) {
        for (unsigned j = 0; j < 3; ++j) {
            uint32_t a = indices[slice.first + i + j];
            uint32_t b = indices[slice.first + i + (j + 1) % 3];
            lo = (std::min)(lo, a);
            hi = (std::max)(hi, a);
            float cost = 0;
            for (int k = 0; k < 3; ++k) {
                float d = model.poses[a].position[k] - model.poses[b].position[k];
                cost += d * d;
            }
            edges.push_back({cost, a, b});
        }
    }
    std::stable_sort(edges.begin(), edges.end(), [](Edge a, Edge b) {
        return a.cost < b.cost;
    });
    std::vector<uint32_t> parent(hi - lo + 1);
    auto root = [&](uint32_t a) {
        while (a != parent[a - lo]) {
            parent[a - lo] = parent[parent[a - lo] - lo];
            a = parent[a - lo];
        }
        return a;
    };
    const uint32_t first = static_cast<uint32_t>(out.indices.size());
    auto collapse = [&](size_t n) {
        std::iota(parent.begin(), parent.end(), lo);
        for (size_t i = 0; i < n; ++i) {
            parent[root(edges[i].a) - lo] = root(edges[i].b);
        }
        out.indices.resize(first);
        for (uint32_t i = slice.first; i < slice.first + slice.count; i += 3) {
            uint32_t a = root(indices[i]), b = root(indices[i + 1]), c = root(indices[i + 2]);
            if (a != b && a != c && b != c) {
                out.indices.insert(out.indices.end(), {a, b, c});
            }
        }
        return out.indices.size() - first;
    };
    size_t left = 0, right = edges.size();
    const size_t target = (std::max)(3u, (slice.count / 3 / divisor) * 3);
    while (left + 1 < right) {
        const size_t mid = (left + right) / 2;
        if (collapse(mid) >= target) {
            left = mid;
        } else {
            right = mid;
        }
    }
    const auto count = static_cast<uint32_t>(collapse(left));
    out.slices.push_back({first, count, slice.material});
}
} // namespace

void buildCreatureDetails(CreatureModel& model) {
    for (const auto& slice : model.detail[0].slices) {
        reduce(model, slice, 3, model.detail[1]);
        reduce(model, slice, 10, model.detail[2]);
    }
}

uint64_t CreatureModel::payloadBytes() const {
    uint64_t bytes = poses.size() * sizeof(PoseVertex) + surface.size() * sizeof(SurfaceVertex);
    bytes += (textureWords.size() + materialOffsets.size()) * sizeof(uint32_t);
    bytes += furMetres.size() * sizeof(float);
    bytes += roughness.size() * sizeof(float);
    for (const auto& level : detail) {
        bytes += level.indices.size() * sizeof(uint32_t) + level.slices.size() * sizeof(Slice);
    }
    return bytes + sizeof(clips) + sizeof(low) + sizeof(high);
}
} // namespace Fauna
