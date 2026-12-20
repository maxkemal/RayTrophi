#pragma once
#include "Viewport/MeshletBuilder.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <utility>

namespace MeshletCuts {
using namespace MeshletBuilder;
using Id = std::uint32_t;
struct Range {
    Id first, count;
    std::size_t triangles;
    float error;
};
struct Region {
    Id first, levels;
    double center[3], radius;
};
struct Layout {
    std::vector<Id> ids; // Range indexes this permutation, never the original draw order.
    std::vector<Range> ranges;
    std::vector<Region> regions;
};

// Build once per asset. Validate direct-to-leaf anchors and complete, strictly
// shrinking chains before exposing any ranges to an instance.
inline bool prepare(const DagOutput& d, Layout& result) {
    Layout l;
    const auto& mesh = d.meshlets;
    if (mesh.empty() || mesh.size() >= UINT32_MAX) return false;
    l.ids.resize(mesh.size());
    std::iota(l.ids.begin(), l.ids.end(), 0u);
    for (const auto& m : mesh) {
        if (m.groupAnchor >= mesh.size() || mesh[m.groupAnchor].lodLevel ||
            mesh[m.groupAnchor].groupAnchor != m.groupAnchor || m.lodLevel >= kMaxLevels ||
            !m.triangleCount || m.triangleCount > kMaxMeshletTriangles ||
            !m.vertexCount || m.vertexCount > kMaxMeshletVertices ||
            std::size_t(m.vertexOffset) + m.vertexCount > d.uniqueVertexIndices.size() ||
            std::size_t(m.triangleOffset) + 3u*m.triangleCount > d.localTriangleIndices.size() ||
            !(m.error >= 0 && m.error < m.parentError) || !std::isfinite(m.parentError) ||
            !(m.boundRadius >= 0) || !std::isfinite(m.boundRadius)) return false;
        for (float x : m.boundCenter) if (!std::isfinite(x)) return false;
    }
    std::sort(l.ids.begin(), l.ids.end(), [&](Id a, Id b) {
        const auto& x = mesh[a];
        const auto& y = mesh[b];
        if (x.groupAnchor != y.groupAnchor) return x.groupAnchor < y.groupAnchor;
        return x.lodLevel != y.lodLevel ? x.lodLevel < y.lodLevel : a < b;
    });
    std::size_t source = 0, leaves = 0, parents = 0;
    for (Id i = 0; i < l.ids.size();) {
        const Id begin = i, anchor = mesh[l.ids[i]].groupAnchor;
        Region g{};
        g.first = Id(l.ranges.size());
        double lo[3]{}, hi[3]{};
        float expected = 0;
        while (i < l.ids.size() && mesh[l.ids[i]].groupAnchor == anchor) {
            const auto& head = mesh[l.ids[i]];
            if (head.lodLevel != g.levels || head.error != expected) return false;
            Range r{i, 0, 0, expected};
            while (i < l.ids.size()) {
                const auto& m = mesh[l.ids[i]];
                if (m.groupAnchor != anchor || m.lodLevel != g.levels) break;
                if (m.error != expected || m.parentError != head.parentError) return false;
                for (int k = 0; k < 3; ++k) {
                    const double c = m.boundCenter[k];
                    const double a = c - m.boundRadius, b = c + m.boundRadius;
                    lo[k] = i == begin ? a : (std::min)(a, lo[k]);
                    hi[k] = i == begin ? b : (std::max)(b, hi[k]);
                }
                r.triangles += m.triangleCount;
                ++r.count;
                ++i;
            }
            if (!g.levels) {
                source += r.triangles;
                leaves += r.count;
            } else if (r.triangles >= l.ranges.back().triangles) return false;
            if (g.levels == 1) parents += r.count;
            expected = head.parentError;
            l.ranges.push_back(r);
            ++g.levels;
        }
        if (expected < 1e20f) return false;
        for (int k = 0; k < 3; ++k) g.center[k] = (lo[k]+hi[k])*0.5;
        for (Id j = begin; j < i; ++j) {
            const auto& m = mesh[l.ids[j]];
            double dist2 = 0;
            for (int k = 0; k < 3; ++k) {
                const double delta = m.boundCenter[k] - g.center[k];
                dist2 += delta*delta;
            }
            g.radius = (std::max)(g.radius, std::sqrt(dist2) + m.boundRadius);
        }
        l.regions.push_back(g);
    }
    if (source != d.sourceTriangles || leaves != d.lod0Meshlets || parents != d.lod1Meshlets)
        return false;
    result = std::move(l);
    return true;
}

struct View {
    // Positive camera depth row of model-view. For TRS use max(abs(scale)),
    // for shear supply a conservative operator norm bound.
    double depth[4]{0,0,1,0};
    double stretch = 1, pixels = 1, tolerance = 1;
    bool ortho = false; // pixels = pixels/world unit for ortho, focal px otherwise
};
struct Cut {
    std::vector<std::uint8_t> levels; // one byte per region, layout-local
    std::size_t meshlets = 0, triangles = 0;
};
inline bool select(const Layout& l, const View& v, Id cap, std::size_t capacity, Cut& out) {
    if (!cap || l.regions.empty() || !(v.stretch > 0 && v.pixels > 0 && v.tolerance > 0) ||
        !std::isfinite(v.stretch*v.pixels) || !std::isfinite(v.tolerance)) return false;
    Cut next;
    next.levels.reserve(l.regions.size());
    for (const auto& g : l.regions) {
        double z = v.depth[3] - g.radius*v.stretch;
        for (int k = 0; k < 3; ++k) z += g.center[k]*v.depth[k];
        if (!std::isfinite(z)) return false;
        const double budget = v.tolerance*(v.ortho ? 1.0 : (std::max)(0.0,z));
        const Id old = out.levels.size() == l.regions.size() ? out.levels[next.levels.size()] : 0;
        Id level = 0;
        while (level+1 < (std::min)(cap,g.levels)) {
            const double cost = l.ranges[g.first+level+1].error*v.stretch*v.pixels;
            if (cost > budget*(level < old ? 1.0 : 0.85)) break;
            ++level;
        }
        const auto& r = l.ranges[g.first+level];
        if (r.count > capacity-next.meshlets) return false;
        next.levels.push_back(static_cast<std::uint8_t>(level));
        next.meshlets += r.count;
        next.triangles += r.triangles;
    }
    out = std::move(next);
    return true;
}
} // namespace MeshletCuts
