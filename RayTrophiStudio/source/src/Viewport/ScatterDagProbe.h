#pragma once
#include "Viewport/MeshletCuts.h"
#include "Viewport/MeshletCache.h"
#include <cstdlib>
#include <string>

namespace ScatterDagProbe {
// Internal load-time experiment only. Never insert prototypes into the live
// single-transform MDI pool (no wind bindings, no per-instance visibility).
inline std::string inspect(const ScatterLodBuilder::Input& in, double stretch) {
    const auto triangles = (in.indices ? in.indexCount : in.vertexCount)/3;
    if (triangles < 128 || triangles > 250000 || in.vertexCount > 750000)
        return " | dag=outside_probe_limits";
    if (!(stretch > 0) || !std::isfinite(stretch)) return " | dag=invalid_scale";
    // Separate key namespace: regional builder v1, eight leaves, six levels.
    const auto key = MeshletCache::computeKey(in) ^ 0x5343415401080600ULL;
    MeshletBuilder::DagOutput dag;
    MeshletCuts::Layout layout;
    const bool hit = MeshletCache::load(key, dag) && dag.sourceTriangles == triangles &&
                     MeshletCuts::prepare(dag, layout);
    if (!hit) {
        std::string why;
        if (!MeshletBuilder::buildScatterDag(in, dag, &why)) return " | dag=" + why;
        if (!MeshletCuts::prepare(dag, layout)) return " | dag=invalid_ranges";
        MeshletCache::save(key, dag);
    }
    // Current pool strides: position/normal/uv/material, expanded indices,
    // descriptor and two indirect commands. Excludes shared globals/instances.
    std::string report = hit ? " | dag=cache" : " | dag=built";
    report += " groups=" + std::to_string(layout.regions.size())
           + " group_max_scale=" + std::to_string(stretch)
           + " caps=2/4/6 packed_pool_est_bytes";
    std::vector<bool> seen(dag.positions.size()/3);
    std::uint64_t bytes = 0;
    for (unsigned level = 0; level < MeshletBuilder::kMaxLevels; ++level) {
        for (const auto& m : dag.meshlets) {
            if (m.lodLevel != level) continue;
            bytes += 104ull + 12ull*m.triangleCount;
            for (unsigned j = 0; j < m.vertexCount; ++j) {
                const auto vertex = dag.uniqueVertexIndices[m.vertexOffset+j];
                if (vertex >= seen.size()) return " | dag=invalid_vertex";
                if (!seen[vertex]) bytes += 36;
                seen[vertex] = true;
            }
        }
        if (level % 2) report += "/" + std::to_string(bytes);
    }
    // Repeatable synthetic view along local +Z, 1080p, vertical FOV 60 deg.
    // Place the closest region sphere at a known depth for each sample.
    double front = layout.regions.front().center[2] - layout.regions.front().radius;
    for (const auto& g : layout.regions) front = (std::min)(front,g.center[2]-g.radius);
    MeshletCuts::View v;
    v.pixels = 540.0*std::sqrt(3.0);
    v.stretch = v.depth[2] = stretch;
    std::array<std::size_t, 3> previous{triangles, triangles, triangles};
    for (int distance : {5, 50, 200}) {
        v.depth[3] = distance - front*stretch;
        report += " tris@" + std::to_string(distance) + "m";
        for (unsigned cap : {2u,4u,6u}) {
            MeshletCuts::Cut cut;
            if (!MeshletCuts::select(layout,v,cap,dag.meshlets.size(),cut))
                return " | dag=cut_failed";
            auto& prior = previous[cap/2-1];
            if (!cut.triangles || cut.triangles > prior) return " | dag=nonmonotone_cut";
            prior = cut.triangles;
            const auto stable = cut;
            if (!MeshletCuts::select(layout,v,cap,dag.meshlets.size(),cut) ||
                cut.levels != stable.levels) return " | dag=unstable_cut";
            if (MeshletCuts::select(layout,v,cap,stable.meshlets-1,cut) ||
                cut.levels != stable.levels || cut.triangles != stable.triangles ||
                cut.meshlets != stable.meshlets) return " | dag=overflow_changed_cut";
            report += "/" + std::to_string(cut.triangles);
        }
    }
    return report;
}
} // namespace ScatterDagProbe
