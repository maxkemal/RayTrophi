#pragma once

#include "Viewport/ScatterLodBuilder.h"
#include "Viewport/ScatterLodCache.h"

inline void checkPlantLodTint(const Vegetation::Part& leaf) {
    using namespace PlantVertexTint;
    ScatterLodBuilder::Input in;
    in.positions = leaf.position.data();
    in.normals = leaf.normal.data();
    in.vertexCount = leaf.position.size() / 3;
    in.indices = leaf.indices.data();
    in.indexCount = leaf.indices.size();
    in.foliage = true;
    std::vector<uint32_t> words;
    std::vector<float> labels;
    // Encode a unique vertex label in the test UVs. Widening moves positions,
    // so nearest-position matching cannot prove which leaf survived.
    for (size_t i = 0; i < in.vertexCount; ++i) {
        const auto* c = leaf.color.data() + 3 * i;
        words.push_back(pack(23, c[0], c[1], c[2]));
        labels.insert(labels.end(), {static_cast<float>(i), 0.f});
    }
    in.matIds = words.data();
    in.uvs = labels.data();
    constexpr uint32_t seed = 769;
    const auto source = ScatterLodCache::sourceKey(in, seed);
    words.front() ^= 1u << 16;
    check(source != ScatterLodCache::sourceKey(in, seed), "colour-only edit invalidates LOD");
    words.front() ^= 1u << 16;
    for (const float keep : {0.55f, 0.22f}) {
        ScatterLodBuilder::Output out;
        const bool ok = ScatterLodBuilder::build(in, keep, seed, out, nullptr);
        check(ok && !out.usedSimplifier && !out.matIds.empty(), "leaf thinning");
        if (!ok || out.uvs.size() != out.matIds.size() * 2) {
            check(false, "missing LOD vertex attributes");
            continue;
        }
        for (size_t i = 0; i < out.matIds.size(); ++i) {
            const auto v = static_cast<size_t>(out.uvs[i * 2]);
            check(v < words.size() && out.matIds[i] == words[v] &&
                  material(out.matIds[i]) == 23, "retained leaf tint and material");
        }
        const auto key = ScatterLodCache::levelKey(source, keep);
        ScatterLodBuilder::Output cached;
        check(ScatterLodCache::save(key, out) && ScatterLodCache::load(key, cached) &&
              out.matIds == cached.matIds, "LOD cache preserves tint");
        std::printf("LOD tint %.2f: %zu vertices\n", keep, out.matIds.size());
    }

    // A single connected, differently coloured sheet must still simplify.
    std::vector<float> points;
    std::vector<uint32_t> indices;
    words.clear();
    constexpr uint32_t side = 20;
    for (uint32_t y = 0; y < side; ++y) {
        for (uint32_t x = 0; x < side; ++x) {
            points.insert(points.end(), {float(x), float(y), 0.f});
            words.push_back(pack(42, x / 10.f, y / 10.f, (x + y) / 20.f));
            if (x && y) {
                const auto v = y * side + x;
                indices.insert(indices.end(), {v-side-1, v-side, v, v-side-1, v, v-1});
            }
        }
    }
    in = {};
    in.positions = points.data();
    in.vertexCount = words.size();
    in.indices = indices.data();
    in.indexCount = indices.size();
    in.matIds = words.data();
    in.foliage = true;
    ScatterLodBuilder::Output colored, plain;
    check(ScatterLodBuilder::build(in, 0.5f, seed, colored, nullptr) && colored.usedSimplifier,
          "connected foliage uses QEM");
    std::fill(words.begin(), words.end(), 42u);
    check(ScatterLodBuilder::build(in, 0.5f, seed, plain, nullptr) &&
          plain.positions == colored.positions && plain.indices == colored.indices,
          "variation does not alter QEM topology");
    check(!colored.matIds.empty() && std::all_of(colored.matIds.begin(), colored.matIds.end(),
          [](uint32_t word) { return tagged(word) && material(word) == 42; }), "QEM tint");
    check(interpolate(pack(8, 0, 0, 0), pack(8, 1, 1, 1), 0.5) == pack(8, .5f, .5f, .5f),
          "QEM blends in linear space");
}
