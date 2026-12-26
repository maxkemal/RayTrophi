// Standalone CPU policy test. Include source/include and source/src/Viewport.
#include "ForestShadow.h"
#include "ShadowCascadePolicy.h"
#include "Viewport/ScatterShadowPolicy.h"
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>

struct Box {
    bool outside = false;
    bool valid = true;
    bool is_valid() const { return valid; }
};
struct Instance {
    unsigned mask = 1;
    Box worldBBox;
};
struct Frustum {
    bool rejects(const Box& box) const { return box.outside; }
};
struct Mesh {
    unsigned firstInstance = 7;
    unsigned allocatedInstanceSlots = 0;
    bool hasSkinning = false;
    bool scatterLodExempt = false;
    bool isScatterProxy = false;
    bool isScatterGroup = true;
    std::vector<unsigned> instanceIndices;
    struct Buffer { unsigned buffer = 1; };
    Buffer vertexBuffer, matIdBuffer, uvBuffer;
    unsigned vertexCount = 3;
    bool packedPlantIds = false;
    std::string proxyMeshKey = "card";
    std::array<std::string, 2> lodMeshKeys{"lod1", "lod2"};
};
struct Direction {
    float x, y, z;
    Direction operator-(Direction b) const { return {x-b.x, y-b.y, z-b.z}; }
};
struct View {
    unsigned tile = 2;
    bool cascade = true;
    unsigned ordinal = 2;
};
struct Caster {
    Mesh* mesh;
    Mesh* lodOwner = nullptr;
    bool cameraCulled = true;
    ScatterShadowPolicy::Resolved shadowPolicy = ScatterShadowPolicy::resolve({}, true, 5);
};

int main() {
    using namespace ScatterShadowPolicy;
    using Ranges = Backend::ShadowCascadePolicy::Ranges;
    Mesh mesh;
    Caster caster{&mesh};
    assert(targetShadowLodLevel(caster.shadowPolicy, false, 0) == 1);
    assert(targetShadowLodLevel(caster.shadowPolicy, false, 1) == 2);
    assert(targetShadowLodLevel(caster.shadowPolicy, true, 2) == 1);
    Settings manual;
    manual.mode = uint8_t(Mode::All);
    assert(targetShadowLodLevel(resolve(manual, true, 5), false, 2) == 0);
    assert(rejectsView(resolve({}, true, 1), false, 2));
    std::map<std::string, Mesh> library;
    assert(!ForestShadow::distantMesh(mesh, 2, library));
    auto& lod = library["lod2"];
    auto& card = library["card"];
    assert(ForestShadow::distantMesh(mesh, 2, library) == &lod);
    card.packedPlantIds = true;
    assert(ForestShadow::distantMesh(mesh, 2, library) == &card);
    assert(ForestShadow::distantMesh(mesh, 1, library) == &lod);
    std::vector<Instance> trees(10000);
    mesh.allocatedInstanceSlots = unsigned(trees.size());
    mesh.instanceIndices.resize(trees.size());
    std::iota(mesh.instanceIndices.begin(), mesh.instanceIndices.end(), 0u);
    trees[90].mask = 0;
    for (size_t i = 8000; i < trees.size(); ++i) {
        trees[i].worldBBox.outside = true;
    }
    Frustum f;
    View v;
    ForestShadow::Plan<Ranges> plan;
    assert(plan.prepare(caster, v, trees, f, 10007, library));
    Ranges r{};
    assert(plan.select(caster, v, r) && r.kept == 7999 && r.size == 2);
    assert(r.runs[0].count == 90 && r.runs[1].first == 98);
    assert(plan.restPose(true, v) && !plan.restPose(false, v));
    Caster derived{&card, &mesh};
    assert(plan.prepare(derived, v, trees, f, 10007, library));
    assert(!plan.select(derived, v, r));
    assert(!ForestShadow::dense(r, mesh, trees, f, 10006));
    trees[1].worldBBox.valid = false;
    assert(!ForestShadow::dense(r, mesh, trees, f, 10007));
    trees[1].worldBBox.valid = true;
    for (size_t i = 0; i < 500; i += 2) {
        trees[i].mask = 0;
    }
    assert(!ForestShadow::dense(r, mesh, trees, f, 10007));
    assert(r.kept == 7999);
    Direction old{0,1,0};
    assert(ForestShadow::stableLight(Direction{.0001f,1,0}, old, 1024, true).x == 0);
    assert(ForestShadow::stableLight(Direction{.002f,1,0}, old, 1024, true).x > 0);
    assert(ForestShadow::stableLight(Direction{.0001f,1,0}, old, 1024, false).x > 0);
    std::cout << "PASS dense forest, masks, cascade LOD, stable light and fallback";
}
