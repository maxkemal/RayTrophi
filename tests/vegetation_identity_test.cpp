#define SDL_MAIN_HANDLED
#include "Vegetation/ScatterIdentityIO.h"
#include "TerrainSystem.h"
#include "Triangle.h"
#include "GpuFoliageScatter.h"
#include <iostream>
#include <type_traits>

// Triangle's virtual intersection and skinning paths are outside this test.
extern const float EPSILON = 1e-7f;
Material* MaterialManager::getMaterial(uint16_t) const { return nullptr; }
std::shared_ptr<Material> MaterialManager::getMaterialShared(uint16_t) const { return {}; }
uint16_t MaterialManager::getOrCreateMaterialID(const std::string&, std::shared_ptr<Material>) {
    return 0;
}
bool TriangleMesh::hasSkinWeights() const { return false; }

static_assert(std::is_nothrow_move_constructible_v<InstanceGroup>);
namespace FoliageGPU {
int scatterFillTerrainGPU(InstanceGroup&, TerrainObject*, bool& completed) {
    completed = false;
    return 0;
}
}

static void check(bool ok, int line) {
    if (!ok) {
        std::cerr << "FAIL scatter identity line " << line << std::endl;
        std::exit(1);
    }
}
#define CHECK(condition) check((condition), __LINE__)

static bool same(const Vec3& a, const Vec3& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

static void compare(const InstanceGroup& a, const InstanceGroup& b, size_t minimum) {
    size_t common = 0;
    std::unordered_map<uint32_t, size_t> index;
    for (size_t i = 0; i < a.instances.size(); ++i) {
        CHECK(index.emplace(a.scatter.keys.at(i).candidate, i).second);
    }
    std::unordered_set<LiveWorld::EntityKey, LiveWorld::EntityKeyHash> seen;
    for (size_t i = 0; i < b.instances.size(); ++i) {
        const auto& key = b.scatter.keys.at(i);
        CHECK(seen.insert(key).second);
        const auto it = index.find(key.candidate);
        if (it == index.end()) continue;
        const auto& x = a.instances[it->second];
        const auto& y = b.instances[i];
        CHECK(key == a.scatter.keys[it->second]);
        CHECK(same(x.position, y.position) && same(x.rotation, y.rotation));
        CHECK(same(x.scale, y.scale) && x.source_index == y.source_index);
        ++common;
    }
    CHECK(common >= minimum);
}

int main() {
    using namespace Vegetation::ScatterIO;
    InstanceGroup group;
    TerrainObject terrain;
    terrain.heightmap.width = terrain.heightmap.height = 16;
    terrain.heightmap.data.resize(256);
    group.sources.resize(2);
    group.sources[1].settings.y_offset_max = 2.0f;
    auto& bs = group.brush_settings;
    bs.edge_margin = 0.0f;
    bs.min_distance = 0.35f;
    bs.target_count = 1500;
    CHECK(group.scatterFillTerrain(&terrain) == 1500);
    InstanceGroup sparse;
    sparse.scatter.id = group.scatter.id;
    sparse.sources = group.sources;
    sparse.brush_settings = bs;
    sparse.brush_settings.target_count = 850;
    sparse.brush_settings.density_mask_attribute = "density";
    terrain.analysisFields["density"] = std::make_shared<std::vector<float>>(256, 0.375f);
    CHECK(sparse.scatterFillTerrain(&terrain) == 850);
    compare(group, sparse, 350);

    // Use a known decision buffer to test the actual GPU host compaction path.
    InstanceGroup gpu;
    gpu.scatter.id = group.scatter.id;
    gpu.brush_settings = sparse.brush_settings;
    gpu.sources = sparse.sources;
    std::vector<uint32_t> decisions(10000);
    for (uint32_t i = 0; i < decisions.size(); ++i) {
        if (FoliageGPU::candidateRandom01(bs.seed, i, 0) <= 0.375f) decisions[i] = 0x80000000u;
    }
    uint32_t accepted = 0;
    CHECK(gpu.compactTerrain(&terrain, &decisions, accepted) == 850);
    compare(sparse, gpu, 850);
    CHECK(sparse.scatter.keys == gpu.scatter.keys);
    CHECK(sparse.scatterFillTerrain(&terrain) == 850);
    compare(group, sparse, 350);

    // Reject the upper face in the second fill. Sampling on the lower face
    // must still use exactly the same barycentrics and appearance.
    std::vector<std::shared_ptr<Triangle>> faces;
    const Vec3 up(0, 1, 0);
    for (const float y : {0.f, 10.f}) {
        faces.push_back(std::make_shared<Triangle>(
            Vec3(-50, y, -50), Vec3(50, y, -50), Vec3(-50, y, 50),
            up, up, up, Vec2(), Vec2(), Vec2(), uint16_t(0)));
    }
    InstanceGroup mesh;
    mesh.sources = group.sources;
    mesh.brush_settings.target_count = 500;
    CHECK(mesh.scatterFillMesh(faces) == 500);
    InstanceGroup low;
    low.scatter.id = mesh.scatter.id;
    low.sources = mesh.sources;
    low.brush_settings.target_count = 300;
    low.brush_settings.height_max = 5;
    CHECK(low.scatterFillMesh(faces) == 300);
    compare(mesh, low, 175);

    InstanceTransform t;
    t.position = Vec3(-0.1f, 0, 8.0f);
    group.addInstances({t, t});
    const auto brush = group.scatter.keys.back();
    CHECK(brush.source == group.scatter.brush() && brush.candidate == 1);
    CHECK(brush.cell.x == -1 && brush.cell.z == 1);
    group.instances.back().position.x = -30;
    group.removeInstancesInRadius(t.position, 0.01f);
    CHECK(group.scatter.keys.back() == brush && group.scatter.keys.size() == 1501);
    const auto saved = encode(group.scatter);
    const auto refill = encode(gpu.scatter);
    group.swapPlacements(gpu.instances, gpu.initial_instances, gpu.scatter.keys);
    CHECK(group.instances.size() == 850 && group.scatter.next_brush == 2);
    group.swapPlacements(gpu.instances, gpu.initial_instances, gpu.scatter.keys);
    CHECK(encode(group.scatter) == saved && encode(gpu.scatter) == refill);
    CHECK(group.initial_instances.size() == group.instances.size());
    CHECK(group.instances.back().position.x == -30);
    CHECK(group.initial_instances.back().position.x == -0.1f);
    InstanceGroup copy = group;
    CHECK(copy.scatter.id != group.scatter.id);
    CHECK(copy.scatter.keys.front().source == copy.scatter.source());
    CHECK(copy.scatter.keys.back().source == copy.scatter.brush());
    assignSource(copy, group.scatter.id, {});
    CHECK(decode(copy, saved) && copy.scatter.keys == group.scatter.keys);
    CHECK(!decode(copy, "2;B0,0,0;B0,0,0;"));
    CHECK(!decode(copy, "2;B2,0,0;"));
    CHECK(!decode(copy, "4294967297;"));
    copy.clearInstances();
    CHECK(copy.scatter.keys.empty());
    copy.addInstance(t);
    CHECK(copy.scatter.keys.back().candidate == 2);

    copy.id = 42;
    assignSource(copy, {}, {});
    CHECK(copy.scatter.id == "legacy:42");
    CHECK(decode(copy, {}) && copy.scatter.keys[0].candidate == 0);
    std::vector<InstanceGroup> previous;
    previous.push_back(std::move(copy));
    assignSource(group, "legacy:42", previous);
    CHECK(group.scatter.id != previous[0].scatter.id);
    std::cout << "PASS P1 terrain, mesh, spacing, appearance, append, brush, undo, copy, RTP keys, legacy"
              << std::endl;
    return 0;
}
