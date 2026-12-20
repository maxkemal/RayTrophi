// Compares the C++ tree growth and bark geometry with upstream buffers.
// Built and run by scripts/vegetation/run_wood_test.ps1, which also creates the reference dumps.
// Usage: vegetation_wood_test <dump directory>...
#include "Vegetation/PttGrow.h"
#include "Vegetation/VegetationBuild.h"
#include "vegetation_test_io.h"

#include <chrono>

using namespace Vegetation::Ptt;

namespace {

bool sameMesh(const WoodMesh& a, const WoodMesh& b) {
    return a.position == b.position && a.normal == b.normal && a.color == b.color && a.uv == b.uv &&
           a.joint == b.joint && a.youngSkin == b.youngSkin && a.indices == b.indices;
}

void run(const std::filesystem::path& dir) {
    std::printf("%s\n", dir.filename().string().c_str());
    Recipe recipe;
    std::string error;
    if (!makeRecipe(loadRecipe(dir / "recipe.json"), recipe, error)) return check(false, "recipe: " + error);
    std::printf("  species %s, seed %.0f\n", recipe.species.c_str(), recipe.seed);
    check(unportedWoodFeature(recipe).empty(), unportedWoodFeature(recipe));

    GrowthTopology tree;
    WoodMesh wood;
    const auto begin = std::chrono::steady_clock::now();
    check(growTree(recipe, tree), "growTree");
    const auto middle = std::chrono::steady_clock::now();
    check(meshWood(recipe, tree, wood), "meshWood");
    const auto end = std::chrono::steady_clock::now();
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("  %zu limbs, %u vertices, %zu triangles, %u cap vertices; growth %.1f ms, mesh %.1f ms\n",
                tree.limbs.size(), wood.vertexCount(), wood.indices.size() / 3u, wood.capVertices, ms(begin, middle),
                ms(middle, end));

    // Streams. Upstream also lists the leaf streams, which belong to the next port step.
    const std::vector<double> streams = load<double>(dir / "streams.bin");
    std::vector<StreamUse> own = tree.streams;
    own.insert(own.end(), wood.streams.begin(), wood.streams.end());
    std::multiset<std::pair<double, double>> expected;
    for (size_t i = 0; i + 1u < streams.size(); i += 2u) expected.emplace(streams[i], streams[i + 1u]);
    for (const StreamUse& use : own) {
        const auto it = expected.find({use.seed, static_cast<double>(use.draws)});
        check(it != expected.end(), "stream " + std::to_string(use.seed) + " draws " + std::to_string(use.draws));
        if (it != expected.end()) expected.erase(it);
    }
    std::set<double> leafSeeds{recipe.seed + 893.0, recipe.seed + 4127.0};
    for (const ShootSite& site : tree.shoots)
        if (site.ownStream) leafSeeds.insert(site.leafSeed);
    // Close-up leaf geometry samples a 128 x 128 leaf texture, which restarts both seeds.
    const std::set<std::pair<double, double>> leafTexture{{recipe.seed, 16384.0}, {recipe.seed + 13.0, 65536.0}};
    for (const auto& [seed, draws] : expected)
        check(leafSeeds.count(seed) == 1u || (recipe.detail == "closeup" && leafTexture.count({seed, draws}) == 1u), "unexplained upstream stream " + std::to_string(seed));
    std::printf("  %zu streams, %zu left for leaves\n", own.size(), expected.size());

    // Limb by limb, so a drift shows where it starts.
    const std::vector<double> limbs = load<double>(dir / "limbs.bin");
    check(limbs.size() == tree.limbs.size() * 5u, "limb count");
    for (size_t i = 0; i < tree.limbs.size() && i * 5u + 4u < limbs.size(); ++i) {
        const double* l = &limbs[i * 5u];
        const GrowthLimb& limb = tree.limbs[i];
        const std::string where = "limb " + std::to_string(i) + " " + limb.id + ": ";
        check(l[0] == limb.level, where + "level");
        check(std::fabs(l[1] - limb.radius) <= 1e-12, where + "radius");
        check(l[2] == wood.limbDraws[i], where + "draws");
        check(l[3] == wood.limbFirstVertex[i] && l[4] == wood.limbVertices[i], where + "vertices");
    }

    const std::vector<uint16_t> grids = load<uint16_t>(dir / "bark.lodGrids.bin");
    const std::vector<float> links = load<float>(dir / "bark.rigLinks.bin");
    check(grids.size() == wood.grids.size() * 3u && links.size() == grids.size(), "grid count");
    for (size_t i = 0; i < wood.grids.size() && i * 3u + 2u < (std::min)(grids.size(), links.size()); ++i) {
        const WoodGrid& g = wood.grids[i];
        const std::string where = "grid " + std::to_string(i) + ": ";
        check(grids[i * 3u] == g.segments + g.extra && grids[i * 3u + 1u] == g.sides && grids[i * 3u + 2u] == g.level,
              where + "size");
        check(links[i * 3u] == static_cast<float>(g.parent), where + "parent");
        check(std::fabs(links[i * 3u + 1u] - static_cast<float>(g.attach)) <= 1e-6f, where + "attachment");
        check(links[i * 3u + 2u] == static_cast<float>(g.extra), where + "collar rows");
    }

    // three.js stores 16-bit indices below 65535 vertices.
    std::vector<uint32_t> indices;
    if (wood.vertexCount() < 65535u)
        for (const uint16_t index : load<uint16_t>(dir / "bark.index.bin")) indices.push_back(index);
    else
        indices = load<uint32_t>(dir / "bark.index.bin");
    check(indices == wood.indices, "indices differ");

    compare("position", wood.position, load<float>(dir / "bark.position.bin"), 1e-5 * recipe.height);
    compare("normal", wood.normal, load<float>(dir / "bark.normal.bin"), 1e-5);
    compare("uv", wood.uv, load<float>(dir / "bark.uv.bin"), 1e-5);
    compare("tint", wood.color, load<float>(dir / "bark.tintBeforeShade.bin"), 1e-5);
    compare("joint", wood.joint, load<float>(dir / "bark.joint.bin"), 1e-5);
    compare("youngSkin", wood.youngSkin, load<float>(dir / "bark.youngSkin.bin"), 1e-5);

    std::set<std::string> ids;
    for (const GrowthLimb& limb : tree.limbs) {
        ids.insert(limb.id);
        const int32_t index = static_cast<int32_t>(&limb - tree.limbs.data());
        check(limb.parent < index, limb.id + ": parent after child");
        if (limb.parent >= 0)
            check(limb.id.rfind(tree.limbs[static_cast<size_t>(limb.parent)].id + "/", 0) == 0, limb.id + ": parent id");
    }
    check(ids.size() == tree.limbs.size(), "limb ids are not unique");

    GrowthTopology tree2;
    WoodMesh wood2;
    check(growTree(recipe, tree2) && meshWood(recipe, tree2, wood2) && sameMesh(wood, wood2), "second build differs");

    // Another seed and one more branch keep every existing id.
    Recipe changed = recipe;
    changed.seed += 1.0;
    changed.branches += 1.0;
    changed.height *= 1.5;
    GrowthTopology tree3;
    growTree(changed, tree3);
    std::set<std::string> ids3;
    for (const GrowthLimb& limb : tree3.limbs) ids3.insert(limb.id);
    if (recipe.height <= 10.0)
        check(std::includes(ids3.begin(), ids3.end(), ids.begin(), ids.end()), "ids lost after a recipe change");
}

void contract() {
    std::printf("contract\n");
    Recipe recipe;
    std::string error;
    check(makeRecipe({{"species", "English Oak"}}, recipe, error), error);
    const BuildResult full = build(recipe);
    check(full.ok() && full.parts.size() == 2u && full.materials.size() == 2u && full.limbs.size() == 1711u, "full build");
    const std::atomic<bool> cancel{true};
    check(build(recipe, &cancel).error == "Cancelled", "cancel");
    for (const auto& [field, value] : std::vector<std::pair<std::string, std::string>>{
             {"habit", "old"}, {"barkType", "plate"}, {"shape", "pine"}, {"organ", "fruit"}, {"branchCards", "single"},
             {"detail", "closeup"}, {"leafForm", "lance"}}) {
        check(makeRecipe({{"species", "English Oak"}, {field, value}}, recipe, error), error);
        const BuildResult refused = build(recipe);
        check(refused.error.rfind(field + ":", 0) == 0 && refused.parts.empty(), field + " is not refused");
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) run(argv[i]);
    if (argc < 2) check(false, "no dumps given");
    contract();
    std::printf(failures ? "%d FAILED\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
