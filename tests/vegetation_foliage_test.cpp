// Compares leaves, canopy shading and textures of the C++ generator with upstream buffers.
// Built and run by scripts/vegetation/run_foliage_test.ps1, which also creates the reference dumps.
// Usage: vegetation_foliage_test <dump directory>...
#include "Vegetation/PttFoliage.h"
#include "vegetation_test_io.h"

#include <chrono>

using namespace Vegetation::Ptt;

namespace {

void texture(const std::string& name, const Image& image, const std::filesystem::path& path) {
    const std::vector<uint8_t> want = load<uint8_t>(path);
    if (want.size() != image.rgba.size()) return check(false, name + " size");
    size_t histogram[256] = {}, flipped = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const int d = std::abs(static_cast<int>(want[i]) - image.rgba[i]);
        ++histogram[d];
        if (i % 4u == 3u && d == 255) ++flipped;
    }
    size_t above = 0, different = 0;
    int largest = 0;
    for (int d = 1; d < 256; ++d) {
        different += histogram[d];
        if (d > 2) above += histogram[d];
        if (histogram[d]) largest = d;
    }
    std::printf("  %-12s %4u px  %zu bytes different, %zu above 2/255, max %d, %zu flipped alpha\n", name.c_str(),
                image.size, different, above, largest, flipped);
    check(above * 1000u <= want.size(), name + ": p99.9 above 2/255");
}

void run(const std::filesystem::path& dir) {
    std::printf("%s\n", dir.filename().string().c_str());
    Recipe recipe;
    std::string error;
    if (!makeRecipe(loadRecipe(dir / "recipe.json"), recipe, error)) return check(false, "recipe: " + error);

    // Leaf random streams, including those of extra shoots.
    GrowthTopology tree;
    LeafMesh leaves;
    check(growTree(recipe, tree) && meshLeaves(recipe, tree, leaves), "leaves");
    const std::vector<double> streams = load<double>(dir / "streams.bin");
    std::multiset<std::pair<double, double>> expected;
    for (size_t i = 0; i + 1u < streams.size(); i += 2u) expected.emplace(streams[i], streams[i + 1u]);
    for (const StreamUse& use : leaves.streams)
        check(expected.count({use.seed, static_cast<double>(use.draws)}) > 0u,
              "leaf stream " + std::to_string(use.seed) + " draws " + std::to_string(use.draws));

    const auto begin = std::chrono::steady_clock::now();
    const BuildResult result = build(recipe);
    const auto end = std::chrono::steady_clock::now();
    std::printf("  %u leaves, %zu leaf streams, full build %.0f ms\n", leaves.leaves, leaves.streams.size(),
                std::chrono::duration<double, std::milli>(end - begin).count());
    if (!result.ok() || result.parts.size() != 2u) return check(false, "build: " + result.error);
    const Part& bark = result.parts[0];
    const Part& leaf = result.parts[1];
    std::vector<uint32_t> indices;
    if (leaf.position.size() / 3u < 65535u)
        for (const uint16_t index : load<uint16_t>(dir / "leaf.index.bin")) indices.push_back(index);
    else
        indices = load<uint32_t>(dir / "leaf.index.bin");
    check(indices == leaf.indices, "leaf indices differ");
    compare("position", leaf.position, load<float>(dir / "leaf.position.bin"), 1e-5 * recipe.height);
    compare("normal", leaf.normal, load<float>(dir / "leaf.normal.bin"), 1e-5);
    compare("uv", leaf.uv, load<float>(dir / "leaf.uv.bin"), 1e-5);
    compare("leaf color", leaf.color, load<float>(dir / "leaf.color.bin"), 1e-4);
    compare("bark color", bark.color, load<float>(dir / "bark.color.bin"), 1e-4);
    for (size_t i = 0; i < 2u; ++i) {
        const std::string part = i ? "leaf" : "bark";
        const Material& m = result.materials[i];
        texture(part + ".albedo", m.albedo, dir / (part + ".map.albedo.bin"));
        texture(part + ".normal", m.normal, dir / (part + ".map.normal.bin"));
        texture(part + ".orm", m.orm, dir / (part + ".map.orm.bin"));
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) run(argv[i]);
    if (argc < 2) check(false, "no dumps given");
    std::printf(failures ? "%d FAILED\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
