#include "Fauna/CreatureRecipe.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

using namespace Fauna::Authoring;

void testFamily(const Family& fam, BodyPlan expectedPlan, size_t expectedPresets,
                const std::string& mixA, const std::string& mixB) {
    require(fam.plan() == expectedPlan, "plan match");
    const auto presets = fam.presets();
    require(presets.size() == expectedPresets, "preset count");
    for (const auto& preset : presets) {
        for (uint64_t seed = 1; seed <= 5; ++seed) {
            Recipe r;
            r.id = "test." + preset;
            r.plan = expectedPlan;
            r.preset = preset;
            r.seed = seed;
            CreatureSource src;
            std::string err;
            require(fam.build(r, src, err), preset + " seed " + std::to_string(seed) + ": " + err);
            require(checkSource(src, expectedPlan, err), preset + " checkSource: " + err);
        }
    }
    // Mix test
    {
        Recipe r;
        r.id = "test.mix";
        r.plan = expectedPlan;
        r.preset = mixA;
        r.mix = {{mixB, 0.35}};
        r.seed = 3;
        CreatureSource src;
        std::string err;
        require(fam.build(r, src, err), "mix build: " + err);
    }
    // Sabotage 1: unknown param
    {
        Recipe r;
        r.id = "test.bad";
        r.plan = expectedPlan;
        r.preset = mixA;
        r.params = {{"unknown_knob", 1.0}};
        CreatureSource out;
        std::string err;
        require(!fam.build(r, out, err), "unknown param rejected");
        require(err.find("unknown_knob") != std::string::npos, "names unknown_knob");
        require(out.joints.empty(), "out untouched");
    }
    // Sabotage 2: out-of-range length
    {
        Recipe r;
        r.id = "test.badlen";
        r.plan = expectedPlan;
        r.preset = mixA;
        r.params = {{"length", 99.0}};
        CreatureSource out;
        std::string err;
        require(!fam.build(r, out, err), "out-of-range length rejected");
        require(err.find("length") != std::string::npos, "names length");
    }
}

} // namespace

int main() {
    testFamily(amphibianFamily(), BodyPlan::Amphibian, 4, "frog", "toad");
    testFamily(reptileFamily(), BodyPlan::Reptile, 4, "lizard", "gecko");
    std::cout << "PASS fauna_a7_test (" << g_checks
              << " checks, 4 amphibian + 4 reptile presets x 5 seeds)\n";
    return 0;
}
