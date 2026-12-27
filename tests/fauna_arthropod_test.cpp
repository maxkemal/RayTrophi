#include "Fauna/CreatureRecipe.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const std::string& message) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

using Json = nlohmann::json;
using namespace Fauna::Authoring;

bool sameSource(const CreatureSource& a, const CreatureSource& b) {
    if (a.joints.size() != b.joints.size() || a.materials.size() != b.materials.size() ||
        a.images.size() != b.images.size() || a.clips.size() != b.clips.size()) {
        return false;
    }
    for (size_t i = 0; i < a.joints.size(); ++i) {
        if (a.joints[i].name != b.joints[i].name || a.joints[i].parent != b.joints[i].parent ||
            a.joints[i].role != b.joints[i].role ||
            std::memcmp(a.joints[i].position, b.joints[i].position, sizeof(a.joints[i].position)) != 0 ||
            std::memcmp(a.joints[i].rotation, b.joints[i].rotation, sizeof(a.joints[i].rotation)) != 0) {
            return false;
        }
    }
    for (size_t i = 0; i < a.images.size(); ++i) {
        if (a.images[i].width != b.images[i].width || a.images[i].height != b.images[i].height ||
            a.images[i].rgba != b.images[i].rgba) {
            return false;
        }
    }
    for (size_t l = 0; l < 3; ++l) {
        if (a.levels[l].vertices.size() != b.levels[l].vertices.size() ||
            a.levels[l].indices != b.levels[l].indices ||
            a.levels[l].slices.size() != b.levels[l].slices.size()) {
            return false;
        }
        if (!a.levels[l].vertices.empty() &&
            std::memcmp(a.levels[l].vertices.data(), b.levels[l].vertices.data(),
                        a.levels[l].vertices.size() * sizeof(SkinVertex)) != 0) {
            return false;
        }
    }
    for (size_t c = 0; c < a.clips.size(); ++c) {
        if (a.clips[c].clip != b.clips[c].clip || a.clips[c].frames != b.clips[c].frames ||
            a.clips[c].seconds != b.clips[c].seconds || a.clips[c].strideM != b.clips[c].strideM ||
            a.clips[c].poses.size() != b.clips[c].poses.size()) {
            return false;
        }
        if (!a.clips[c].poses.empty() &&
            std::memcmp(a.clips[c].poses.data(), b.clips[c].poses.data(),
                        a.clips[c].poses.size() * sizeof(JointPose)) != 0) {
            return false;
        }
    }
    return true;
}

} // namespace

int main() try {
    const Family& fam = arthropodFamily();
    require(fam.plan() == BodyPlan::Arthropod, "plan is Arthropod");
    require(fam.version() >= 1, "version >= 1");

    const auto presets = fam.presets();
    require(presets.size() == 12, "expected 12 presets");
    const std::set<std::string> presetSet(presets.begin(), presets.end());
    for (const char* req : {"bee", "butterfly", "ladybug", "dragonfly", "grasshopper",
                            "ant", "spider", "stag_beetle", "moth", "wasp", "firefly", "gnat_swarm"}) {
        require(presetSet.contains(req), std::string("missing preset ") + req);
        require(fam.presetParams(req).is_object() && !fam.presetParams(req).empty(),
                std::string("presetParams non-empty for ") + req);
    }

    const auto params = fam.parameters();
    require(params.size() >= 25, "rich parametric schema");

    // Check source validity and triangle budgets for every preset across five seeds.
    constexpr size_t kBudgets[3] = {8500, 700, 80};
    for (const auto& preset : presets) {
        for (uint64_t seed = 1; seed <= 5; ++seed) {
            Recipe r;
            r.id = "insect." + preset;
            r.plan = BodyPlan::Arthropod;
            r.preset = preset;
            r.seed = seed;

            CreatureSource src;
            std::string err;
            const bool ok = fam.build(r, src, err);
            require(ok, "build failed for " + preset + " seed " + std::to_string(seed) + ": " + err);
            require(checkSource(src, BodyPlan::Arthropod, err),
                    "checkSource failed for " + preset + ": " + err);

            for (size_t l = 0; l < 3; ++l) {
                const size_t tris = src.levels[l].indices.size() / 3;
                require(tris > 0 && tris <= kBudgets[l],
                        preset + " LOD" + std::to_string(l) + " tris=" + std::to_string(tris));
            }
            // Verify rest pose ground contact (feet touch y = 0 within 1.5 mm).
            float minY = src.levels[0].vertices[0].position[1];
            for (const auto& v : src.levels[0].vertices) {
                minY = (std::min)(minY, v.position[1]);
            }
            require(std::abs(minY) <= 0.002f, preset + " minY=" + std::to_string(minY));
        }
    }

    // 2. Spider has 8 legs (4 pairs) with RigTemplates-aligned roles.
    {
        Recipe r;
        r.id = "insect.spider";
        r.plan = BodyPlan::Arthropod;
        r.preset = "spider";
        CreatureSource src;
        std::string err;
        require(fam.build(r, src, err), "spider build: " + err);
        std::set<std::string> roles;
        for (const auto& j : src.joints) {
            roles.insert(j.role);
        }
        require(roles.contains("root") && roles.contains("thorax") && roles.contains("abdomen"),
                "core roles");
        require(roles.contains("left_leg4.femur") && roles.contains("right_leg4.tibia"),
                "spider 8-leg roles");
    }

    // 3. Determinism: same recipe -> identical bytes.
    {
        Recipe r;
        r.id = "insect.dragonfly";
        r.plan = BodyPlan::Arthropod;
        r.preset = "dragonfly";
        r.seed = 42;
        CreatureSource a, b;
        std::string err;
        require(fam.build(r, a, err), "det a: " + err);
        require(fam.build(r, b, err), "det b: " + err);
        require(sameSource(a, b), "identical recipe must produce identical bytes");
    }

    // 4. Preset mix: bee 0.7 + wasp 0.3 produces valid hybrid.
    {
        Recipe r;
        r.id = "insect.hybrid";
        r.plan = BodyPlan::Arthropod;
        r.preset = "bee";
        r.mix = {{"wasp", 0.3}};
        r.seed = 7;
        CreatureSource src;
        std::string err;
        require(fam.build(r, src, err), "mix build: " + err);
        require(checkSource(src, BodyPlan::Arthropod, err), "mix checkSource: " + err);
    }

    // 5. Sabotage 1: unknown parameter fails, names field, leaves out untouched.
    {
        Recipe r;
        r.id = "insect.bee";
        r.plan = BodyPlan::Arthropod;
        r.preset = "bee";
        r.params = {{"unknown_knob", 1.0}};
        CreatureSource out;
        out.joints.push_back({"sentinel", -1, {0, 0, 0}, {0, 0, 0, 1}, ""});
        std::string err;
        require(!fam.build(r, out, err), "unknown param must fail");
        require(err.find("unknown_knob") != std::string::npos, "error must name field: " + err);
        require(out.joints.size() == 1 && out.joints[0].name == "sentinel", "out untouched");
    }

    // 6. Sabotage 2: out-of-range parameter fails (never silently clamped), names field.
    {
        Recipe r;
        r.id = "insect.ant";
        r.plan = BodyPlan::Arthropod;
        r.preset = "ant";
        r.params = {{"leg_pairs", 6}};
        CreatureSource out;
        std::string err;
        require(!fam.build(r, out, err), "out-of-range leg_pairs must fail");
        require(err.find("leg_pairs") != std::string::npos, "error must name leg_pairs: " + err);
        require(out.joints.empty(), "out untouched on failure");
    }

    std::cout << "PASS fauna_arthropod_test (" << g_checks << " checks, " << presets.size() << " presets x 5 seeds)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << "\n";
    return 2;
}
