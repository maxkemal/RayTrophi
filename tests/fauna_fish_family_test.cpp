#include "Fauna/CreatureRecipe.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    for (size_t i = 0; i < a.images.size(); ++i) {
        if (a.images[i].rgba != b.images[i].rgba) {
            return false;
        }
    }
    for (size_t l = 0; l < 3; ++l) {
        if (a.levels[l].vertices.size() != b.levels[l].vertices.size() ||
            a.levels[l].indices != b.levels[l].indices) {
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
    const Family& fam = fishFamily();
    require(fam.plan() == BodyPlan::Fish, "plan is Fish");
    require(fam.version() >= 1, "version >= 1");

    const auto presets = fam.presets();
    require(presets.size() == 6, "expected 6 fish presets");
    const std::set<std::string> presetSet(presets.begin(), presets.end());
    for (const char* req : {"carp", "trout", "minnow", "perch", "pike", "tropical"}) {
        require(presetSet.contains(req), std::string("missing preset ") + req);
        require(fam.presetParams(req).is_object() && !fam.presetParams(req).empty(),
                std::string("presetParams non-empty for ") + req);
    }

    // 1. All 6 presets x 5 seeds = 30 builds: pass checkSource, triangle budgets <= 4000/600/60,
    //    transparent fin material (clear == true) with semi-transparent alpha in atlas, Swim clip.
    constexpr size_t kBudgets[3] = {4000, 600, 60};
    for (const auto& preset : presets) {
        for (uint64_t seed = 1; seed <= 5; ++seed) {
            Recipe r;
            r.id = "fish." + preset;
            r.plan = BodyPlan::Fish;
            r.preset = preset;
            r.seed = seed;

            CreatureSource src;
            std::string err;
            require(fam.build(r, src, err),
                    "build failed for " + preset + " seed " + std::to_string(seed) + ": " + err);
            require(checkSource(src, BodyPlan::Fish, err),
                    "checkSource failed for " + preset + ": " + err);

            for (size_t l = 0; l < 3; ++l) {
                const size_t tris = src.levels[l].indices.size() / 3;
                require(tris > 0 && tris <= kBudgets[l],
                        preset + " LOD" + std::to_string(l) + " tris=" + std::to_string(tris));
            }
            bool hasClearFin = false;
            for (const auto& m : src.materials) {
                if (m.name == "fin" && m.clear) {
                    hasClearFin = true;
                }
            }
            require(hasClearFin, preset + " must have transparent fin material");

            bool hasTranslucentPixel = false;
            const auto& rgba = src.images.front().rgba;
            for (size_t i = 3; i < rgba.size(); i += 4) {
                if (rgba[i] > 20 && rgba[i] < 210) {
                    hasTranslucentPixel = true;
                    break;
                }
            }
            require(hasTranslucentPixel, preset + " fin atlas must have translucent membrane alpha");

            bool hasSwim = false;
            for (const auto& c : src.clips) {
                if (c.clip == Fauna::Clip::Swim) {
                    hasSwim = true;
                }
            }
            require(hasSwim, preset + " must include Swim clip");
        }
    }

    // 2. Existing 3 species JSONs (carp, trout, minnow) carry valid fish recipes that build cleanly.
    for (const char* file : {"RayTrophiStudio/assets/fauna/fish/carp.json",
                             "RayTrophiStudio/assets/fauna/fish/trout.json",
                             "RayTrophiStudio/assets/fauna/fish/minnow.json"}) {
        std::ifstream f(file);
        require(f.is_open(), std::string("open ") + file);
        const Json doc = Json::parse(f);
        require(doc.contains("model") && doc["model"].contains("recipe"),
                std::string("missing model.recipe in ") + file);
        const Json& rj = doc["model"]["recipe"];
        Recipe r;
        r.id = rj.at("id").get<std::string>();
        r.plan = BodyPlan::Fish;
        r.preset = rj.at("preset").get<std::string>();
        r.seed = rj.value("seed", uint64_t(1));
        r.params = rj.value("params", Json::object());
        CreatureSource src;
        std::string err;
        require(fam.build(r, src, err), std::string("species JSON build failed: ") + file + ": " + err);
    }

    // 3. Determinism + mix test (carp 0.7 + trout 0.3).
    {
        Recipe r;
        r.id = "fish.hybrid";
        r.plan = BodyPlan::Fish;
        r.preset = "carp";
        r.mix = {{"trout", 0.3}};
        r.seed = 19;
        CreatureSource a, b;
        std::string err;
        require(fam.build(r, a, err), "mix a: " + err);
        require(fam.build(r, b, err), "mix b: " + err);
        require(sameSource(a, b), "fish build must be byte-identical for same recipe");
    }

    // 4. Sabotage 1: unknown parameter rejected, names field, out untouched.
    {
        Recipe r;
        r.id = "fish.carp";
        r.plan = BodyPlan::Fish;
        r.preset = "carp";
        r.params = {{"bad_fin_knob", 0.5}};
        CreatureSource out;
        out.joints.push_back({"sentinel", -1, {0, 0, 0}, {0, 0, 0, 1}, ""});
        std::string err;
        require(!fam.build(r, out, err), "unknown param must fail");
        require(err.find("bad_fin_knob") != std::string::npos, "error names bad_fin_knob: " + err);
        require(out.joints.size() == 1 && out.joints[0].name == "sentinel", "out untouched");
    }

    // 5. Sabotage 2: out-of-range length rejected (never silently clamped), names field.
    {
        Recipe r;
        r.id = "fish.pike";
        r.plan = BodyPlan::Fish;
        r.preset = "pike";
        r.params = {{"length", 9.5}};
        CreatureSource out;
        std::string err;
        require(!fam.build(r, out, err), "out-of-range length must fail");
        require(err.find("length") != std::string::npos, "error names length: " + err);
        require(out.joints.empty(), "out untouched on failure");
    }

    std::cout << "PASS fauna_fish_family_test (" << g_checks << " checks, 6 presets x 5 seeds + 3 species JSONs)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << "\n";
    return 2;
}
