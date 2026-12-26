#include "Fauna/CreatureRecipe.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int passed = 0;
int failed = 0;

void require(bool ok, const std::string &msg) {
    if (ok) {
        ++passed;
    } else {
        ++failed;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}
} // namespace

int main() {
    using namespace Fauna::Authoring;
    using Json = nlohmann::json;

    const Family &quad = quadrupedFamily();
    std::string err;

    // 1. Backward compatibility: unlocked recipe omits "locked" in JSON.
    Recipe base;
    base.id = "animal.lock_test";
    base.plan = BodyPlan::Quadruped;
    base.preset = "wolf";
    base.seed = 7;
    const Json baseJson = recipeJson(base);
    require(!baseJson.contains("locked"), "unlocked recipe omits locked field");

    Recipe parsedBase;
    const bool okBase = parseRecipe(baseJson, parsedBase, err);
    require(okBase, "parse unlocked recipe: " + err);
    require(parsedBase.locked.empty(), "parsed unlocked recipe has empty locked list");

    // 2. Parse + round-trip locked parameter list (deduplicates & sorts).
    Json lockedJson = baseJson;
    lockedJson["locked"] = Json::array({"fur", "height", "fur"});
    Recipe parsedLocked;
    const bool okLocked = parseRecipe(lockedJson, parsedLocked, err);
    require(okLocked, "parse locked recipe: " + err);
    require(parsedLocked.locked.size() == 2 && parsedLocked.locked[0] == "fur" &&
                parsedLocked.locked[1] == "height",
            "locked list deduplicated and sorted");
    const Json roundTrip = recipeJson(parsedLocked);
    require(roundTrip.contains("locked") && roundTrip["locked"].size() == 2,
            "recipeJson emits locked when non-empty");

    // 3. Unknown locked parameter fails closed with field name.
    Json badLocked = baseJson;
    badLocked["locked"] = Json::array({"nonexistent_param"});
    Recipe dummy;
    const bool okBad = parseRecipe(badLocked, dummy, err);
    require(!okBad && err.find("nonexistent_param") != std::string::npos,
            "unknown locked param rejected with field name");

    // 4. switchRecipePreset preserves locked params and updates unlocked ones.
    parsedLocked.params["fur"] = 0.055;
    const Json wolfDefaults = quad.presetParams("wolf");
    const double wolfHeight = wolfDefaults.at("height").get<double>();
    const bool okSwitch = switchRecipePreset(quad, parsedLocked, "bear", err);
    require(okSwitch, "switchRecipePreset wolf->bear: " + err);
    require(parsedLocked.preset == "bear", "preset updated to bear");
    require(parsedLocked.params.contains("fur") &&
                std::abs(parsedLocked.params["fur"].get<double>() - 0.055) < 1e-9,
            "locked custom fur preserved across preset switch");
    require(parsedLocked.params.contains("height") &&
                std::abs(parsedLocked.params["height"].get<double>() - wolfHeight) < 1e-9,
            "locked preset height preserved across preset switch");
    require(!parsedLocked.params.contains("girth"),
            "unlocked param not carried over from old preset");

    // 5. applyRecipeSet preserves locked params on preset & seed change (shared IPC/UI path).
    Recipe viaSet = base;
    const bool okSet1 = applyRecipeSet(
        quad, viaSet,
        {{"locked", Json::array({"height", "colour"})},
         {"height", 0.88},
         {"colour", Json::array({0.2, 0.3, 0.4})}},
        err);
    require(okSet1, "applyRecipeSet lock + edit: " + err);

    const bool okSet2 = applyRecipeSet(quad, viaSet, {{"preset", "cat"}, {"seed", 42}}, err);
    require(okSet2, "applyRecipeSet preset + seed: " + err);
    require(viaSet.preset == "cat" && viaSet.seed == 42, "preset and seed updated");
    require(viaSet.locked.size() == 2, "locks preserved");
    require(viaSet.params.contains("height") &&
                std::abs(viaSet.params["height"].get<double>() - 0.88) < 1e-9,
            "locked height preserved via applyRecipeSet");
    require(viaSet.params.contains("colour") && viaSet.params["colour"].is_array() &&
                std::abs(viaSet.params["colour"][0].get<double>() - 0.2) < 1e-9,
            "locked colour preserved via applyRecipeSet");

    // 6. Reject unknown parameter in applyRecipeSet.locked.
    const bool okBadSet = applyRecipeSet(quad, viaSet, {{"locked", Json::array({"bogus"})}}, err);
    require(!okBadSet && err.find("bogus") != std::string::npos,
            "applyRecipeSet rejects unknown locked param");

    std::printf("fauna_recipe_lock_test: %d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
