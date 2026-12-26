#include "Fauna/CreatureRecipe.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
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

std::string readText(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.is_open(), "open " + path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "docs/dev/creature_recipes";
    using namespace Fauna::Authoring;
    using Fauna::Clip;
    using Fauna::clipNames;
    using Json = nlohmann::json;
    const Family& family = quadrupedFamily();
    require(family.plan() == BodyPlan::Quadruped, "quadruped family plan");

    const std::vector<std::string> expected_presets{
        "ungulate", "wolf", "cat", "bear", "boar", "hare", "goat", "squirrel"};
    const auto presets = family.presets();
    for (const auto& expected : expected_presets) {
        require(std::find(presets.begin(), presets.end(), expected) != presets.end(),
                "quadruped preset " + expected);
    }

    const std::vector<std::string> files{
        "bear.json", "boar.json", "hare.json", "mountain_goat.json", "squirrel.json"};
    for (const auto& file : files) {
        const Json json = Json::parse(readText(dir + "/" + file));
        Recipe recipe;
        std::string error;
        require(parseRecipe(json, recipe, error), file + " parses: " + error);
        require(recipe.plan == BodyPlan::Quadruped, file + " plan");
        require(recipe.seed == 1, file + " shared seed");
        require(!recipe.id.empty() && recipe.id.starts_with("animal."), file + " animal ID");

        CreatureSource source;
        require(family.build(recipe, source, error), file + " builds: " + error);
        require(checkSource(source, BodyPlan::Quadruped, error), file + " source checks: " + error);
        const std::vector<Clip> required{
            Clip::Idle, Clip::Walk, Clip::Run, Clip::Graze, Clip::Rest, Clip::Alert};
        for (const Clip required_clip : required) {
            const auto found = std::find_if(source.clips.begin(), source.clips.end(),
                                            [&](const ClipTrack& track) {
                                                return track.clip == required_clip;
                                            });
            require(found != source.clips.end(), file + " required clip " +
                                                  std::string(clipNames[size_t(required_clip)]));
        }
        bool pelvis = false;
        bool role_found = false;
        for (const auto& joint : source.joints) {
            if (!joint.role.empty()) role_found = true;
            pelvis |= joint.role == "pelvis";
        }
        require(role_found, file + " has rig joint roles");
        require(pelvis, file + " preserves pelvis role");

        const Json roundtrip = recipeJson(recipe);
        Recipe parsed_again;
        require(parseRecipe(roundtrip, parsed_again, error), file + " recipe roundtrip");
        require(recipeJson(parsed_again) == roundtrip, file + " recipe JSON stable");
    }

    Json mixed_json = Json::parse(readText(dir + "/bear.json"));
    mixed_json["mix"] = {{"wolf", 0.3}};
    Recipe mixed;
    std::string mixed_error;
    require(parseRecipe(mixed_json, mixed, mixed_error), "quadruped non-empty mix parses");
    require(recipeJson(mixed)["mix"] == mixed_json["mix"], "quadruped mix roundtrip");
    CreatureSource mixed_source;
    require(family.build(mixed, mixed_source, mixed_error), "quadruped mixed build");
    require(checkSource(mixed_source, BodyPlan::Quadruped, mixed_error),
            "quadruped mixed source checks");

    // A valid recipe with an out-of-range family parameter must name that parameter.
    Json bad = Json::parse(readText(dir + "/bear.json"));
    const auto parameters = family.parameters();
    require(!parameters.empty(), "quadruped parameters published");
    const auto& parameter = parameters.front();
    bad["params"][parameter.id] = parameter.high + 1.0;
    Recipe rejected;
    std::string error;
    require(!parseRecipe(bad, rejected, error), "bad quadruped parameter rejected");
    require(error.find("params." + parameter.id) != std::string::npos,
            "bad quadruped parameter names field");

    std::cout << "PASS fauna_quadruped_test (" << g_checks << " checks)\n";
    return 0;
}
