#include "Fauna/CreatureRecipe.h"
#include "Fauna/CreatureModel.h"
#include "../RayTrophiStudio/source/src/Fauna/Authoring/AuthoringKit.h"
#include "../RayTrophiStudio/source/src/Fauna/Authoring/RecipeBake.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

CreatureSource makeSource(const Recipe& recipe) {
    CreatureSource out;
    Kit::joint(out, "root", -1, {0, 0, 0}, "pelvis");
    out.materials.push_back({"body", -1, {0.6f, 0.4f, 0.2f, 1.f}, 0.7f, false});
    for (unsigned level = 0; level < 3; ++level) {
        auto& mesh = out.levels[level];
        const float scale = 1.f - static_cast<float>(level) * 0.1f;
        const auto a = Kit::vertex(mesh, {-0.5f * scale, 0.f, 0.f}, {0, 1, 0}, 0, 0, 0);
        const auto b = Kit::vertex(mesh, {0.5f * scale, 0.f, 0.f}, {0, 1, 0}, 1, 0, 0);
        const auto c = Kit::vertex(mesh, {0.f, 0.5f * scale, 0.f}, {0, 1, 0}, 0.5f, 1, 0);
        Kit::triangle(mesh, 0, a, b, c);
    }
    ClipTrack idle;
    idle.clip = Fauna::Clip::Idle;
    idle.seconds = 1.f;
    idle.frames = 2;
    idle.poses.resize(2);
    idle.poses[1].position[1] = static_cast<float>(1 + recipe.seed % 3) * 0.01f;
    out.clips.push_back(std::move(idle));
    return out;
}

class MockFamily final : public Family {
  public:
    BodyPlan plan() const override { return BodyPlan::Quadruped; }
    uint32_t version() const override { return 17; }
    std::vector<std::string> presets() const override { return {"wolf", "cat"}; }

    std::vector<Parameter> parameters() const override {
        return {
            {"length", "Length", "Body", "m", Parameter::Type::Number, 1.0, 0.5, 2.0},
            {"colour", "Colour", "Coat", "", Parameter::Type::Colour, {0.5, 0.5, 0.5},
             0, 1},
            {"legs", "Legs", "Legs", "", Parameter::Type::Integer, 4, 2, 8},
            {"gait", "Gait", "Motion", "", Parameter::Type::Choice, "walk", 0, 0,
             {"walk", "run"}},
            {"fur", "Fur", "Coat", "", Parameter::Type::Toggle, true, 0, 1},
        };
    }

    Json presetParams(const std::string& preset) const override {
        if (preset == "wolf") {
            return {{"length", 1.4}, {"colour", {0.2, 0.3, 0.4}}, {"legs", 4}};
        }
        if (preset == "cat") {
            return {{"length", 0.8}, {"colour", {0.8, 0.6, 0.3}}, {"legs", 4}};
        }
        return Json::object();
    }

    bool build(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        if (!recipe.params.contains("length")) {
            error = "params.length";
            return false;
        }
        out = makeSource(recipe);
        error.clear();
        return true;
    }
};

std::vector<uint8_t> bytesOf(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.is_open(), "open GLB");
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

bool sameModel(const Fauna::CreatureModel& a, const Fauna::CreatureModel& b) {
    const auto sameBytes = [](const auto& x, const auto& y) {
        return x.size() == y.size() &&
               (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0);
    };
    if (!sameBytes(a.surface, b.surface) || !sameBytes(a.roughness, b.roughness) ||
        !sameBytes(a.furMetres, b.furMetres) || !sameBytes(a.materialOffsets, b.materialOffsets) ||
        !sameBytes(a.textureWords, b.textureWords) || !sameBytes(a.poses, b.poses)) {
        return false;
    }
    for (size_t i = 0; i < a.detail.size(); ++i) {
        if (!sameBytes(a.detail[i].indices, b.detail[i].indices) ||
            !sameBytes(a.detail[i].slices, b.detail[i].slices)) {
            return false;
        }
    }
    for (size_t i = 0; i < a.clips.size(); ++i) {
        const auto& x = a.clips[i];
        const auto& y = b.clips[i];
        if (x.firstFrame != y.firstFrame || x.frames != y.frames || x.seconds != y.seconds ||
            x.strideM != y.strideM || x.resolved != y.resolved) {
            return false;
        }
    }
    return a.low[0] == b.low[0] && a.low[1] == b.low[1] && a.low[2] == b.low[2] &&
           a.high[0] == b.high[0] && a.high[1] == b.high[1] && a.high[2] == b.high[2];
}

} // namespace

int main() {
    MockFamily family;
    std::string error;

    // Mix endpoints and interpolation, including explicit values that must not be blended.
    Recipe zero{"mock.creature", BodyPlan::Quadruped, "wolf", {{"cat", 0.0}}, 3, Json::object()};
    require(recipeJson(zero).at("mix") == zero.mix, "mix preserved by recipeJson");
    require(resolveMix(family, zero, error), "mix zero accepted");
    require(zero.params["length"] == 1.4 && zero.params["colour"] == Json({0.2, 0.3, 0.4}),
            "mix zero is base preset");

    Recipe one{"mock.creature", BodyPlan::Quadruped, "wolf", {{"cat", 1.0}}, 3, Json::object()};
    require(resolveMix(family, one, error), "mix one accepted");
    require(one.params["length"] == 0.8 && one.params["colour"] == Json({0.8, 0.6, 0.3}),
            "mix one is target preset");

    Recipe partial{"mock.creature", BodyPlan::Quadruped, "wolf", {{"cat", 0.25}}, 3,
                   {{"length", 1.1}, {"gait", "run"}, {"fur", false}}};
    require(resolveMix(family, partial, error), "partial mix accepted");
    require(partial.params["length"] == 1.1, "explicit number survives mix");
    const double expected[] = {0.35, 0.375, 0.375};
    for (int i = 0; i < 3; ++i) {
        require(std::abs(partial.params["colour"][i].get<double>() - expected[i]) < 1e-12,
                "partial colour mix");
    }
    require(partial.params["gait"] == "run" && partial.params["fur"] == false,
            "explicit choice and toggle survive mix");

    for (const auto& bad : std::vector<Recipe>{
             {"mock.creature", BodyPlan::Quadruped, "wolf", {{"unicorn", 0.2}}, 1, Json::object()},
             {"mock.creature", BodyPlan::Quadruped, "wolf", {{"cat", -0.1}}, 1, Json::object()},
             {"mock.creature", BodyPlan::Quadruped, "wolf", {{"cat", 1.1}}, 1, Json::object()},
             {"mock.creature", BodyPlan::Quadruped, "wolf", {{"cat", 0.8}, {"wolf", 0.4}}, 1,
              Json::object()},
         }) {
        Recipe untouched = bad;
        require(!resolveMix(family, untouched, error), "invalid mix rejected");
        require(error.find("recipe.mix") != std::string::npos, "mix error names field");
    }

    Recipe built = partial;
    CreatureSource source;
    require(family.build(built, source, error), "mock family builds source");
    require(checkSource(source, BodyPlan::Quadruped, error), "mock source passes checks");
    require(source.joints[0].role == "pelvis", "source role preserved");

    auto walking = source;
    Kit::joint(walking, "paw", 0, {}, "left_front_leg.paw");
    auto& idle = walking.clips.front();
    idle.poses.resize(4);
    idle.poses[3].position[1] = 0.05f; // differs from every seed's first frame
    Fauna::Authoring::ClipTrack walk;
    walk.clip = Fauna::Clip::Walk;
    walk.strideM = 0.8f;
    walk.frames = 16;
    for (unsigned f = 0; f < walk.frames; ++f) {
        Kit::Step pose;
        require(Kit::step({{}, 0.25f, 0.625f, 0.1f}, float(f) / walk.frames, walk.strideM, pose),
                "gait sample");
        walk.poses.emplace_back();
        pose.foot.store(walk.poses.emplace_back().position);
    }
    walking.clips.push_back(walk);
    require(checkSource(walking, BodyPlan::Quadruped, error), "stance across loop boundary");
    walking.clips.back().poses[1].position[2] += 0.006f;
    require(!checkSource(walking, BodyPlan::Quadruped, error) &&
                error.find("slip") != std::string::npos, "6 mm slip rejected");
    const auto root = std::filesystem::temp_directory_path() / "rt_recipe_test_glb.glb";
    const auto second = std::filesystem::temp_directory_path() / "rt_recipe_test_glb_2.glb";
    require(writeCreatureGlb(source, 0, root.string(), error), "write mock GLB");
    require(writeCreatureGlb(source, 0, second.string(), error), "write mock GLB twice");
    const auto first_bytes = bytesOf(root);
    require(first_bytes == bytesOf(second), "same source produces deterministic GLB bytes");
    const std::string glb_text(first_bytes.begin(), first_bytes.end());
    require(glb_text.find("pelvis") != std::string::npos, "GLB preserves joint role");

    Fauna::BakeSettings settings;
    settings.fps = 10;
    settings.fallback.fill("idle");
    settings.authoredLod = true;
    Fauna::CreatureModel source_model, file_model;
    require(Fauna::Authoring::bakeCreature(source, 0, settings, source_model, error),
            "source bake path");
    require(Fauna::bakeCreature(root.string(), settings, file_model, error), "file bake path");
    require(sameModel(source_model, file_model), "source and file bake tables match");
    std::filesystem::remove(root);
    std::filesystem::remove(second);
    std::cout << "PASS fauna_recipe_test (" << g_checks << " checks)\n";
    return 0;
}
