// A species with model.recipe must come out of the same bake as a GLB: three levels, clips, and
// the recipe's own stride (scaled). Links the Authoring core, CreatureModelBake and the GLB reader.
#include "../RayTrophiStudio/source/src/Fauna/Render/CreatureModelBake.h"
#include "../RayTrophiStudio/source/src/Fauna/ModelSpec.h"
#include "../RayTrophiStudio/source/src/Fauna/Authoring/CreatureEditLayer.h"
#include "../RayTrophiStudio/source/src/Fauna/Authoring/RecipeBake.h"
#ifdef RT_FAUNA_STANDALONE_IMAGES
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#endif
#include <cmath>
#include <iostream>

int main() {
    using namespace Fauna;
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        if (!ok) { ++failures; std::cout << "FAIL " << what << "\n"; }
    };
    const auto bake = [](const char* preset, float scale) {
        ModelSpec spec;
        spec.present = true;
        spec.scale = scale;
        spec.recipe = std::make_shared<const nlohmann::json>(nlohmann::json{
            {"id", std::string("animal.") + preset}, {"plan", "quadruped"}, {"preset", preset}, {"seed", 3}});
        return Render::bakeModelAsset(spec, Render::CreatureKind::Animal);
    };
    using namespace Fauna::Authoring;
    using Json = nlohmann::json;
    std::string error;
    Recipe recipe;
    const Json fixture = {{"id", "animal.bear"}, {"plan", "quadruped"},
                          {"preset", "bear"}, {"seed", 3}};
    CreatureSource original, tinted, fresh;
    const auto& family = quadrupedFamily();
    if (!parseRecipe(fixture, recipe, error) ||
        !buildRecipeSurface(family, recipe, false, original, error)) {
        std::cerr << error;
        return 1;
    }
    recipe.params["colour"] = {.8, .1, .1};
    recipe.params["pattern"] = .8;
    if (!buildRecipeSurface(family, recipe, false, tinted, error) ||
        !family.build(recipe, fresh, error)) {
        std::cerr << error;
        return 1;
    }
    check(tinted.images[0].rgba == fresh.images[0].rgba &&
          tinted.images[0].rgba != original.images[0].rgba, "repaint matches full build");
    EditSurface surface;
    if (!makeEditSurface(original, "quadruped", surface, error)) {
        std::cerr << error;
        return 1;
    }
    std::vector<Kit::Point> points;
    for (const auto& vertex : surface.source.levels[0].vertices) {
        const auto* p = vertex.position;
        points.push_back({p[0], p[1] + .002f, p[2]});
    }
    Image painted{8, 8, std::vector<uint8_t>(8 * 8 * 4, 255)};
    for (size_t i = 0; i < painted.rgba.size(); i += 4) {
        painted.rgba[i + 1] = 0;
    }
    Json edits;
    if (!captureSculpt(surface, points, edits, error) ||
        !storePaintAtlas(painted, edits, error)) {
        std::cerr << error;
        return 1;
    }
    Json definition = {{"id", "animal.bear"}, {"model", {{"recipe", fixture}, {"edits", edits}}}};
    ModelSpec saved;
    if (!parseOptionalModelSpec(Json::parse(definition.dump()), saved, error) ||
        !saved.edits || *saved.edits != edits) {
        std::cerr << "catalog round trip: " << error;
        return 1;
    }
    auto restored = Render::bakeModelAsset(saved, Render::CreatureKind::Animal);
    check(restored.error.empty() && restored.levels.size() == 2, "edited bake " + restored.error);
    if (!failures) {
        const auto verify = [&](const CreatureModel& model) {
            const auto& words = model.textureWords;
            const auto block = model.materialOffsets.at(0);
            const auto raw = words.at(block);
            const auto map = raw & 0x7fffffffu;
            check((raw & 0x80000000u) != 0, "cutout coverage enabled");
            check(words.at(map) == 8 && words.at(map + 1) == 8, "paint atlas dimensions");
            check(words.at(words.at(map + 5)) == 0xffff00ffu, "paint marker survived bake");
        };
        verify(restored.model);
        for (const auto& lod : restored.levels) {
            verify(lod.model);
        }
    }
    definition["model"]["edits"]["albedo_png"] = "00";
    check(parseOptionalModelSpec(definition, saved, error) &&
          !Render::bakeModelAsset(saved, Render::CreatureKind::Animal).error.empty(),
          "reject corrupt paint");
    const auto bear = bake("bear", 1.f), big = bake("bear", 2.f), hare = bake("hare", 1.f);
    check(bear.error.empty(), "bear: " + bear.error);
    check(big.error.empty(), "big bear: " + big.error);
    check(hare.error.empty(), "hare: " + hare.error);
    if (failures) return 1;
    const auto stride = [](const auto& b) { return b.model.clips[size_t(Clip::Walk)].strideM; };
    std::cout << "stride bear " << stride(bear) << " x2 " << stride(big) << " hare " << stride(hare)
              << ", radius " << bear.radius << " " << big.radius << " " << hare.radius << "\n";
    check(bear.levels.size() == 2, "two further levels");
    check(std::abs(stride(big) - 2 * stride(bear)) < 1e-4f, "stride follows the scale");
    check(std::abs(stride(bear) - 1.5f) > 1e-4f && std::abs(stride(hare) - 1.5f) > 1e-4f, "not the default stride");
    check(std::abs(big.radius / bear.radius - 2) < 0.02f, "size follows the scale");
    check(hare.radius < bear.radius * 0.6f, "two recipes, two bodies");
    std::cout << (failures ? "FAILED " : "PASS ") << failures << "\n";
    return failures != 0;
}
