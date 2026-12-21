#include "Vegetation/VegetationBuild.h"
#include "PlantColourAtlas.h"
#include "Vegetation/PttFoliage.h"
#include "Vegetation/PttGrow.h"

#include <algorithm>
#include <future>

namespace Vegetation {

std::string unportedFeature(const Recipe& recipe) {
    if (recipe.native) {
        return {};
    }
    const std::string wood = Ptt::unportedWoodFeature(recipe);
    return wood.empty() ? Ptt::unportedLeafFeature(recipe) : wood;
}

// Reduce tessellation and leaf card count on a copy. The authored recipe remains
// the cache key and the sole input to later edits, so quality never compounds.
Recipe meshRecipe(const Recipe& source) {
    Recipe mesh = source;
    if (source.meshQuality == "reference") {
        return mesh;
    }
    const bool scatter = source.meshQuality == "scatter";
    const double resolution = scatter ? 0.32 : 0.6;
    mesh.curveRes = (std::max)(0.25, source.curveRes * resolution);
    mesh.ringRes = (std::max)(0.25, source.ringRes * resolution);
    mesh.density *= scatter ? 0.18 : 0.44;
    mesh.leafSize = (std::min)(0.8, source.leafSize * (scatter ? 2.05 : 1.44));
    return mesh;
}

BuildResult build(const Recipe& recipe, const std::atomic<bool>* cancel) {
    BuildResult result;
    if (recipe.native) {
        if (cancel && cancel->load()) {
            result.error = "Cancelled";
            return result;
        }
        result = recipe.native->generate();
        if (!result.ok() || (cancel && cancel->load())) {
            if (result.ok()) {
                result.error = "Cancelled";
            }
            return result;
        }
        result.recipeJson = recipe.native->json;
        result.growthForm = recipe.native->form;
        for (auto& part : result.parts) {
            auto& material = result.materials.emplace_back();
            material.slot = part.slot;
            if (!PlantColour::bake(part, material.albedo, result.growthForm == "flower")) {
                result.error = "Missing native colour or UV data.";
                return result;
            }
            material.normal = {1, {128, 128, 255, 255}};
            material.orm = {1, {255, 205, 0, 255}};
        }
        return result;
    }
    result.recipeJson = toJson(recipe);
    result.generatorVersion = kUpstreamRevision;
    result.error = unportedFeature(recipe);
    if (!result.error.empty()) return result;

    // The textures only depend on the recipe, so they are painted next to the geometry.
    Material bark, leaf;
    auto barkDone = std::async(std::launch::async, [&] { return Ptt::paintMaterial(recipe, Slot::Bark, bark, cancel); });
    auto leafDone = std::async(std::launch::async, [&] { return Ptt::paintMaterial(recipe, Slot::Leaf, leaf, cancel); });
    Ptt::GrowthTopology tree;
    Ptt::WoodMesh wood;
    Ptt::LeafMesh leaves;
    const auto mesh = meshRecipe(recipe);
    const bool grown = Ptt::growTree(mesh, tree, cancel) &&
                       Ptt::meshWood(mesh, tree, wood, cancel) &&
                       Ptt::meshLeaves(mesh, tree, leaves, cancel);
    if (grown) Ptt::shadeCanopy(recipe, tree, wood, leaves);
    const bool barkPainted = barkDone.get(), leafPainted = leafDone.get();
    if (!grown || !barkPainted || !leafPainted) {
        result.error = "Cancelled";
        return result;
    }

    result.limbs.reserve(tree.limbs.size());
    for (size_t i = 0; i < tree.limbs.size(); ++i) {
        const Ptt::GrowthLimb& limb = tree.limbs[i];
        double length = 0.0;
        if (limb.end < 1) {
            const auto visible = Ptt::woodAxis(mesh, tree, limb);
            for (size_t k = 1; k < visible.size(); ++k) {
                length += visible[k - 1].distanceTo(visible[k]);
            }
        } else {
            for (int k = 0; k < limb.segments; ++k) {
                const auto i0 = limb.firstPoint + k;
                length += tree.points[i0].distanceTo(tree.points[i0 + 1]);
            }
        }
        result.limbs.push_back({limb.id, limb.parent, limb.attach, limb.level, limb.radius, length,
                                wood.limbFirstVertex[i], wood.limbVertices[i]});
    }
    result.leaves = leaves.leaves;

    const auto add = [&result](Slot slot, auto& mesh) -> Part& {
        Part& part = result.parts.emplace_back();
        part.slot = slot;
        part.position = std::move(mesh.position);
        part.normal = std::move(mesh.normal);
        part.color = std::move(mesh.color);
        part.uv = std::move(mesh.uv);
        part.indices = std::move(mesh.indices);
        return part;
    };
    Part& barkPart = add(Slot::Bark, wood);
    barkPart.joint = std::move(wood.joint);
    barkPart.youngSkin = std::move(wood.youngSkin);
    result.materials.push_back(std::move(bark));
    if (result.leaves) {
        add(Slot::Leaf, leaves);
        result.materials.push_back(std::move(leaf));
    }
    return result;
}

} // namespace Vegetation
