#include "Vegetation/VegetationBuild.h"
#include "PlantColourAtlas.h"
#include "PlantTextureStack.h"
#include "PlantGrowthVolume.h"
#include "PlantGrowth.h"
#include "Vegetation/PlantSeason.h"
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
static Recipe reduceMesh(const Recipe& source) {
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

static void applySeason(Recipe& evaluated) {
    const Season::State season = Season::evaluate(evaluated.species, evaluated.seasonDay);
    if (season.active) {
        if (!season.evergreen) {
            evaluated.density *= season.leafFrac;
            evaluated.leafSize *= 0.18 + 0.82 * season.flush;
            evaluated.autumn = season.fall;
            evaluated.autumnColour = season.fallColour;
        }
    }
}

Recipe meshRecipe(const Recipe& source) {
    Recipe evaluated = source;
    Growth::evaluate(evaluated);
    applySeason(evaluated);
    return reduceMesh(evaluated);
}

BuildResult build(const Recipe& authored, const std::atomic<bool>* cancel) {
    BuildResult result;
    Recipe recipe = authored;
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
        // Native blades and leaves have no authored tree gain. Use the same
        // unit gain for standalone plants and pre-packed border palettes.
        for (auto& material : result.materials) {
            if (material.slot == Slot::Leaf) {
                material.translucent = 1.0f;
            }
        }
        // Plant rows already pack each source's baked colour atlas into shared slots.
        if (!result.materials.empty()) {
            if (result.materials.size() != result.parts.size()) {
                result.error = "Incomplete native plant materials.";
            }
            return result;
        }
        for (auto& part : result.parts) {
            auto& material = result.materials.emplace_back();
            material.slot = part.slot;
            material.translucent = part.slot == Slot::Leaf ? 1.0f : 0.0f;
            if (!PlantColour::bake(part, material.albedo, result.growthForm == "flower")) {
                result.error = "Missing native colour or UV data.";
                return result;
            }
            material.normal = {1, {128, 128, 255, 255}};
            material.orm = {1, {255, 205, 0, 255}};
        }
        return result;
    }
    result.recipeJson = toJson(authored);
    result.growth = Growth::evaluate(recipe);
    result.generatorVersion = kUpstreamRevision;
    result.error = unportedFeature(recipe);
    if (!result.error.empty()) return result;

    // Growth and season are evaluated on a build-local copy. The authored
    // recipe remains the asset/cache key and is never compounded by a build.
    applySeason(recipe);

    // The textures only depend on the recipe, so they are painted next to the geometry.
    Material bark, leaf;
    auto barkDone = std::async(std::launch::async, [&] { return Ptt::paintMaterial(recipe, Slot::Bark, bark, cancel); });
    auto leafDone = std::async(std::launch::async, [&] { return Ptt::paintMaterial(recipe, Slot::Leaf, leaf, cancel); });
    Ptt::GrowthTopology tree;
    Ptt::WoodMesh wood;
    Ptt::LeafMesh leaves;
    const auto mesh = reduceMesh(recipe);
    const bool grown = Ptt::growTree(mesh, tree, cancel) &&
                       Ptt::meshWood(mesh, tree, wood, cancel) &&
                       Ptt::meshLeaves(mesh, tree, leaves, cancel);
    if (grown) Ptt::shadeCanopy(recipe, tree, wood, leaves);
    const bool barkPainted = barkDone.get(), leafPainted = leafDone.get();
    if (!grown || !barkPainted || !leafPainted) {
        result.error = "Cancelled";
        return result;
    }

    if (!TexturePaint::apply(recipe, bark, leaf, cancel)) {
        result.error = "Cancelled";
        return result;
    }
    result.limbs.reserve(tree.limbs.size());
    for (size_t i = 0; i < tree.limbs.size(); ++i) {
        const Ptt::GrowthLimb& limb = tree.limbs[i];
        double length = 0.0;
        if (limb.end < 1 || Volume::active(mesh)) {
            const auto visible = Ptt::woodAxis(mesh, tree, limb);
            for (size_t k = 1; k < visible.size(); ++k) {
                const auto a = Volume::point(mesh, visible[k - 1]);
                length += a.distanceTo(Volume::point(mesh, visible[k]));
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
    // ProcThreeTree's grid LOD concept. Keep ownership with the flat mesh so
    // neither the Player nor an RTP reload needs the procedural generator.
    if (leaves.leaves && leaves.leafOwners.size() == leaves.leaves) {
        auto& plan = result.treeLod;
        plan = {1u, static_cast<uint32_t>(wood.position.size() / 3),
                static_cast<uint32_t>(tree.limbs.size())};
        for (size_t i = 0; i < tree.limbs.size(); ++i) {
            const auto& limb = tree.limbs[i];
            const auto first = wood.firstGrid[i];
            const auto end = i + 1 < tree.limbs.size() ? wood.firstGrid[i + 1] :
                static_cast<uint32_t>(wood.grids.size());
            plan.insert(plan.end(), {static_cast<uint32_t>(limb.parent + 1),
                                     static_cast<uint32_t>(limb.level),
                                     static_cast<uint32_t>(limb.radius * 1000000.0),
                                     wood.limbFirstVertex[i], end - first});
            for (auto j = first; j < end; ++j) {
                const auto& grid = wood.grids[j];
                plan.push_back(static_cast<uint32_t>(grid.segments + grid.extra));
                plan.push_back(static_cast<uint32_t>(grid.sides));
            }
        }
        for (size_t i = 0; i < leaves.leafOwners.size();) {
            const auto owner = leaves.leafOwners[i];
            size_t end = i + 1;
            while (end < leaves.leafOwners.size() && leaves.leafOwners[end] == owner) {
                ++end;
            }
            plan.insert(plan.end(), {owner, static_cast<uint32_t>(end - i)});
            i = end;
        }
    }

    const auto add = [&result, &recipe](Slot slot, auto& mesh) -> Part& {
        Part& part = result.parts.emplace_back();
        part.slot = slot;
        part.position = std::move(mesh.position);
        part.normal = std::move(mesh.normal);
        Volume::apply(recipe, part.position, &part.normal);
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
