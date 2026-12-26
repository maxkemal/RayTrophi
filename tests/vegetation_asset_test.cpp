// Writes seed 1 reference trees as library assets and checks the writer's refusals.
// Built and run by scripts/vegetation/run_asset_test.ps1; check_asset.py then reads the files back.
#define STB_IMAGE_WRITE_IMPLEMENTATION
#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "stb_image_write.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include "Vegetation/VegetationAsset.h"
#include "Vegetation/VegetationDraft.h"
#include "Vegetation/VegetationVariants.h"
#include "vegetation_test_io.h"
#include "../RayTrophiStudio/source/src/Viewport/PlantVertexTint.h"
#include "vegetation_lod_tint_test.h"

#include <chrono>
#include <fstream>

int main(int argc, char** argv) {
    if (argc < 2) {
        return 2;
    }
    const std::vector<std::string> flags(argv + 2, argv + argc);
    const bool pineParity = std::find(flags.begin(), flags.end(), "--pine-parity") != flags.end();
    const bool broadleafParity = std::find(flags.begin(), flags.end(), "--broadleaf-parity") != flags.end();
    const bool ovalParity = std::find(flags.begin(), flags.end(), "--oval-parity") != flags.end();
    const bool spruceParity = std::find(flags.begin(), flags.end(), "--spruce-parity") != flags.end();
    const bool compoundParity =
        std::find(flags.begin(), flags.end(), "--compound-parity") != flags.end();
    if (argc != 2 + int(pineParity) + int(broadleafParity) + int(ovalParity) + int(compoundParity)
                    + int(spruceParity)) {
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    Recipe recipe;
    std::string error;
    check(makeRecipe({{"species", "English Oak"}, {"seed", 1.0}}, recipe, error), error);

    // Discovery describes exactly the fields of the resolved recipe, and every range end is accepted.
    std::vector<std::string> expected = {
        "English Oak", "Scots Pine", "Weeping Willow",
        "Aleppo Pine", "Chinese Pine", "Slash Pine", "Japanese Red Pine",
        "Japanese White Pine", "Limber Pine", "Virginia Pine",
        "Black Oak", "Mongolian Oak", "Southern Red Oak", "Turkey Oak",
        "Humboldt Willow", "Sweet Chestnut", "White Willow", "Pin Oak",
    };
    const std::vector<std::string> pilots = {
        "Gray Pine", "Two-needle Pinyon", "American Basswood", "Siberian Elm",
        "Chestnut Oak", "Kermes Oak", "Portuguese Oak", "Southern Live Oak",
        "Japanese Beech", "American Beech", "Sawtooth Oak", "Fiddle-leaf Fig",
        "Balsam Poplar", "Wych Elm", "English Holly", "Red Alder",
        "American Hornbeam", "Sacred Fig",
    };
    expected.insert(expected.end(), pilots.begin(), pilots.end());
    std::vector<std::string> compoundNames = {
        "Carob", "Neem", "African Blackwood", "Chinese Pistache",
        "Mopane", "Sweet Thorn", "Indian Rosewood", "Wild Plum",
    };
    expected.insert(expected.end(), compoundNames.begin(), compoundNames.end());
    expected.insert(expected.end(), {"Sitka Spruce", "White Spruce", "Blue Spruce", "Norway Spruce",
                                     "White Poplar", "European Aspen"});
    const std::vector<std::string> wave3 = {
        "Honey Locust", "Magonia pubescens", "Crabwood",
        "Tamarind", "Schinopsis brasiliensis", "Mockernut Hickory",
    };
    expected.insert(expected.end(), wave3.begin(), wave3.end());
    compoundNames.insert(compoundNames.end(), wave3.begin(), wave3.end());
    expected.insert(expected.end(), {
        "West Himalayan Spruce", "Red Spruce", "Engelmann Spruce",
        "Serbian Spruce", "Oriental Spruce",
    });
    const std::vector<std::string> laterCompounds = {
        "Myracrodruon urundeuva", "Tonka Bean Tree", "African Mahogany",
        "Bigleaf Mahogany", "Andean Cedar", "Longan", "Spanish Cedar",
        "South American Cedar", "Loxopterygium huasango",
    };
    expected.insert(expected.end(), laterCompounds.begin(), laterCompounds.end());
    compoundNames.insert(compoundNames.end(), laterCompounds.begin(), laterCompounds.end());
    const std::string ermanBirch = "Erman\xE2\x80\x99s Birch";
    const std::vector<std::string> birchNames = {
        "Silver Birch", "Paper Birch", "Downy Birch", "River Birch", "Gray Birch",
        ermanBirch, "Heart-leaved Paper Birch",
    };
    expected.insert(expected.end(), birchNames.begin(), birchNames.end());
    const std::vector<std::string> newOvals = {
        "Breadfruit", "Grey Alder", "Japanese Blue Oak", "Japanese Hornbeam", "Karaka",
        "Oriental Hackberry", "South American Sapote", "White Alder", "White Beam",
        "White Stinkwood",
        "Camphor Tree", "Chinese Tallow Tree", "Fremont Cottonwood", "Grey Willow",
        "Japanese Elm", "Japanese Linden", "Large-leaved Lime", "Lombardy", "Sal",
        "Silver Lime", "Water Tupelo",
    };
    expected.insert(expected.end(), newOvals.begin(), newOvals.end());
    const std::vector<std::string> pilotsWithBirch = [&]() {
        auto result = pilots;
        result.insert(result.end(), birchNames.begin(), birchNames.end());
        result.insert(result.end(), newOvals.begin(), newOvals.end());
        return result;
    }();
    check(speciesNames() == expected, "species list");
    Draft draft;
    draft.begin("English Oak", {{"height", 12}});
    draft.replaceRecipe("Scots Pine", nlohmann::json::object());
    draft.replaceRecipe("Weeping Willow", nlohmann::json::object());
    check(draft.undoCount() == 2, "empty overrides still track species changes");
    check(draft.step(false) && draft.species == "Scots Pine", "restore pine");
    check(draft.step(false) && draft.species == "English Oak" &&
          draft.parameters().at("height") == 12, "restore oak overrides");
    check(draft.step(true) && draft.species == "Scots Pine" && draft.parameters().empty(),
          "redo pine defaults");
    for (const auto& name : speciesNames()) {
        Recipe preset;
        check(makeRecipe({{"species", name}}, preset, error), name + " defaults");
        check(preset.species == name && unportedFeature(preset).empty(), name + " supported");
        const auto base = nlohmann::json::parse(toJson(preset));
        const auto shape = Variants::recipe(base, 31, 1, 0.8, 0);
        const auto color = Variants::recipe(base, 31, 1, 0, 0.8);
        check(Variants::recipe(base, 31, 1, 0, 0) == base, name + " zero variation");
        check(shape["height"] != base["height"] && shape["spread"] != base["spread"] &&
              shape["leaf"] == base["leaf"] && shape["bark"] == base["bark"],
              name + " shape independent of tint");
        check(color["height"] == base["height"] && color["spread"] == base["spread"] &&
              color["leaf"] != base["leaf"] && color["bark"] != base["bark"],
              name + " tint independent of shape");
        const auto both = Variants::recipe(base, 31, 1, 0.8, 0.8);
        check(both["height"] == shape["height"] && both["leaf"] == color["leaf"] &&
              both == Variants::recipe(base, 31, 1, 0.8, 0.8), name + " repeatable variation");
        Recipe varied;
        check(makeRecipe({{"species", name}, {"height", both.at("height").get<double>()},
                          {"spread", both.at("spread").get<double>()},
                          {"leaf", both.at("leaf").get<std::string>()},
                          {"bark", both.at("bark").get<std::string>()}}, varied, error) &&
              unportedFeature(varied).empty(), name + " accepted variant");
    }
    std::array<int, 4> slots{};
    for (int i = 0; i < 10000; ++i) {
        const auto pick = Variants::placement(31, static_cast<float>(i), 0, -20, 4);
        ++slots.at(pick);
    }
    for (int assigned : slots) {
        check(assigned > 2200 && assigned < 2800, "shared variant distribution");
    }
    const std::string text = toJson(recipe);
    for (const RecipeField& field : recipeFields()) {
        if (field.name == "meshQuality" || field.name.starts_with("growth") ||
            field.name.ends_with("Cap") || field.name == "seasonDay") {
            check(text.find('"' + field.name + '"') == std::string::npos, "legacy JSON unchanged");
        } else {
            check(text.find('"' + field.name + "\":") != std::string::npos, "field " + field.name);
        }
        std::vector<RecipeValue> values = field.choices;
        if (field.kind == RecipeField::Kind::Number || field.kind == RecipeField::Kind::OptionalNumber)
            values = {field.lo, field.hi};
        for (const RecipeValue& value : values) {
            Recipe trial;
            check(makeRecipe({{"species", "English Oak"}, {field.name, value}}, trial, error), field.name + ": " + error);
        }
    }
    check(recipeFields().size() > 90u, "field count");
    {
        Recipe summer;
        Recipe winter;
        check(makeRecipe({{"species", "English Oak"}, {"seed", 1.0}, {"seasonDay", 145.0}},
                         summer, error), "season summer recipe");
        check(makeRecipe({{"species", "English Oak"}, {"seed", 1.0}, {"seasonDay", 15.0}},
                         winter, error), "season winter recipe");
        check(toJson(summer).find("\"seasonDay\":145") != std::string::npos,
              "season day persists in recipe");
        check(toJson(recipe).find("seasonDay") == std::string::npos,
              "season day keeps legacy default JSON");
        const auto summerBuild = build(summer);
        const auto winterBuild = build(winter);
        check(summerBuild.ok() && winterBuild.ok(), "season builds");
        check(winterBuild.leaves == 0 && summerBuild.leaves > 0, "winter drops deciduous leaves");
        check(winterBuild.recipeJson == toJson(winter), "season recipe is not compounded");
    }
    {
        Recipe young;
        check(makeRecipe({{"species", "Silver Birch"}, {"seed", 1.0}, {"growthAge", 3.0},
                          {"heightCap", 1.0}, {"widthCap", 0.8}, {"depthCap", 0.6}},
                         young, error), "site recipe");
        const auto original = toJson(young);
        const auto sapling = build(young);
        check(sapling.ok() && sapling.growth.stage == "Sapling", "growth stage");
        check(std::abs(sapling.growth.height - 1.7166405724567975) < 1e-9, "site height");
        check(std::abs(sapling.growth.radius - 0.013702672023113507) < 1e-9, "site radius");
        check(sapling.recipeJson == original && toJson(young) == original, "no compounded growth");
        for (const auto& part : sapling.parts) {
            bool fits = part.position.size() == part.normal.size();
            for (size_t i = 0; fits && i < part.position.size(); i += 3) {
                fits = std::abs(part.position[i]) <= 0.400001 && part.position[i + 1] <= 1.000001 &&
                       std::abs(part.position[i + 2]) <= 0.300001 &&
                       std::isfinite(part.normal[i] + part.normal[i + 1] + part.normal[i + 2]);
            }
            check(fits, "volume bounds and normals");
        }
        for (const RecipeInput& bad : std::vector<RecipeInput>{
                 {{"growthAge", 2.5}}, {{"growthAge", 501.0}}, {{"heightCap", -1.0}},
                 {{"growthSoil", "mud"}}, {{"growthSunlight", 101.0}}}) {
            auto input = bad;
            input.emplace_back("species", "Silver Birch");
            check(!makeRecipe(input, young, error), "reject invalid growth or cap");
        }
    }

    PreviewCache cache;
    check(cache.prepare(recipe, nullptr).empty(), "preview prepare");
    {
        using PlantVertexTint::pack;
        check(pack(65535, 1, 1, 1) == 0x3108ffffu, "neutral plant tint and material ID");
        check(pack(42, 0, 0, 0) == 0x2000002au, "black plant tint");
        check(pack(9, 4, 4, 4) == 0x3fff0009u, "plant tint never sets card or ribbon bits");
        Recipe edited = recipe;
        edited.variation = 0.0;
        PreviewCache low;
        PreviewCache high;
        check(low.prepare(edited, nullptr).empty(), "zero variation");
        edited.variation = 1.0;
        check(high.prepare(edited, nullptr).empty(), "full variation");
        if (low.plant.parts.size() == 2 && high.plant.parts.size() == 2) {
            const auto& a = low.plant.parts[1];
            const auto& b = high.plant.parts[1];
            check(a.position == b.position && a.indices == b.indices, "variation preserves geometry");
            check(low.plant.materials[1].albedo.rgba == high.plant.materials[1].albedo.rgba,
                  "variation shares albedo");
            size_t changed = 0;
            for (size_t i = 0; i + 2 < (std::min)(a.color.size(), b.color.size()); i += 3) {
                if (pack(7, a.color[i], a.color[i + 1], a.color[i + 2]) !=
                    pack(7, b.color[i], b.color[i + 1], b.color[i + 2])) {
                    ++changed;
                }
            }
            check(changed > a.color.size() / 6, "leaf variation survives raster encoding");
            std::printf("Variation changed %zu of %zu leaf vertices\n", changed, a.color.size() / 3);
            checkPlantLodTint(b);
        } else {
            check(false, "variation requires leaf and wood");
        }
    }
    Recipe withGuide = recipe;
    withGuide.branchSplines.push_back({7, 0.42, 0.06, {{0, 0, 0}, {1, 0.2, 0}, {2, 0.8, 0.3}}});
    {
        PreviewCache edited;
        check(edited.prepare(withGuide, nullptr).empty(), "prepare branch");
        check(edited.plant.limbs.size() == cache.plant.limbs.size() + 1, "manual limb count");
        check(!edited.plant.limbs.empty() && edited.plant.limbs.back().id == "t/manual7",
              "manual limb identity");
        check(edited.triangles > cache.triangles, "manual branch geometry");
        check(edited.plant.recipeJson != cache.plant.recipeJson, "manual branch cache key");
    }
    const BuildResult& plant = cache.plant;
    if (plant.parts.empty() || plant.parts.front().position.empty()) {
        check(false, "preview mesh");
        return 1;
    }
    const float* positionData = plant.parts.front().position.data();
    check(cache.prepare(recipe, nullptr).empty(), "preview prepare reuse");
    check(plant.parts.front().position.data() == positionData, "preview cache reused mesh");

    const std::vector<uint8_t> basePreview = cache.render(32.0f, 1.0f, false, nullptr);
    check(basePreview.size() == static_cast<size_t>(640 * 640 * 3), "preview RGB size");
    const std::vector<uint8_t> yawPreview = cache.render(68.0f, 1.0f, false, nullptr);
    const std::vector<uint8_t> zoomPreview = cache.render(32.0f, 1.35f, false, nullptr);
    check(yawPreview != basePreview, "preview yaw changes pixels");
    check(cache.render(32, 1, false, nullptr, 35) != basePreview, "pitch changes pixels");
    check(cache.render(32, 1, false, nullptr, 0, true) != basePreview, "perspective");
    const auto card = cache.render(0, 1, false, nullptr, 0, false, true);
    const auto* address = cache.views[0].rgba.data();
    check(!card.empty() && cache.views[0].size == 160, "impostor resolution");
    check(cache.render(-10, 1, false, nullptr, 0, false, true) == card &&
          cache.views[0].rgba.data() == address, "impostor reuses nearest direction");
    check(!cache.viewPng().empty(), "impostor RGBA PNG");
    check(cache.render(-45, 1, false, nullptr, 0, false, true) != card &&
          cache.viewIndex == 7, "negative orbit wraps");
    check(cache.directionIndex(-22.5f) == cache.directionIndex(337.5f),
          "equivalent half-step angles select the same view");
    for (int mip = 1; mip <= cache.maxMip; ++mip) {
        const auto reduced = cache.render(0, 1, false, nullptr, 0, false, true, false, mip);
        check(!reduced.empty() && cache.card(0).size == (160u >> mip), "card mip dimensions");
        check(cache.views[0].rgba.data() == address, "mip reuses original capture");
    }
    check(cache.render(0, 1, false, nullptr, 0, false, true) == card,
          "full resolution restored without quality loss");
    check(zoomPreview != basePreview, "preview zoom changes pixels");
    check(cache.render(32.0f, 1.0f, false, nullptr) == basePreview, "preview deterministic");
    const std::vector<uint8_t> jpegPreview = cache.render(32.0f, 1.0f, true, nullptr);
    check(jpegPreview.size() > 2u && jpegPreview[0] == 0xffu && jpegPreview[1] == 0xd8u,
          "preview JPEG signature");
    std::atomic<bool> cancelled{true};
    check(!cache.bakeRuntimeAtlas(&cancelled) && cache.runtimeAtlas.empty(),
          "cancelled bake never publishes a partial atlas");
    check(cache.bakeRuntimeAtlas(nullptr), "bake directional runtime material");
    const auto* atlasAddress = cache.runtimeAtlas.data();
    check(cache.runtimeAtlas.size() == 384u * 192u * 4u, "runtime atlas dimensions");
    for (int view = 0; view < 8; ++view) {
        int covered = 0;
        for (int y = 0; y < 96; ++y) {
            for (int x = 0; x < 96; ++x) {
                const int pixel = ((view / 4) * 96 + y) * 384 + (view % 4) * 96 + x;
                const auto alpha = cache.runtimeAtlas[4 * pixel + 3];
                if (x < 8 || x >= 88 || y < 8 || y >= 88) {
                    check(alpha == 0, "runtime tile gutter");
                }
                covered += alpha >= 128;
            }
        }
        check(covered > 0, "runtime view has a cutout silhouette");
    }
    check(cache.bakeRuntimeAtlas(nullptr) && atlasAddress == cache.runtimeAtlas.data(),
          "unchanged plant reuses atlas");
    check(cache.render(32.0f, 1.0f, false, &cancelled).empty(), "cancelled preview render");
    Recipe changedRecipe;
    check(makeRecipe({{"species", "English Oak"}, {"seed", 2.0}}, changedRecipe, error),
          "changed preview recipe: " + error);
    const std::string cancelledPrepare = cache.prepare(changedRecipe, &cancelled);
    check(!cancelledPrepare.empty(), "cancelled preview prepare");
    check(plant.parts.front().position.data() == positionData, "cancelled prepare retained mesh");

    const auto begin = std::chrono::steady_clock::now();
    const AssetInfo info = writeAsset(plant, {dir, "Test Oak", "Test_Oak", false});
    const auto end = std::chrono::steady_clock::now();
    std::printf("write %.0f ms, %llu bytes, %llu triangles, key %s\n",
                std::chrono::duration<double, std::milli>(end - begin).count(),
                static_cast<unsigned long long>(info.bytes), static_cast<unsigned long long>(info.triangles),
                info.materialKey.c_str());
    check(info.ok(), info.error);
    check(cache.boundsMin == info.boundsMin && cache.boundsMax == info.boundsMax,
          "preview bounds match exported asset");
    check(cache.triangles == info.triangles && cache.vertices == info.vertices,
          "preview counts match exported asset");
    check(std::filesystem::file_size(info.path) == info.bytes, "file size");

    check(writeAsset(plant, {dir, "Test Oak", "Test_Oak", false}).error.rfind("name: already exists", 0) == 0, "silent overwrite");
    const AssetInfo again = writeAsset(plant, {dir, "Test Oak", "Test_Oak", true});
    check(again.ok() && again.materialKey == info.materialKey, "overwrite: " + again.error);
    { std::ofstream(dir / "Foreign.glb") << "not ours"; }
    check(!writeAsset(plant, {dir, "Foreign", "Foreign", true}).ok(), "replaced a foreign asset");
    check(!writeAsset(plant, {dir, "x", "../x", true}).ok(), "path escape");
    check(assetStem("../Me\xC5\x9F" "e a\xC4\x9F" "ac\xC4\xB1 1") == "Me_e_a_ac_1", "stem: " + assetStem("../Me\xC5\x9F" "e a\xC4\x9F" "ac\xC4\xB1 1"));
    check(assetStem("//") == "Plant", "empty stem");
    const auto compareCandidate = [&](const std::string& stem, const RecipeInput& input) {
        Recipe candidate;
        if (!makeRecipe(input, candidate, error)) {
            check(false, stem + ": " + error);
            return;
        }
        const auto problem = cache.prepare(candidate, nullptr);
        if (!problem.empty()) {
            check(false, stem + ": " + problem);
            return;
        }
        const auto saved = writeAsset(cache.plant, {dir, candidate.species, stem, false});
        check(saved.ok(), stem + ": " + saved.error);
    };
    if (compoundParity || spruceParity || ovalParity) {
        std::ifstream file(dir / "tree_edits.json");
        const auto edits = nlohmann::json::parse(file);
        for (const auto& [key, fields] : edits.items()) {
            RecipeInput input{{"seed", 1.0}};
            for (const auto& [name, value] : fields.items()) {
                if (value.is_number()) {
                    input.emplace_back(name, value.get<double>());
                } else {
                    input.emplace_back(name, value.get<std::string>());
                }
            }
            compareCandidate("Test_" + key, input);
        }
    }
    for (const auto& species : expected) {
        if (species == "Scots Pine" || species == "Weeping Willow" || species == "English Oak") {
            continue;
        }
        const bool pilot = std::find(pilotsWithBirch.begin(), pilotsWithBirch.end(), species) !=
                           pilotsWithBirch.end();
        const bool pine = !pilot && species.ends_with(" Pine");
        const bool compound = std::find(compoundNames.begin(), compoundNames.end(), species)
                            != compoundNames.end();
        const bool selected = species.ends_with(" Spruce") ? spruceParity
                            : compound ? compoundParity : pilot ? ovalParity
                            : pine ? pineParity : broadleafParity;
        if (!selected) {
            continue;
        }
        auto key = pine ? species.substr(0, species.size() - 5) : species;
        if (species == ermanBirch) {
            key = "ErmansBirch";
        }
        std::erase(key, ' ');
        std::erase(key, '-');
        for (int seed : {1, 7, 42}) {
            compareCandidate("Test_" + key + std::to_string(seed),
                             {{"species", species}, {"seed", double(seed)}});
        }
    }
    for (const auto& [species, stem] : std::vector<std::pair<std::string, std::string>>{
             {"Scots Pine", "Test_Pine"}, {"Weeping Willow", "Test_Willow"}}) {
        Recipe next;
        if (!makeRecipe({{"species", species}, {"seed", 1.0}}, next, error)) {
            check(false, species + ": " + error);
            continue;
        }
        const auto problem = cache.prepare(next, nullptr);
        if (!problem.empty()) {
            check(false, species + ": " + problem);
            continue;
        }
        check(cache.views[0].rgba.empty(), "changed recipe invalidates impostors");
        check(cache.runtimeAtlas.empty(), "changed recipe invalidates runtime atlas");
        check(cache.plant.recipeJson == toJson(next), species + " replaces the cached recipe");
        const AssetInfo saved = writeAsset(cache.plant, {dir, species, stem, false});
        check(saved.ok(), species + ": " + saved.error);
        check(saved.triangles == cache.triangles, species + " triangle count");
    }
    size_t temporaries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) temporaries += entry.path().extension() == ".tmp";
    check(temporaries == 0u, "temporary files left");
    std::printf(failures ? "%d FAILED\n" : "WRITER PASSED\n", failures);
    return failures ? 1 : 0;
}
