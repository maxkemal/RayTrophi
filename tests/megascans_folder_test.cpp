#include "AssetLibrary/MegascansFolder.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{
    void writeTextFile(const fs::path& p, const std::string& content)
    {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary);
        out << content;
    }

    std::string pathToUtf8(const fs::path& p)
    {
        const std::u8string u8 = p.generic_u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    }

    bool approxEqual(double a, double b, double eps = 1e-4)
    {
        return std::abs(a - b) <= eps;
    }

    int fail(const std::string& msg)
    {
        std::cerr << "[FAIL] " << msg << "\n";
        return 1;
    }

    int runSyntheticTest()
    {
        const fs::path baseTemp = fs::temp_directory_path();
        const fs::path fixtureRoot = baseTemp / "rt_antigravity_p2_test" / "fixture";

        std::error_code ec;
        fs::remove_all(fixtureRoot, ec);
        fs::create_directories(fixtureRoot, ec);

        // 1. Valid 3d asset with physicalSize "1.2x0.5x2.0"
        const fs::path d3 = fixtureRoot / "3d" / "3d_prop_ab12cd";
        writeTextFile(d3 / "ab12cd.json", R"({
            "id": "ab12cd",
            "name": "Rusty Metal Barrel",
            "categories": ["3d", "prop", "industrial"],
            "tags": ["metal", "rusty", "container"],
            "physicalSize": "1.2x0.5x2.0"
        })");
        writeTextFile(d3 / "ab12cd_LOD0.fbx", "FBX_DATA_LOD0");
        writeTextFile(d3 / "ab12cd_LOD1.fbx", "FBX_DATA_LOD1");
        writeTextFile(d3 / "ab12cd_LOD2.fbx", "FBX_DATA_LOD2");
        writeTextFile(d3 / "ab12cd_Preview.png", "PNG_PREVIEW");
        writeTextFile(d3 / "ab12cd_4K_Albedo.jpg", "ALBEDO_4K");
        writeTextFile(d3 / "ab12cd_2K_Albedo.jpg", "ALBEDO_2K");
        writeTextFile(d3 / "ab12cd_4K_Normal_LOD0.jpg", "NORMAL_4K");
        writeTextFile(d3 / "ab12cd_4K_Roughness.jpg", "ROUGHNESS_4K");

        // 2. Valid 3dplant with Var1, Var2, Var10 and Textures/Atlas
        const fs::path dp = fixtureRoot / "3dplant" / "3dplant_fern_pl99xx";
        writeTextFile(dp / "pl99xx.json", R"({
            "id": "pl99xx",
            "name": "Woodland Fern",
            "categories": ["3dplant", "fern"],
            "tags": ["green", "foliage"],
            "meta": [
                {
                    "key": "dimensions",
                    "value": [
                        {"variation": 1, "length": "0.6m", "width": "0.5m", "height": "0.35m"}
                    ]
                }
            ]
        })");
        writeTextFile(dp / "pl99xx_Preview.png", "PLANT_PREVIEW");
        writeTextFile(dp / "Var1" / "Var1_LOD0.fbx", "VAR1_FBX");
        writeTextFile(dp / "Var2" / "Var2_LOD0.fbx", "VAR2_FBX");
        writeTextFile(dp / "Var10" / "Var10_LOD0.fbx", "VAR10_FBX");
        writeTextFile(dp / "Textures" / "Atlas" / "pl99xx_2K_Albedo.jpg", "PLANT_ALBEDO");
        writeTextFile(dp / "Textures" / "Atlas" / "pl99xx_2K_Opacity.jpg", "PLANT_OPACITY");

        // 3. Valid surface (materialOnly = true)
        const fs::path ds = fixtureRoot / "surface" / "stone_wall_sf01";
        writeTextFile(ds / "sf01.json", R"({
            "id": "sf01",
            "name": "Cobblestone Wall",
            "categories": ["surface", "stone"],
            "tags": ["cobble", "paving"],
            "meta": [
                {"key": "scanArea", "value": "2x2 m"},
                {"key": "height", "value": "0.08 m"}
            ]
        })");
        writeTextFile(ds / "sf01_Preview.png", "SURF_PREVIEW");
        writeTextFile(ds / "sf01_4K_Albedo.jpg", "SURF_ALBEDO");
        writeTextFile(ds / "sf01_4K_AO.jpg", "SURF_AO");
        writeTextFile(ds / "sf01_4K_Displacement.jpg", "SURF_DISP");

        // 4. Valid atlas (materialOnly = true)
        const fs::path da = fixtureRoot / "atlas" / "leaf_scatter_at01";
        writeTextFile(da / "at01.json", R"({
            "id": "at01",
            "name": "Autumn Leaf Scatter",
            "categories": ["atlas", "leaves"],
            "tags": ["autumn", "decal"],
            "physicalSize": "0.5x0.5"
        })");
        writeTextFile(da / "at01_Preview.png", "ATLAS_PREVIEW");
        writeTextFile(da / "at01_4K_Albedo.jpg", "ATLAS_ALBEDO");
        writeTextFile(da / "at01_4K_Opacity.jpg", "ATLAS_OPACITY");

        // 5. Broken JSONs
        const fs::path bad1 = fixtureRoot / "3d" / "broken_json_pkg";
        writeTextFile(bad1 / "broken.json", "{ not valid json !!!");

        const fs::path bad2 = fixtureRoot / "surface" / "missing_fields_pkg";
        writeTextFile(bad2 / "meta.json", R"({"foo": 123})");

        AssetLibrary::MegascansFolder folder;
        if (folder.sourceId() != "megascans")
        {
            return fail("sourceId() != megascans");
        }

        std::string err;
        if (!folder.scan(pathToUtf8(fixtureRoot), err))
        {
            return fail("Synthetic scan failed: " + err);
        }

        if (folder.count() != 4)
        {
            return fail("Expected 4 valid synthetic records, got " + std::to_string(folder.count()));
        }

        const auto rejected = folder.rejected();
        if (rejected.size() != 2)
        {
            return fail("Expected 2 rejected synthetic records, got " + std::to_string(rejected.size()));
        }

        // Verify 3d asset
        const auto r3d = folder.info("ab12cd");
        if (!r3d.has_value())
        {
            return fail("info(ab12cd) missing");
        }
        if (r3d->materialOnly || !r3d->local)
        {
            return fail("ab12cd flags invalid");
        }
        if (!approxEqual(r3d->lengthM, 1.2) || !approxEqual(r3d->widthM, 0.5) || !approxEqual(r3d->heightM, 2.0))
        {
            return fail("ab12cd physicalSize mismatch");
        }
        if (r3d->rootPath.find("ab12cd_LOD0.fbx") == std::string::npos)
        {
            return fail("ab12cd rootPath did not select LOD0.fbx: " + r3d->rootPath);
        }
        if (r3d->textures.albedo.empty() || r3d->textures.normal.empty() || r3d->textures.roughness.empty())
        {
            return fail("ab12cd textures missing");
        }

        // Verify 3dplant variants & natural sort order
        const auto rPlant = folder.info("pl99xx");
        if (!rPlant.has_value())
        {
            return fail("info(pl99xx) missing");
        }
        if (rPlant->variants.size() != 3)
        {
            return fail("pl99xx expected 3 variants, got " + std::to_string(rPlant->variants.size()));
        }
        if (rPlant->variants[0].id != "Var1" || rPlant->variants[1].id != "Var2" || rPlant->variants[2].id != "Var10")
        {
            return fail("pl99xx variant ordering wrong");
        }
        if (rPlant->rootPath != rPlant->variants[0].modelPath)
        {
            return fail("pl99xx rootPath did not fall back to Var1 modelPath");
        }
        if (rPlant->textures.albedo.empty() || rPlant->textures.opacity.empty())
        {
            return fail("pl99xx atlas textures missing");
        }

        // Verify multi-LOD and multi-resolution tiers on synthetic ab12cd
        if (r3d->lods.size() != 3 ||
            r3d->lods[0].id != "LOD0" || r3d->lods[1].id != "LOD1" || r3d->lods[2].id != "LOD2")
        {
            return fail("ab12cd multi-LOD ordering failed");
        }
        if (r3d->textureTiers.size() != 2 ||
            r3d->textureTiers[0].resolution != "4K" ||
            r3d->textureTiers[1].resolution != "2K" ||
            r3d->textureTiers[1].textures.albedo.empty())
        {
            return fail("ab12cd multi-resolution texture tiers failed");
        }

        // Verify surface & atlas materialOnly
        const auto rSurf = folder.info("sf01");
        const auto rAtlas = folder.info("at01");
        if (!rSurf.has_value() || !rSurf->materialOnly || !approxEqual(rSurf->lengthM, 2.0) || !approxEqual(rSurf->heightM, 0.08))
        {
            return fail("sf01 validation failed");
        }
        if (!rAtlas.has_value() || !rAtlas->materialOnly || !approxEqual(rAtlas->lengthM, 0.5) || !approxEqual(rAtlas->widthM, 0.5))
        {
            return fail("at01 validation failed");
        }

        // Verify search, category filter, and pagination
        AssetLibrary::AssetSearchQuery q;
        q.text = "RUSTY";
        auto res = folder.search(q);
        if (res.total != 1 || res.items.size() != 1 || res.items[0].id != "ab12cd")
        {
            return fail("Tag search failed");
        }

        q = {};
        q.category = "surface";
        res = folder.search(q);
        if (res.total != 1 || res.items[0].id != "sf01")
        {
            return fail("Category filter failed");
        }

        q = {};
        q.offset = 1;
        q.limit = 2;
        res = folder.search(q);
        if (res.total != 4 || res.items.size() != 2)
        {
            return fail("Pagination failed");
        }

        std::cout << "[PASS] Synthetic test: valid=" << folder.count()
                  << " rejected=" << rejected.size() << "\n";

        fs::remove_all(fixtureRoot, ec);
        return 0;
    }

    int runRealMegascansTest()
    {
        const fs::path realRoot("E:/bridgeKlasoru/Downloaded");
        std::error_code ec;
        if (!fs::exists(realRoot, ec) || !fs::is_directory(realRoot, ec))
        {
            std::cout << "[SKIP] Real Megascans folder not found at " << pathToUtf8(realRoot) << "\n";
            return 0;
        }

        AssetLibrary::MegascansFolder folder;
        std::string err;
        if (!folder.scan(pathToUtf8(realRoot), err))
        {
            return fail("Real Megascans scan failed: " + err);
        }

        AssetLibrary::AssetSearchQuery allQuery;
        allQuery.limit = 200;
        std::vector<AssetLibrary::AssetRecord> allRecords;
        while (true)
        {
            const auto page = folder.search(allQuery);
            if (page.items.empty())
            {
                break;
            }
            allRecords.insert(allRecords.end(), page.items.begin(), page.items.end());
            allQuery.offset += static_cast<int>(page.items.size());
            if (allRecords.size() >= page.total)
            {
                break;
            }
        }

        std::map<std::string, int> byCategory;
        int plantWithVariants = 0;
        int materialOnlyCount = 0;
        int multiLodCount = 0;
        int multiResCount = 0;
        for (const auto& rec : allRecords)
        {
            byCategory[rec.category]++;
            if (rec.category == "3dplant" && !rec.variants.empty())
            {
                plantWithVariants++;
            }
            if (rec.materialOnly)
            {
                materialOnlyCount++;
            }
            if (rec.lods.size() >= 2)
            {
                multiLodCount++;
            }
            if (rec.textureTiers.size() >= 2)
            {
                multiResCount++;
            }
        }

        const auto rejected = folder.rejected();
        std::cout << "[INFO] Real Megascans scan: valid=" << allRecords.size()
                  << " rejected=" << rejected.size()
                  << " total_folders=" << (allRecords.size() + rejected.size()) << "\n";
        for (const auto& [cat, cnt] : byCategory)
        {
            std::cout << "  category[" << cat << "] = " << cnt << "\n";
        }
        std::cout << "  3dplant_with_variants=" << plantWithVariants
                  << " materialOnly=" << materialOnlyCount
                  << " multiLod=" << multiLodCount
                  << " multiRes=" << multiResCount << "\n";
        for (const auto& rej : rejected)
        {
            std::cout << "  rejected: " << rej.id << " -> " << rej.reason << "\n";
        }

        if (allRecords.size() + rejected.size() != 245)
        {
            return fail("Expected 245 total Megascans category packages, got " +
                std::to_string(allRecords.size() + rejected.size()));
        }

        AssetLibrary::AssetSearchQuery doorQuery;
        doorQuery.text = "door";
        const auto doorRes = folder.search(doorQuery);
        bool foundDoor = false;
        for (const auto& item : doorRes.items)
        {
            if (item.id == "wcusci3dw")
            {
                foundDoor = true;
                break;
            }
        }
        if (!foundDoor)
        {
            return fail("search(\"door\") did not return wcusci3dw");
        }

        const auto doorInfo = folder.info("wcusci3dw");
        if (!doorInfo.has_value())
        {
            return fail("info(\"wcusci3dw\") missing");
        }

        std::cout << "[INFO] wcusci3dw: title=\"" << doorInfo->title << "\""
                  << " dims=(" << doorInfo->lengthM << "m x " << doorInfo->widthM
                  << "m x " << doorInfo->heightM << "m)"
                  << " bytes=" << doorInfo->bytes << "\n"
                  << "  rootPath=" << doorInfo->rootPath << "\n"
                  << "  previewPath=" << doorInfo->previewPath << "\n"
                  << "  albedo=" << doorInfo->textures.albedo << "\n"
                  << "  normal=" << doorInfo->textures.normal << "\n"
                  << "  roughness=" << doorInfo->textures.roughness << "\n";

        if (doorInfo->lengthM <= 0.0 || doorInfo->widthM <= 0.0 || doorInfo->heightM <= 0.0 ||
            doorInfo->lengthM > 20.0 || doorInfo->heightM > 20.0)
        {
            return fail("wcusci3dw dimensions out of expected metre range");
        }
        if (doorInfo->rootPath.empty() || doorInfo->previewPath.empty() ||
            doorInfo->textures.albedo.empty() || doorInfo->textures.normal.empty())
        {
            return fail("wcusci3dw missing model/preview/texture paths");
        }

        const auto fern = folder.info("vmkpdbeia");
        if (!fern.has_value() || fern->variants.size() < 2 || fern->rootPath.empty())
        {
            return fail("3dplant vmkpdbeia missing separate variants or rootPath");
        }
        std::cout << "[INFO] vmkpdbeia: variants=" << fern->variants.size()
                  << " first=" << fern->variants[0].id
                  << " rootPath=" << fern->rootPath << "\n";

        std::cout << "[PASS] Real Megascans scan test passed.\n";
        return 0;
    }
}

int main()
{
    if (runSyntheticTest() != 0)
    {
        return 1;
    }
    if (runRealMegascansTest() != 0)
    {
        return 1;
    }
    return 0;
}
