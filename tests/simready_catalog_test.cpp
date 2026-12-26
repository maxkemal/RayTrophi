#include "AssetLibrary/SimReadyCatalog.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{
    int fail(const std::string& msg)
    {
        std::cerr << "[FAIL] " << msg << "\n";
        return 1;
    }

    std::string pathToUtf8(const fs::path& p)
    {
        const std::u8string u8 = p.generic_u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    }

    void writeTextFile(const fs::path& p, const std::string& content)
    {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary);
        out << content;
    }

    fs::path resolveCatalogPath()
    {
        const fs::path rel = fs::path("RayTrophiStudio") / "assets" / "asset_library" / "simready.json";
        if (fs::exists(rel))
        {
            return rel;
        }
        const fs::path parentRel = fs::path("..") / rel;
        if (fs::exists(parentRel))
        {
            return parentRel;
        }
        return rel;
    }

    int runRealCatalogTests(const fs::path& tempRoot)
    {
        const fs::path catalogPath = resolveCatalogPath();
        if (!fs::exists(catalogPath))
        {
            return fail("Real catalog not found at: " + pathToUtf8(catalogPath));
        }

        const fs::path cacheDir = tempRoot / "cache";
        std::error_code ec;
        fs::remove_all(cacheDir, ec);
        fs::create_directories(cacheDir, ec);

        AssetLibrary::SimReadyCatalog catalog;
        if (catalog.sourceId() != "simready")
        {
            return fail("sourceId() != simready");
        }

        std::string err;
        if (!catalog.load(pathToUtf8(catalogPath), pathToUtf8(cacheDir), err))
        {
            return fail("Failed to load real simready.json: " + err);
        }

        if (catalog.count() != 3285)
        {
            return fail("Expected 3285 packages, got " + std::to_string(catalog.count()));
        }
        if (!catalog.rejected().empty())
        {
            return fail("Expected 0 rejected packages in real catalog, got " +
                std::to_string(catalog.rejected().size()));
        }
        if (catalog.repo() != "nvidia/simready-assets")
        {
            return fail("Unexpected repo(): " + catalog.repo());
        }
        if (catalog.revision() != "c87614185fef57102b9c9dc1d44b5fa7a2a5d844")
        {
            return fail("Unexpected revision(): " + catalog.revision());
        }
        if (catalog.cacheRoot() != pathToUtf8(cacheDir))
        {
            return fail("Unexpected cacheRoot(): " + catalog.cacheRoot());
        }

        // Verify full search total and deterministic sorting by id
        AssetLibrary::AssetSearchQuery allQuery;
        allQuery.offset = 0;
        allQuery.limit = 500; // Must clamp to 200
        const AssetLibrary::AssetSearchResult allPage = catalog.search(allQuery);
        if (allPage.total != 3285)
        {
            return fail("Expected search({}).total == 3285, got " + std::to_string(allPage.total));
        }
        if (allPage.items.size() != 200)
        {
            return fail("Expected limit=500 to clamp to 200, got " +
                std::to_string(allPage.items.size()));
        }
        for (std::size_t i = 1; i < allPage.items.size(); ++i)
        {
            if (!(allPage.items[i - 1].id < allPage.items[i].id))
            {
                return fail("Records not sorted deterministically by id at index " +
                    std::to_string(i));
            }
        }

        // Verify limit lower clamp to 1
        AssetLibrary::AssetSearchQuery minLimitQuery;
        minLimitQuery.offset = 0;
        minLimitQuery.limit = 0;
        const AssetLibrary::AssetSearchResult minLimitRes = catalog.search(minLimitQuery);
        if (minLimitRes.items.size() != 1)
        {
            return fail("Expected limit=0 to clamp to 1, got " +
                std::to_string(minLimitRes.items.size()));
        }

        // Verify search("fork") finds kitchenware_fork_k01 (offline, local == false)
        AssetLibrary::AssetSearchQuery forkQuery;
        forkQuery.text = "fork";
        forkQuery.limit = 100;
        const AssetLibrary::AssetSearchResult forkRes = catalog.search(forkQuery);
        bool foundForkK01 = false;
        bool foundNullThumbFork = false;
        for (const auto& item : forkRes.items)
        {
            if (item.id == "kitchenware_fork_k01")
            {
                foundForkK01 = true;
                if (item.local)
                {
                    return fail("kitchenware_fork_k01 should initially have local == false");
                }
                if (item.previewPath.empty())
                {
                    return fail("kitchenware_fork_k01 should have non-empty previewPath");
                }
            }
            if (item.id == "dishware_cutlery_fork_a01")
            {
                foundNullThumbFork = true;
                if (!item.previewPath.empty())
                {
                    return fail("dishware_cutlery_fork_a01 has thumb=null, previewPath should be empty");
                }
            }
        }
        if (!foundForkK01)
        {
            return fail("search(\"fork\") did not find kitchenware_fork_k01");
        }
        if (!foundNullThumbFork)
        {
            return fail("search(\"fork\") did not find dishware_cutlery_fork_a01");
        }

        // Verify info("Xray_machine_HVgenerator_a01")
        const auto xrayInfo = catalog.info("Xray_machine_HVgenerator_a01");
        if (!xrayInfo.has_value())
        {
            return fail("info(\"Xray_machine_HVgenerator_a01\") returned nullopt");
        }
        if (xrayInfo->source != "simready" ||
            xrayInfo->bytes != 132402416ULL ||
            xrayInfo->license != "CC-BY-4.0" ||
            xrayInfo->attribution != "NVIDIA SimReady Assets (CC-BY-4.0)" ||
            xrayInfo->category != "xray")
        {
            return fail("Xray_machine_HVgenerator_a01 metadata mismatch");
        }

        // Verify packageDir() and local cache refresh on dummy USD creation
        const auto forkInfoBefore = catalog.info("kitchenware_fork_k01");
        if (!forkInfoBefore.has_value())
        {
            return fail("info(\"kitchenware_fork_k01\") returned nullopt");
        }
        if (forkInfoBefore->local)
        {
            return fail("kitchenware_fork_k01 should be local == false before creating file");
        }

        const std::string expectedPkgDir = pathToUtf8(
            cacheDir / "packages" / "simready" / catalog.revision() / "kitchenware_fork_k01");
        if (catalog.packageDir("kitchenware_fork_k01") != expectedPkgDir)
        {
            return fail("packageDir mismatch: got " + catalog.packageDir("kitchenware_fork_k01") +
                ", expected " + expectedPkgDir);
        }

        const fs::path dummyUsd = fs::path(expectedPkgDir) / forkInfoBefore->rootPath;
        writeTextFile(dummyUsd, "#usda 1.0\n");

        const auto forkInfoAfter = catalog.info("kitchenware_fork_k01");
        if (!forkInfoAfter.has_value() || !forkInfoAfter->local)
        {
            return fail("info(\"kitchenware_fork_k01\")->local should be true after creating dummy USD");
        }

        // Verify search() also refreshes local status on returned page items
        AssetLibrary::AssetSearchQuery exactForkQuery;
        exactForkQuery.text = "kitchenware_fork_k01";
        const AssetLibrary::AssetSearchResult exactForkRes = catalog.search(exactForkQuery);
        if (exactForkRes.items.size() != 1 || !exactForkRes.items[0].local)
        {
            return fail("search() did not refresh local == true on kitchenware_fork_k01");
        }

        // Verify pagination + case-insensitive category filter
        AssetLibrary::AssetSearchQuery catPage1;
        catPage1.text = "fork";
        catPage1.category = "KITCHENWARE";
        catPage1.offset = 0;
        catPage1.limit = 5;
        const AssetLibrary::AssetSearchResult resPage1 = catalog.search(catPage1);

        AssetLibrary::AssetSearchQuery catPage2 = catPage1;
        catPage2.offset = 5;
        const AssetLibrary::AssetSearchResult resPage2 = catalog.search(catPage2);

        if (resPage1.total < 10 || resPage1.items.size() != 5 || resPage2.items.empty())
        {
            return fail("Pagination with category filter returned unexpected counts");
        }
        if (resPage1.total != resPage2.total)
        {
            return fail("Pagination total mismatch between page 1 and page 2");
        }
        for (const auto& item : resPage1.items)
        {
            if (item.category != "kitchenware")
            {
                return fail("Category filter leaked non-kitchenware item: " + item.id);
            }
            for (const auto& item2 : resPage2.items)
            {
                if (item.id == item2.id)
                {
                    return fail("Duplicate item across pagination pages: " + item.id);
                }
            }
        }

        AssetLibrary::AssetSearchQuery beyondEnd = catPage1;
        beyondEnd.offset = 10000;
        const AssetLibrary::AssetSearchResult emptyPage = catalog.search(beyondEnd);
        if (emptyPage.total != resPage1.total || !emptyPage.items.empty())
        {
            return fail("Offset past end should preserve total and return empty items");
        }

        fs::remove_all(cacheDir, ec);
        return 0;
    }

    int runMalformedJsonTests(const fs::path& tempRoot)
    {
        const fs::path badDir = tempRoot / "malformed";
        std::error_code ec;
        fs::remove_all(badDir, ec);
        fs::create_directories(badDir, ec);

        AssetLibrary::SimReadyCatalog catalog;
        std::string err;

        // 1. Non-existent file
        if (catalog.load(pathToUtf8(badDir / "missing.json"), pathToUtf8(badDir), err) || err.empty())
        {
            return fail("Missing catalog file should fail cleanly with error");
        }

        // 2. Broken JSON syntax
        const fs::path syntaxBad = badDir / "syntax_bad.json";
        writeTextFile(syntaxBad, "{ invalid json !!!");
        if (catalog.load(pathToUtf8(syntaxBad), pathToUtf8(badDir), err) || err.empty())
        {
            return fail("Broken JSON syntax should fail cleanly");
        }

        // 3. Wrong top-level type
        const fs::path arrayRoot = badDir / "array_root.json";
        writeTextFile(arrayRoot, "[1, 2, 3]");
        if (catalog.load(pathToUtf8(arrayRoot), pathToUtf8(badDir), err) || err.empty())
        {
            return fail("Array root JSON should fail cleanly");
        }

        // 4. Non-string revision
        const fs::path badRev = badDir / "bad_rev.json";
        writeTextFile(badRev, R"({"revision": 12345, "packages": []})");
        if (catalog.load(pathToUtf8(badRev), pathToUtf8(badDir), err) || err.empty())
        {
            return fail("Non-string revision should fail cleanly");
        }

        // 5. Missing packages array
        const fs::path badPkgs = badDir / "bad_pkgs.json";
        writeTextFile(badPkgs, R"({"revision": "rev1", "packages": "nope"})");
        if (catalog.load(pathToUtf8(badPkgs), pathToUtf8(badDir), err) || err.empty())
        {
            return fail("Non-array packages should fail cleanly");
        }

        // 6. Valid header with mixed valid & malformed package entries
        const fs::path mixed = badDir / "mixed.json";
        writeTextFile(mixed, R"({
            "repo": "nvidia/simready-assets",
            "revision": "rev_test_1",
            "license": "CC-BY-4.0",
            "root_relative_to": "package",
            "packages": [
                "not_an_object",
                {"id": 99, "title": "Bad Id", "category": "misc", "root": "a.usd", "bytes": 10},
                {"id": "../escape", "title": "Traversal", "category": "misc", "root": "a.usd", "bytes": 10},
                {"id": "bad_bytes", "title": "Neg", "category": "misc", "root": "a.usd", "bytes": -5},
                {"id": "bad_thumb", "title": "Thumb", "category": "misc", "root": "a.usd", "thumb": 42, "bytes": 10},
                {"id": "valid_item_01", "title": "Valid Item", "category": "prop", "root": "sim/valid.usd", "thumb": null, "bytes": 4096}
            ]
        })");
        if (!catalog.load(pathToUtf8(mixed), pathToUtf8(badDir), err))
        {
            return fail("Mixed catalog should load valid items cleanly: " + err);
        }
        if (catalog.count() != 1)
        {
            return fail("Expected 1 valid item in mixed catalog, got " + std::to_string(catalog.count()));
        }
        if (catalog.rejected().size() != 5)
        {
            return fail("Expected 5 rejected items in mixed catalog, got " +
                std::to_string(catalog.rejected().size()));
        }
        const auto validInfo = catalog.info("valid_item_01");
        if (!validInfo.has_value() || validInfo->bytes != 4096 || !validInfo->previewPath.empty())
        {
            return fail("Valid item in mixed catalog has unexpected fields");
        }

        fs::remove_all(badDir, ec);
        return 0;
    }
}

int main()
{
    const fs::path tempRoot = fs::temp_directory_path() / "rt_antigravity_p4_cat";
    std::error_code ec;
    fs::create_directories(tempRoot, ec);

    if (runRealCatalogTests(tempRoot) != 0)
    {
        fs::remove_all(tempRoot, ec);
        return 1;
    }
    if (runMalformedJsonTests(tempRoot) != 0)
    {
        fs::remove_all(tempRoot, ec);
        return 1;
    }

    fs::remove_all(tempRoot, ec);
    std::cout << "[PASS] simready_catalog_test passed all checks (3285 packages, cache, pagination, malformed JSON).\n";
    return 0;
}
