#include "AssetLibrary/AssetDownloads.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace AssetLibrary::Downloads;

namespace
{
    int fail(const std::string& msg)
    {
        std::cerr << "[FAIL] " << msg << "\n";
        return 1;
    }

    bool writeBytes(const fs::path& p, const std::string& data)
    {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        if (ec)
        {
            return false;
        }
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        if (!out.is_open())
        {
            return false;
        }
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.flush();
        return out.good();
    }

    int testSafeRelativePath()
    {
        std::string err;

        const std::vector<std::string> accepted = {
            "simready_usd/a.usd",
            "payloads/tex/albedo.png",
            "simready_usd/a..b.usd",
            "mesh.usda"
        };
        for (const std::string& p : accepted)
        {
            if (!isSafeRelativePath(p, err))
            {
                return fail("Expected safe relative path to be accepted: '" + p + "', got: " + err);
            }
            if (!err.empty())
            {
                return fail("Expected empty error for accepted path: '" + p + "'");
            }
        }

        const std::vector<std::string> rejected = {
            "",
            "../a",
            "a/../../b",
            "a\\..\\b",
            "a/..",
            "..",
            "/abs",
            "\\abs",
            "C:/foo",
            "foo:bar",
            std::string("a\0b", 3),
            "a\nb",
            "a\tb"
        };
        for (const std::string& p : rejected)
        {
            if (isSafeRelativePath(p, err))
            {
                return fail("Expected unsafe relative path to be rejected: '" + p + "'");
            }
            if (err.empty())
            {
                return fail("Expected non-empty error for rejected path");
            }
        }

        return 0;
    }

    int testAllowedRedirectHost()
    {
        const std::vector<std::string> accepted = {
            "huggingface.co",
            "HUGGINGFACE.CO",
            "HuggingFace.Co",
            "cdn-lfs.hf.co",
            "us.gcp.cdn.hf.co",
            "CAS-BRIDGE.XETHUB.HF.CO"
        };
        for (const std::string& h : accepted)
        {
            if (!isAllowedSimReadyRedirectHost(h))
            {
                return fail("Expected host to be allowed: '" + h + "'");
            }
        }

        const std::vector<std::string> rejected = {
            "",
            "evil.com",
            "hf.co",
            ".hf.co",
            "hf.co.evil.com",
            "nothuggingface.co",
            "huggingface.co.evil.com",
            "fakehuggingface.co",
            "cdn..hf.co",
            "cdn.hf.co:443",
            "cdn.hf.co/path",
            " cdn.hf.co",
            "huggingface.co."
        };
        for (const std::string& h : rejected)
        {
            if (isAllowedSimReadyRedirectHost(h))
            {
                return fail("Expected host to be rejected: '" + h + "'");
            }
        }

        return 0;
    }

    int testSha256FileHex(const fs::path& root)
    {
        const fs::path abcFile = root / "sha" / "abc.txt";
        if (!writeBytes(abcFile, "abc"))
        {
            return fail("Failed to write abc.txt");
        }

        std::string hex;
        std::string err;
        if (!sha256FileHex(abcFile.string(), hex, err))
        {
            return fail("sha256FileHex failed on abc.txt: " + err);
        }
        const std::string expectedAbc =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        if (hex != expectedAbc)
        {
            return fail("SHA-256 mismatch for 'abc': expected " + expectedAbc + ", got " + hex);
        }

        const fs::path emptyFile = root / "sha" / "empty.bin";
        if (!writeBytes(emptyFile, ""))
        {
            return fail("Failed to write empty.bin");
        }
        if (!sha256FileHex(emptyFile.string(), hex, err))
        {
            return fail("sha256FileHex failed on empty.bin: " + err);
        }
        const std::string expectedEmpty =
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        if (hex != expectedEmpty)
        {
            return fail("SHA-256 mismatch for empty file: got " + hex);
        }

        // Multi-chunk (> 64 KiB) deterministic verification (100000 x 'a').
        const fs::path largeFile = root / "sha" / "100k_a.bin";
        if (!writeBytes(largeFile, std::string(100000, 'a')))
        {
            return fail("Failed to write 100k_a.bin");
        }
        if (!sha256FileHex(largeFile.string(), hex, err))
        {
            return fail("sha256FileHex failed on 100k_a.bin: " + err);
        }
        const std::string expected100kA =
            "6d1cf22d7cc09b085dfc25ee1a1f3ae0265804c607bc2074ad253bcc82fd81ee";
        if (hex != expected100kA)
        {
            return fail("SHA-256 mismatch for 100k 'a' file: got " + hex);
        }

        if (sha256FileHex((root / "sha" / "does_not_exist.bin").string(), hex, err))
        {
            return fail("Expected sha256FileHex to fail on missing file");
        }
        if (err.empty())
        {
            return fail("Expected non-empty error on missing file");
        }

        return 0;
    }

    int testCleanupStaleTempDirs(const fs::path& root)
    {
        const fs::path pkgRoot = root / "cleanup_packages";
        const fs::path directTmp = pkgRoot / ".tmp_foo_1";
        const fs::path nestedTmp = pkgRoot / "simready" / "main" / ".tmp_bar_2";
        const fs::path realPkg = pkgRoot / "simready" / "main" / "fork_k01";

        if (!writeBytes(directTmp / "partial.usd", "partial_1") ||
            !writeBytes(directTmp / ".tmp_inner" / "x.bin", "partial_inner") ||
            !writeBytes(nestedTmp / "partial.png", "partial_2") ||
            !writeBytes(realPkg / "simready_usd" / "fork.usd", "valid_usd"))
        {
            return fail("Failed to create cleanup test fixtures");
        }

        const std::uint64_t removed = cleanupStaleTempDirs(pkgRoot.string());
        if (removed != 2)
        {
            return fail("Expected 2 stale .tmp_* directories removed, got " +
                std::to_string(removed));
        }

        std::error_code ec;
        if (fs::exists(directTmp, ec))
        {
            return fail("Expected direct .tmp_foo_1 to be removed");
        }
        if (fs::exists(nestedTmp, ec))
        {
            return fail("Expected nested .tmp_bar_2 to be removed");
        }
        if (!fs::exists(realPkg / "simready_usd" / "fork.usd", ec))
        {
            return fail("Expected real package fork_k01 to be preserved");
        }

        if (cleanupStaleTempDirs((root / "nonexistent_dir").string()) != 0)
        {
            return fail("Expected 0 for nonexistent cleanup root");
        }

        return 0;
    }

    int testEvictCacheLru(const fs::path& root)
    {
        // Test simready/<rev>/<assetId> layout + protected active-project ID.
        const fs::path simRoot = root / "lru_simready";
        const fs::path pkgProtectedOldest = simRoot / "simready" / "rev1" / "active_fork_k01";
        const fs::path pkgOldestUnprotected = simRoot / "simready" / "rev1" / "old_chair_a01";
        const fs::path pkgMiddleUnprotected = simRoot / "simready" / "rev1" / "mid_table_b02";
        const fs::path pkgNewestUnprotected = simRoot / "simready" / "rev1" / "new_lamp_c03";

        if (!writeBytes(pkgProtectedOldest / "data.bin", std::string(400, 'P')) ||
            !writeBytes(pkgOldestUnprotected / "data.bin", std::string(300, 'O')) ||
            !writeBytes(pkgMiddleUnprotected / "data.bin", std::string(300, 'M')) ||
            !writeBytes(pkgNewestUnprotected / "data.bin", std::string(200, 'N')))
        {
            return fail("Failed to create LRU test packages");
        }

        const auto baseTime = fs::file_time_type::clock::now();
        std::error_code ec;
        fs::last_write_time(pkgProtectedOldest, baseTime - std::chrono::hours(100), ec);
        fs::last_write_time(pkgOldestUnprotected, baseTime - std::chrono::hours(50), ec);
        fs::last_write_time(pkgMiddleUnprotected, baseTime - std::chrono::hours(20), ec);
        fs::last_write_time(pkgNewestUnprotected, baseTime - std::chrono::hours(1), ec);
        if (ec)
        {
            return fail("Failed to set directory timestamps for LRU test");
        }

        // Total = 400 + 300 + 300 + 200 = 1200 bytes. Max = 650 bytes.
        // Protected oldest (400) MUST survive; oldest unprotected (300) + middle (300) = 600 freed ->
        // remaining = 400 + 200 = 600 <= 650.
        const std::set<std::string> protectedIds = { "active_fork_k01" };
        const std::uint64_t freed = evictCacheLru(simRoot.string(), 650, protectedIds);
        if (freed != 600)
        {
            return fail("Expected 600 bytes freed by evictCacheLru, got " + std::to_string(freed));
        }

        if (!fs::exists(pkgProtectedOldest, ec))
        {
            return fail("Protected package active_fork_k01 was evicted");
        }
        if (fs::exists(pkgOldestUnprotected, ec))
        {
            return fail("Expected old_chair_a01 to be evicted");
        }
        if (fs::exists(pkgMiddleUnprotected, ec))
        {
            return fail("Expected mid_table_b02 to be evicted");
        }
        if (!fs::exists(pkgNewestUnprotected, ec))
        {
            return fail("Expected new_lamp_c03 to be preserved");
        }

        // Also test direct <packagesRoot>/<assetId> layout.
        const fs::path directRoot = root / "lru_direct";
        const fs::path dOld = directRoot / "pkg_old";
        const fs::path dNew = directRoot / "pkg_new";
        if (!writeBytes(dOld / "a.bin", std::string(500, '1')) ||
            !writeBytes(dNew / "b.bin", std::string(500, '2')))
        {
            return fail("Failed to create direct LRU packages");
        }
        fs::last_write_time(dOld, baseTime - std::chrono::hours(10), ec);
        fs::last_write_time(dNew, baseTime - std::chrono::hours(1), ec);

        const std::uint64_t freedDirect = evictCacheLru(directRoot.string(), 550, {});
        if (freedDirect != 500 || fs::exists(dOld, ec) || !fs::exists(dNew, ec))
        {
            return fail("Direct LRU eviction failed");
        }

        return 0;
    }

    int testOfflineManagerState(const fs::path& root)
    {
        AssetDownloadManager mgr;

        // Enqueue an offline-invalid job (unsupported source -> fails locally with zero network).
        DownloadRequest invalidSourceReq;
        invalidSourceReq.source = "unsupported_offline_test";
        invalidSourceReq.assetId = "test_item";
        invalidSourceReq.targetPackageDir = (root / "mgr" / "test_item").string();
        const std::string badJobId = mgr.enqueue(invalidSourceReq);

        // Wait briefly for the single worker to mark it Failed.
        DownloadJobInfo info;
        for (int i = 0; i < 100; ++i)
        {
            auto opt = mgr.getJob(badJobId);
            if (opt.has_value() &&
                (opt->state == DownloadState::Failed || opt->state == DownloadState::Completed))
            {
                info = *opt;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        if (info.state != DownloadState::Failed || info.error.empty())
        {
            return fail("Expected offline unsupported source job to transition to Failed");
        }

        mgr.setJobAddedObjects(badJobId, { "obj_a", "obj_b" });
        const auto updated = mgr.getJob(badJobId);
        if (!updated.has_value() || updated->addedObjects.size() != 2 ||
            updated->addedObjects[0] != "obj_a")
        {
            return fail("setJobAddedObjects did not persist addedObjects");
        }

        if (mgr.jobs().empty())
        {
            return fail("Expected jobs() to return recorded job");
        }

        if (mgr.cancel(badJobId))
        {
            return fail("Expected cancel() on already Failed job to return false");
        }

        mgr.shutdown();
        return 0;
    }
}

int main()
{
    const fs::path root = fs::temp_directory_path() / "rt_antigravity_p4_dl_test_fixture";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    int rc = 0;
    if (rc == 0) rc = testSafeRelativePath();
    if (rc == 0) rc = testAllowedRedirectHost();
    if (rc == 0) rc = testSha256FileHex(root);
    if (rc == 0) rc = testCleanupStaleTempDirs(root);
    if (rc == 0) rc = testEvictCacheLru(root);
    if (rc == 0) rc = testOfflineManagerState(root);

    fs::remove_all(root, ec);

    if (rc == 0)
    {
        std::cout << "[PASS] asset_downloads_test\n";
    }
    return rc;
}
