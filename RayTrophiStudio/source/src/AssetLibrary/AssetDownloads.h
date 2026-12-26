#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace AssetLibrary::Downloads
{
    enum class DownloadState
    {
        Queued,
        Listing,
        Downloading,
        Verifying,
        Completed,
        Cancelled,
        Failed
    };

    struct DownloadJobInfo
    {
        std::string jobId;
        std::string source;
        std::string assetId;
        DownloadState state = DownloadState::Queued;
        std::uint64_t bytesDone = 0;
        std::uint64_t bytesTotal = 0;
        std::uint32_t filesDone = 0;
        std::uint32_t filesTotal = 0;
        std::string error;
        std::string localRootPath;
        std::vector<std::string> addedObjects;
    };

    struct DownloadRequest
    {
        std::string source;
        std::string assetId;
        std::string repo = "nvidia/simready-assets";
        std::string revision;
        std::string rootRelativePath;
        std::uint64_t expectedBytes = 0;
        std::string targetPackageDir;
    };

    // Validates that a server-supplied relative path is safe to resolve inside a package root.
    // Rejects empty strings, ".." components, ":" (drive letters / ADS), leading "/" or "\",
    // NUL bytes, and ASCII control characters (< 0x20).
    bool isSafeRelativePath(const std::string& relPath, std::string& error);

    // Validates that a redirect or pagination hostname is an allowed SimReady host.
    // Case-insensitive: allows exact "huggingface.co" and subdomains ending in ".hf.co".
    bool isAllowedSimReadyRedirectHost(const std::string& host);

    // Computes the lowercase 64-character SHA-256 hex digest of a file in 64 KiB streaming chunks.
    bool sha256FileHex(const std::string& path, std::string& outHex, std::string& error);

    // Removes any direct or nested ".tmp_*" staging directories under packagesRoot.
    // Returns the number of directories removed. Never throws.
    std::uint64_t cleanupStaleTempDirs(const std::string& packagesRoot);

    // Computes total size of package directories under packagesRoot
    // (<packagesRoot>/simready/<rev>/<assetId> or direct <packagesRoot>/<assetId>) and evicts
    // oldest-modified (last_write_time) non-protected package directories until total <= maxBytes.
    // Never evicts any directory whose leaf name is in protectedIds. Returns bytes freed. Never throws.
    std::uint64_t evictCacheLru(
        const std::string& packagesRoot,
        std::uint64_t maxBytes,
        const std::set<std::string>& protectedIds);

    class AssetDownloadManager
    {
    public:
        AssetDownloadManager();
        ~AssetDownloadManager();

        AssetDownloadManager(const AssetDownloadManager&) = delete;
        AssetDownloadManager& operator=(const AssetDownloadManager&) = delete;
        AssetDownloadManager(AssetDownloadManager&&) = delete;
        AssetDownloadManager& operator=(AssetDownloadManager&&) = delete;

        std::string enqueue(const DownloadRequest& req);
        bool cancel(const std::string& jobId);
        std::vector<DownloadJobInfo> jobs() const;
        std::optional<DownloadJobInfo> getJob(const std::string& jobId) const;
        void setJobAddedObjects(const std::string& jobId, const std::vector<std::string>& objects);
        void shutdown();

    private:
        struct Impl;
        std::unique_ptr<Impl> m_impl;
    };
}
