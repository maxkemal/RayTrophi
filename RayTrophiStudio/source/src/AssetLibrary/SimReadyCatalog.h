#pragma once

#include "AssetLibrary/AssetSource.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace AssetLibrary
{
    // Loads and queries the offline NVIDIA SimReady catalog JSON (simready.json),
    // tracking on-disk cache state under <cacheRootDir>/packages/simready/<revision>/<id>.
    class SimReadyCatalog final : public AssetSource
    {
    public:
        SimReadyCatalog();
        ~SimReadyCatalog() override = default;

        SimReadyCatalog(const SimReadyCatalog&) = delete;
        SimReadyCatalog& operator=(const SimReadyCatalog&) = delete;
        SimReadyCatalog(SimReadyCatalog&& other) noexcept;
        SimReadyCatalog& operator=(SimReadyCatalog&& other) noexcept;

        // Clears all loaded catalog records, metadata, and rejected entries.
        void clear();

        // Reads and validates catalogJsonPath, storing cacheRootDir for local package checks.
        // Returns false and populates error if the file cannot be read or top-level JSON is invalid.
        bool load(const std::string& catalogJsonPath,
            const std::string& cacheRootDir,
            std::string& error);

        const std::string& revision() const;
        std::string packageDir(const std::string& id) const;
        std::string repo() const;
        const std::string& cacheRoot() const;
        std::size_t count() const;

        std::string sourceId() const override;
        AssetSearchResult search(const AssetSearchQuery& query) const override;
        std::optional<AssetRecord> info(const std::string& id) const override;
        std::vector<RejectedAsset> rejected() const override;

    private:
        struct Snapshot
        {
            std::string repo;
            std::string revision;
            std::string license;
            std::string cacheRoot;
            std::vector<AssetRecord> records;
            std::vector<RejectedAsset> rejected;
            std::unordered_map<std::string, std::size_t> idToIndex;
        };

        std::shared_ptr<const Snapshot> snapshot() const;
        static bool isPackageLocal(const std::string& cacheRoot,
            const std::string& revision,
            const AssetRecord& rec);

        mutable std::mutex m_mutex;
        std::shared_ptr<const Snapshot> m_snapshot;
        std::string m_revision;
        std::string m_cacheRoot;
    };
}
