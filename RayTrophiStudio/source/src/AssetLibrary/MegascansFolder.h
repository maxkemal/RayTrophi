#pragma once

#include "AssetLibrary/AssetSource.h"

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace AssetLibrary
{
    // Scans a local Quixel Bridge / Megascans download directory (3d, 3dplant, surface, atlas)
    // into an immutable thread-safe snapshot of AssetRecord entries.
    class MegascansFolder final : public AssetSource
    {
    public:
        MegascansFolder();
        ~MegascansFolder() override = default;

        MegascansFolder(const MegascansFolder&) = delete;
        MegascansFolder& operator=(const MegascansFolder&) = delete;
        MegascansFolder(MegascansFolder&& other) noexcept;
        MegascansFolder& operator=(MegascansFolder&& other) noexcept;

        // Clears all scanned records and rejected entries.
        void clear();

        // Scans rootDir for Megascans category folders (3d, 3dplant, surface, atlas).
        // Returns false and populates error if rootDir does not exist or is not a directory.
        bool scan(const std::string& rootDir, std::string& error);

        std::string rootDir() const;
        std::size_t count() const;

        std::string sourceId() const override;
        AssetSearchResult search(const AssetSearchQuery& query) const override;
        std::optional<AssetRecord> info(const std::string& id) const override;
        std::vector<RejectedAsset> rejected() const override;

    private:
        struct Snapshot
        {
            std::string rootDir;
            std::vector<AssetRecord> records;
            std::vector<RejectedAsset> rejected;
            std::unordered_map<std::string, std::size_t> idToIndex;
        };

        std::shared_ptr<const Snapshot> snapshot() const;

        mutable std::mutex m_mutex;
        std::shared_ptr<const Snapshot> m_snapshot;
    };
}
