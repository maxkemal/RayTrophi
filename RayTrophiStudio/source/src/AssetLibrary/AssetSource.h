#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace AssetLibrary
{
    struct AssetLod
    {
        std::string id;
        std::string modelPath;
    };

    struct AssetVariant
    {
        std::string id;
        std::string modelPath;
        std::string previewPath;
        std::vector<AssetLod> lods;
    };

    struct AssetTextures
    {
        std::string albedo;
        std::string normal;
        std::string roughness;
        std::string ao;
        std::string displacement;
        std::string opacity;
    };

    struct AssetTextureTier
    {
        std::string resolution;
        AssetTextures textures;
    };

    struct AssetRecord
    {
        std::string source;
        std::string id;
        std::string title;
        std::string category;
        std::vector<std::string> tags;
        std::vector<std::string> categories;
        std::string license;
        std::string attribution;
        std::string rootPath;
        std::string previewPath;
        std::uint64_t bytes = 0;
        bool local = false;
        bool materialOnly = false;
        double lengthM = 0.0;
        double widthM = 0.0;
        double heightM = 0.0;
        AssetTextures textures;
        std::vector<AssetTextureTier> textureTiers;
        std::vector<AssetLod> lods;
        std::vector<AssetVariant> variants;
    };

    struct AssetSearchQuery
    {
        std::string text;
        std::string category;
        int offset = 0;
        int limit = 50;
    };

    struct AssetSearchResult
    {
        std::size_t total = 0;
        std::vector<AssetRecord> items;
    };

    struct RejectedAsset
    {
        std::string id;
        std::string reason;
    };

    class AssetSource
    {
    public:
        virtual ~AssetSource() = default;

        virtual std::string sourceId() const = 0;
        virtual AssetSearchResult search(const AssetSearchQuery& query) const = 0;
        virtual std::optional<AssetRecord> info(const std::string& id) const = 0;
        virtual std::vector<RejectedAsset> rejected() const = 0;
    };
}
