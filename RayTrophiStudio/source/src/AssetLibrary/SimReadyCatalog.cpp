#include "AssetLibrary/SimReadyCatalog.h"

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
#include <system_error>
#include <unordered_set>

namespace fs = std::filesystem;

namespace AssetLibrary
{
    namespace
    {
        std::string toLowerAscii(std::string_view text)
        {
            std::string out;
            out.reserve(text.size());
            for (const char ch : text)
            {
                out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
            return out;
        }

        std::string trimAscii(std::string_view text)
        {
            std::size_t begin = 0;
            while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])))
            {
                ++begin;
            }
            std::size_t end = text.size();
            while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])))
            {
                --end;
            }
            return std::string(text.substr(begin, end - begin));
        }

        bool iequalsAscii(std::string_view a, std::string_view b)
        {
            if (a.size() != b.size())
            {
                return false;
            }
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                if (std::tolower(static_cast<unsigned char>(a[i])) !=
                    std::tolower(static_cast<unsigned char>(b[i])))
                {
                    return false;
                }
            }
            return true;
        }

        bool icontainsAscii(std::string_view haystack, std::string_view needle)
        {
            if (needle.empty())
            {
                return true;
            }
            if (haystack.size() < needle.size())
            {
                return false;
            }
            const std::string h = toLowerAscii(haystack);
            const std::string n = toLowerAscii(needle);
            return h.find(n) != std::string::npos;
        }

        std::string pathToUtf8(const fs::path& p)
        {
            const std::u8string u8 = p.generic_u8string();
            return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
        }

        fs::path utf8ToPath(const std::string& s)
        {
            return fs::path(
                reinterpret_cast<const char8_t*>(s.data()),
                reinterpret_cast<const char8_t*>(s.data() + s.size()));
        }

        bool isSafeSinglePathSegment(std::string_view segment)
        {
            if (segment.empty() || segment == "." || segment == "..")
            {
                return false;
            }
            for (const char ch : segment)
            {
                if (ch == '/' || ch == '\\' || ch == ':' || ch == '\0')
                {
                    return false;
                }
            }
            return true;
        }

        bool isSafeRelativeSubpath(std::string_view relPath)
        {
            if (relPath.empty())
            {
                return false;
            }
            if (relPath.front() == '/' || relPath.front() == '\\')
            {
                return false;
            }
            if (relPath.size() >= 2 && relPath[1] == ':' &&
                std::isalpha(static_cast<unsigned char>(relPath[0])))
            {
                return false;
            }

            std::size_t start = 0;
            while (start <= relPath.size())
            {
                const std::size_t slash = relPath.find_first_of("/\\", start);
                const std::string_view part = (slash == std::string_view::npos)
                    ? relPath.substr(start)
                    : relPath.substr(start, slash - start);
                if (part == "..")
                {
                    return false;
                }
                if (slash == std::string_view::npos)
                {
                    break;
                }
                start = slash + 1;
            }
            return true;
        }

        std::string normalizeRelativeSlashes(std::string_view raw)
        {
            std::string out(raw);
            std::replace(out.begin(), out.end(), '\\', '/');
            return out;
        }

        bool matchesCategory(const AssetRecord& rec, const std::string& categoryFilter)
        {
            if (categoryFilter.empty())
            {
                return true;
            }
            return iequalsAscii(rec.category, categoryFilter);
        }

        bool matchesSearchText(const AssetRecord& rec, const std::string& queryText)
        {
            if (queryText.empty())
            {
                return true;
            }
            return icontainsAscii(rec.id, queryText) ||
                icontainsAscii(rec.title, queryText) ||
                icontainsAscii(rec.category, queryText);
        }
    }

    SimReadyCatalog::SimReadyCatalog()
        : m_snapshot(std::make_shared<Snapshot>())
    {
    }

    SimReadyCatalog::SimReadyCatalog(SimReadyCatalog&& other) noexcept
    {
        std::scoped_lock lock(other.m_mutex);
        m_snapshot = std::move(other.m_snapshot);
        m_revision = std::move(other.m_revision);
        m_cacheRoot = std::move(other.m_cacheRoot);
        if (!m_snapshot)
        {
            m_snapshot = std::make_shared<Snapshot>();
        }
        other.m_snapshot = std::make_shared<Snapshot>();
        other.m_revision.clear();
        other.m_cacheRoot.clear();
    }

    SimReadyCatalog& SimReadyCatalog::operator=(SimReadyCatalog&& other) noexcept
    {
        if (this == &other)
        {
            return *this;
        }
        std::scoped_lock lock(m_mutex, other.m_mutex);
        m_snapshot = std::move(other.m_snapshot);
        m_revision = std::move(other.m_revision);
        m_cacheRoot = std::move(other.m_cacheRoot);
        if (!m_snapshot)
        {
            m_snapshot = std::make_shared<Snapshot>();
        }
        other.m_snapshot = std::make_shared<Snapshot>();
        other.m_revision.clear();
        other.m_cacheRoot.clear();
        return *this;
    }

    void SimReadyCatalog::clear()
    {
        std::scoped_lock lock(m_mutex);
        m_snapshot = std::make_shared<Snapshot>();
        m_revision.clear();
        m_cacheRoot.clear();
    }

    bool SimReadyCatalog::load(const std::string& catalogJsonPath,
        const std::string& cacheRootDir,
        std::string& error)
    {
        error.clear();

        const fs::path jsonPath = utf8ToPath(catalogJsonPath);
        std::error_code ec;
        if (catalogJsonPath.empty() || !fs::exists(jsonPath, ec) || !fs::is_regular_file(jsonPath, ec))
        {
            error = "Catalog JSON file does not exist: " + catalogJsonPath;
            return false;
        }

        std::ifstream in(jsonPath, std::ios::binary);
        if (!in.is_open())
        {
            error = "Failed to open catalog JSON file: " + catalogJsonPath;
            return false;
        }

        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string content = ss.str();

        const nlohmann::json doc = nlohmann::json::parse(content, nullptr, false);
        if (doc.is_discarded())
        {
            error = "Malformed catalog JSON: " + catalogJsonPath;
            return false;
        }
        if (!doc.is_object())
        {
            error = "Catalog JSON root must be an object: " + catalogJsonPath;
            return false;
        }

        if (!doc.contains("revision") || !doc["revision"].is_string())
        {
            error = "Catalog JSON missing string field 'revision'";
            return false;
        }
        const std::string revisionVal = trimAscii(doc["revision"].get<std::string>());
        if (!isSafeSinglePathSegment(revisionVal))
        {
            error = "Catalog JSON has invalid 'revision' value";
            return false;
        }

        std::string repoVal;
        if (doc.contains("repo"))
        {
            if (!doc["repo"].is_string())
            {
                error = "Catalog JSON field 'repo' must be a string";
                return false;
            }
            repoVal = trimAscii(doc["repo"].get<std::string>());
        }

        std::string licenseVal;
        if (doc.contains("license"))
        {
            if (!doc["license"].is_string())
            {
                error = "Catalog JSON field 'license' must be a string";
                return false;
            }
            licenseVal = trimAscii(doc["license"].get<std::string>());
        }

        if (doc.contains("root_relative_to"))
        {
            if (!doc["root_relative_to"].is_string())
            {
                error = "Catalog JSON field 'root_relative_to' must be a string";
                return false;
            }
            const std::string relMode = trimAscii(doc["root_relative_to"].get<std::string>());
            if (!relMode.empty() && relMode != "package")
            {
                error = "Unsupported 'root_relative_to' mode: " + relMode;
                return false;
            }
        }

        if (!doc.contains("packages") || !doc["packages"].is_array())
        {
            error = "Catalog JSON missing array field 'packages'";
            return false;
        }

        const std::string attributionText = licenseVal.empty()
            ? std::string("NVIDIA SimReady Assets")
            : ("NVIDIA SimReady Assets (" + licenseVal + ")");

        std::string normalizedCacheRoot = trimAscii(cacheRootDir);
        if (!normalizedCacheRoot.empty())
        {
            normalizedCacheRoot = pathToUtf8(utf8ToPath(normalizedCacheRoot).lexically_normal());
            while (normalizedCacheRoot.size() > 1 && normalizedCacheRoot.back() == '/')
            {
                // Preserve drive root such as "C:/" while trimming trailing slashes.
                if (normalizedCacheRoot.size() == 3 && normalizedCacheRoot[1] == ':')
                {
                    break;
                }
                normalizedCacheRoot.pop_back();
            }
        }

        bool revCacheDirExists = false;
        if (!normalizedCacheRoot.empty())
        {
            const fs::path revDir = utf8ToPath(normalizedCacheRoot) / "packages" / "simready" / utf8ToPath(revisionVal);
            revCacheDirExists = fs::is_directory(revDir, ec);
        }

        auto next = std::make_shared<Snapshot>();
        next->repo = repoVal;
        next->revision = revisionVal;
        next->license = licenseVal;
        next->cacheRoot = normalizedCacheRoot;

        const nlohmann::json& packages = doc["packages"];
        next->records.reserve(packages.size());

        std::unordered_set<std::string> seenIdsLower;
        seenIdsLower.reserve(packages.size());

        for (std::size_t idx = 0; idx < packages.size(); ++idx)
        {
            const nlohmann::json& pkg = packages[idx];
            const std::string fallbackId = "#" + std::to_string(idx);

            if (!pkg.is_object())
            {
                next->rejected.push_back({ fallbackId, "package entry is not an object" });
                continue;
            }

            if (!pkg.contains("id") || !pkg["id"].is_string())
            {
                next->rejected.push_back({ fallbackId, "missing or non-string 'id'" });
                continue;
            }
            const std::string id = trimAscii(pkg["id"].get<std::string>());
            if (!isSafeSinglePathSegment(id))
            {
                next->rejected.push_back({ id.empty() ? fallbackId : id, "invalid package 'id'" });
                continue;
            }

            const std::string idLower = toLowerAscii(id);
            if (!seenIdsLower.insert(idLower).second)
            {
                next->rejected.push_back({ id, "duplicate package 'id'" });
                continue;
            }

            if (!pkg.contains("title") || !pkg["title"].is_string())
            {
                next->rejected.push_back({ id, "missing or non-string 'title'" });
                continue;
            }
            std::string title = trimAscii(pkg["title"].get<std::string>());
            if (title.empty())
            {
                title = id;
            }

            if (!pkg.contains("category") || !pkg["category"].is_string())
            {
                next->rejected.push_back({ id, "missing or non-string 'category'" });
                continue;
            }
            const std::string category = trimAscii(pkg["category"].get<std::string>());

            if (!pkg.contains("root") || !pkg["root"].is_string())
            {
                next->rejected.push_back({ id, "missing or non-string 'root'" });
                continue;
            }
            const std::string rootRel = normalizeRelativeSlashes(trimAscii(pkg["root"].get<std::string>()));
            if (!isSafeRelativeSubpath(rootRel))
            {
                next->rejected.push_back({ id, "invalid relative 'root' path" });
                continue;
            }

            std::string thumbRel;
            if (pkg.contains("thumb") && !pkg["thumb"].is_null())
            {
                if (!pkg["thumb"].is_string())
                {
                    next->rejected.push_back({ id, "non-string 'thumb' field" });
                    continue;
                }
                thumbRel = normalizeRelativeSlashes(trimAscii(pkg["thumb"].get<std::string>()));
                if (!thumbRel.empty() && !isSafeRelativeSubpath(thumbRel))
                {
                    next->rejected.push_back({ id, "invalid relative 'thumb' path" });
                    continue;
                }
            }

            if (!pkg.contains("bytes"))
            {
                next->rejected.push_back({ id, "missing 'bytes' field" });
                continue;
            }
            const nlohmann::json& bytesJson = pkg["bytes"];
            std::uint64_t bytes = 0;
            if (bytesJson.is_number_unsigned())
            {
                bytes = bytesJson.get<std::uint64_t>();
            }
            else if (bytesJson.is_number_integer())
            {
                const std::int64_t signedBytes = bytesJson.get<std::int64_t>();
                if (signedBytes < 0)
                {
                    next->rejected.push_back({ id, "negative 'bytes' field" });
                    continue;
                }
                bytes = static_cast<std::uint64_t>(signedBytes);
            }
            else
            {
                next->rejected.push_back({ id, "non-integer 'bytes' field" });
                continue;
            }

            AssetRecord rec;
            rec.source = "simready";
            rec.id = id;
            rec.title = title;
            rec.category = category;
            rec.license = licenseVal;
            rec.attribution = attributionText;
            rec.rootPath = rootRel;
            rec.previewPath = thumbRel;
            rec.bytes = bytes;
            rec.local = revCacheDirExists && isPackageLocal(normalizedCacheRoot, revisionVal, rec);

            next->records.push_back(std::move(rec));
        }

        std::sort(next->records.begin(), next->records.end(), [](const AssetRecord& a, const AssetRecord& b) {
            return a.id < b.id;
        });

        next->idToIndex.reserve(next->records.size());
        for (std::size_t i = 0; i < next->records.size(); ++i)
        {
            next->idToIndex[toLowerAscii(next->records[i].id)] = i;
        }

        std::scoped_lock lock(m_mutex);
        m_snapshot = std::move(next);
        m_revision = m_snapshot->revision;
        m_cacheRoot = m_snapshot->cacheRoot;
        return true;
    }

    std::shared_ptr<const SimReadyCatalog::Snapshot> SimReadyCatalog::snapshot() const
    {
        std::scoped_lock lock(m_mutex);
        return m_snapshot;
    }

    bool SimReadyCatalog::isPackageLocal(const std::string& cacheRoot,
        const std::string& revision,
        const AssetRecord& rec)
    {
        if (cacheRoot.empty() || revision.empty() || rec.id.empty() || rec.rootPath.empty())
        {
            return false;
        }
        const fs::path rootFile = utf8ToPath(cacheRoot)
            / "packages"
            / "simready"
            / utf8ToPath(revision)
            / utf8ToPath(rec.id)
            / utf8ToPath(rec.rootPath);
        std::error_code ec;
        return fs::exists(rootFile, ec) && fs::is_regular_file(rootFile, ec);
    }

    const std::string& SimReadyCatalog::revision() const
    {
        return m_revision;
    }

    std::string SimReadyCatalog::packageDir(const std::string& id) const
    {
        const std::shared_ptr<const Snapshot> snap = snapshot();
        const std::string trimmedId = trimAscii(id);
        if (snap->cacheRoot.empty() || snap->revision.empty() || !isSafeSinglePathSegment(trimmedId))
        {
            return {};
        }
        const fs::path dir = utf8ToPath(snap->cacheRoot)
            / "packages"
            / "simready"
            / utf8ToPath(snap->revision)
            / utf8ToPath(trimmedId);
        return pathToUtf8(dir);
    }

    std::string SimReadyCatalog::repo() const
    {
        return snapshot()->repo;
    }

    const std::string& SimReadyCatalog::cacheRoot() const
    {
        return m_cacheRoot;
    }

    std::size_t SimReadyCatalog::count() const
    {
        return snapshot()->records.size();
    }

    std::string SimReadyCatalog::sourceId() const
    {
        return "simready";
    }

    AssetSearchResult SimReadyCatalog::search(const AssetSearchQuery& query) const
    {
        const std::shared_ptr<const Snapshot> snap = snapshot();
        const std::string textFilter = trimAscii(query.text);
        const std::string catFilter = trimAscii(query.category);
        const std::size_t safeOffset = (query.offset > 0) ? static_cast<std::size_t>(query.offset) : 0;
        const std::size_t safeLimit = static_cast<std::size_t>(std::clamp(query.limit, 1, 200));

        std::vector<const AssetRecord*> matches;
        matches.reserve(snap->records.size());
        for (const AssetRecord& rec : snap->records)
        {
            if (matchesCategory(rec, catFilter) && matchesSearchText(rec, textFilter))
            {
                matches.push_back(&rec);
            }
        }

        AssetSearchResult result;
        result.total = matches.size();
        if (safeOffset >= matches.size())
        {
            return result;
        }

        const std::size_t endIdx = std::min(matches.size(), safeOffset + safeLimit);
        result.items.reserve(endIdx - safeOffset);
        for (std::size_t i = safeOffset; i < endIdx; ++i)
        {
            AssetRecord item = *matches[i];
            item.local = isPackageLocal(snap->cacheRoot, snap->revision, item);
            result.items.push_back(std::move(item));
        }
        return result;
    }

    std::optional<AssetRecord> SimReadyCatalog::info(const std::string& id) const
    {
        const std::shared_ptr<const Snapshot> snap = snapshot();
        const auto it = snap->idToIndex.find(toLowerAscii(trimAscii(id)));
        if (it == snap->idToIndex.end())
        {
            return std::nullopt;
        }
        AssetRecord item = snap->records[it->second];
        item.local = isPackageLocal(snap->cacheRoot, snap->revision, item);
        return item;
    }

    std::vector<RejectedAsset> SimReadyCatalog::rejected() const
    {
        return snapshot()->rejected;
    }
}
