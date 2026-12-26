#include "AssetLibrary/AssetDownloads.h"

#include "json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#include <bcrypt.h>
#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "bcrypt.lib")
#endif

namespace fs = std::filesystem;

namespace AssetLibrary::Downloads
{
    namespace
    {
        constexpr int kMaxHttpAttempts = 3;
        constexpr int kMaxRedirectHops = 8;
        constexpr std::size_t kMaxConcurrentFileDownloads = 4;
        constexpr std::size_t kIoChunkBytes = 65536;
        constexpr std::size_t kMaxListingResponseBytes = 64u * 1024u * 1024u;
        constexpr std::uint64_t kMaxRetrySleepSeconds = 120;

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

        std::string stripTrailingSlashes(std::string s)
        {
            while (s.size() > 1 && (s.back() == '/' || s.back() == '\\'))
            {
                // Keep Windows drive root like "C:/" intact if someone ever passes a root.
                if (s.size() == 3 && s[1] == ':')
                {
                    break;
                }
                s.pop_back();
            }
            return s;
        }

        bool startsWithTmpPrefix(const std::string& filename)
        {
            return filename.rfind(".tmp_", 0) == 0;
        }

        bool isValidSha256Hex(std::string_view hex, std::string& outLower)
        {
            if (hex.size() != 64)
            {
                return false;
            }
            outLower.clear();
            outLower.reserve(64);
            for (const char ch : hex)
            {
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (!std::isxdigit(uch))
                {
                    return false;
                }
                outLower.push_back(static_cast<char>(std::tolower(uch)));
            }
            return true;
        }

        std::string formatHexBytes(const std::uint8_t* data, std::size_t len)
        {
            static constexpr char kHexDigits[] = "0123456789abcdef";
            std::string out;
            out.reserve(len * 2);
            for (std::size_t i = 0; i < len; ++i)
            {
                const std::uint8_t b = data[i];
                out.push_back(kHexDigits[(b >> 4) & 0x0F]);
                out.push_back(kHexDigits[b & 0x0F]);
            }
            return out;
        }

        std::string makeRandomNonceHex()
        {
            std::uint64_t val = 0;
            try
            {
                std::random_device rd;
                val = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
            }
            catch (...)
            {
                val = static_cast<std::uint64_t>(
                    std::chrono::steady_clock::now().time_since_epoch().count());
            }
            std::ostringstream oss;
            oss << std::hex << val;
            return oss.str();
        }

        std::string sanitizeFilenameToken(std::string_view raw)
        {
            std::string out;
            out.reserve(raw.size());
            for (const char ch : raw)
            {
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (std::isalnum(uch) || ch == '_' || ch == '-' || ch == '.')
                {
                    out.push_back(ch);
                }
                else
                {
                    out.push_back('_');
                }
            }
            if (out.empty())
            {
                out = "pkg";
            }
            return out;
        }

        bool containsDisallowedPackageSegment(std::string_view relPath)
        {
            const std::string lower = "/" + toLowerAscii(relPath);
            // Replace backslashes if any exist so matching is uniform.
            std::string normalized;
            normalized.reserve(lower.size());
            for (const char ch : lower)
            {
                normalized.push_back(ch == '\\' ? '/' : ch);
            }
            return normalized.find("/.thumbs/") != std::string::npos ||
                normalized.find("/source_assets/") != std::string::npos;
        }

        std::string percentEncodePathKeepingSlashes(std::string_view path)
        {
            static constexpr char kHex[] = "0123456789ABCDEF";
            std::string out;
            out.reserve(path.size());
            for (const unsigned char c : path)
            {
                const bool safe =
                    (c >= 'a' && c <= 'z') ||
                    (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') ||
                    c == '-' || c == '_' || c == '.' || c == '~' || c == '/';
                if (safe)
                {
                    out.push_back(static_cast<char>(c));
                }
                else
                {
                    out.push_back('%');
                    out.push_back(kHex[(c >> 4) & 0x0F]);
                    out.push_back(kHex[c & 0x0F]);
                }
            }
            return out;
        }

        struct ParsedHttpsUrl
        {
            std::string host;
            std::uint16_t port = 443;
            std::string pathAndQuery;
        };

        bool parseHttpsUrl(const std::string& url, ParsedHttpsUrl& out, std::string& error)
        {
            constexpr std::string_view kHttpsPrefix = "https://";
            if (url.size() <= kHttpsPrefix.size() ||
                !iequalsAscii(std::string_view(url).substr(0, kHttpsPrefix.size()), kHttpsPrefix))
            {
                error = "Only HTTPS URLs are allowed";
                return false;
            }

            std::string_view rest(url);
            rest.remove_prefix(kHttpsPrefix.size());

            // Strip any fragment.
            const std::size_t hashPos = rest.find('#');
            if (hashPos != std::string_view::npos)
            {
                rest = rest.substr(0, hashPos);
            }

            const std::size_t pathPos = rest.find_first_of("/?");
            const std::string_view authority =
                (pathPos == std::string_view::npos) ? rest : rest.substr(0, pathPos);
            const std::string_view tail =
                (pathPos == std::string_view::npos) ? std::string_view() : rest.substr(pathPos);

            if (authority.empty())
            {
                error = "URL has empty host";
                return false;
            }
            if (authority.find('@') != std::string_view::npos)
            {
                error = "URL userinfo is not allowed";
                return false;
            }

            std::string_view hostPart = authority;
            std::uint16_t port = 443;
            const std::size_t colonPos = authority.find(':');
            if (colonPos != std::string_view::npos)
            {
                hostPart = authority.substr(0, colonPos);
                const std::string_view portPart = authority.substr(colonPos + 1);
                if (portPart.empty())
                {
                    error = "URL has empty port";
                    return false;
                }
                std::uint32_t parsedPort = 0;
                for (const char ch : portPart)
                {
                    if (ch < '0' || ch > '9')
                    {
                        error = "URL has invalid port";
                        return false;
                    }
                    parsedPort = parsedPort * 10u + static_cast<std::uint32_t>(ch - '0');
                    if (parsedPort > 65535u)
                    {
                        error = "URL port out of range";
                        return false;
                    }
                }
                if (parsedPort == 0u)
                {
                    error = "URL port must be non-zero";
                    return false;
                }
                port = static_cast<std::uint16_t>(parsedPort);
            }

            out.host = std::string(hostPart);
            out.port = port;
            if (!isAllowedSimReadyRedirectHost(out.host))
            {
                error = "Disallowed host: " + out.host;
                return false;
            }

            if (tail.empty())
            {
                out.pathAndQuery = "/";
            }
            else if (tail.front() == '?')
            {
                out.pathAndQuery = "/" + std::string(tail);
            }
            else
            {
                out.pathAndQuery = std::string(tail);
            }
            return true;
        }

        bool resolveHttpsLocation(
            const ParsedHttpsUrl& base,
            const std::string& rawLocation,
            std::string& outUrl,
            std::string& error)
        {
            const std::string loc = trimAscii(rawLocation);
            if (loc.empty())
            {
                error = "Empty redirect Location header";
                return false;
            }

            if (loc.size() >= 8 && iequalsAscii(std::string_view(loc).substr(0, 8), "https://"))
            {
                outUrl = loc;
            }
            else if (loc.size() >= 7 && iequalsAscii(std::string_view(loc).substr(0, 7), "http://"))
            {
                error = "Refusing insecure HTTP redirect";
                return false;
            }
            else if (loc.size() >= 2 && loc[0] == '/' && loc[1] == '/')
            {
                outUrl = "https:" + loc;
            }
            else if (loc[0] == '/')
            {
                std::string origin = "https://" + base.host;
                if (base.port != 443)
                {
                    origin += ":" + std::to_string(base.port);
                }
                outUrl = origin + loc;
            }
            else
            {
                error = "Unsupported relative redirect Location: " + loc;
                return false;
            }

            ParsedHttpsUrl validated;
            return parseHttpsUrl(outUrl, validated, error);
        }

        bool isRelNextParams(std::string_view params)
        {
            // Match rel=next or rel="next" in semicolon-separated Link parameters.
            std::size_t pos = 0;
            while (pos < params.size())
            {
                const std::size_t semi = params.find(';', pos);
                const std::string_view token = trimAscii(
                    semi == std::string_view::npos
                        ? params.substr(pos)
                        : params.substr(pos, semi - pos));
                const std::size_t eq = token.find('=');
                if (eq != std::string_view::npos)
                {
                    const std::string_view key = trimAscii(token.substr(0, eq));
                    std::string_view val = trimAscii(token.substr(eq + 1));
                    if (val.size() >= 2 && val.front() == '"' && val.back() == '"')
                    {
                        val = val.substr(1, val.size() - 2);
                    }
                    if (iequalsAscii(key, "rel"))
                    {
                        // rel can contain space-separated link relation types.
                        std::size_t vpos = 0;
                        while (vpos < val.size())
                        {
                            while (vpos < val.size() &&
                                std::isspace(static_cast<unsigned char>(val[vpos])))
                            {
                                ++vpos;
                            }
                            std::size_t vend = vpos;
                            while (vend < val.size() &&
                                !std::isspace(static_cast<unsigned char>(val[vend])))
                            {
                                ++vend;
                            }
                            if (vend > vpos &&
                                iequalsAscii(val.substr(vpos, vend - vpos), "next"))
                            {
                                return true;
                            }
                            vpos = vend;
                        }
                    }
                }
                if (semi == std::string_view::npos)
                {
                    break;
                }
                pos = semi + 1;
            }
            return false;
        }

        std::string parseNextLinkUrl(
            const std::vector<std::string>& linkHeaders,
            const ParsedHttpsUrl& currentUrl,
            std::string& error)
        {
            error.clear();
            for (const std::string& header : linkHeaders)
            {
                std::size_t pos = 0;
                while (pos < header.size())
                {
                    const std::size_t lt = header.find('<', pos);
                    if (lt == std::string::npos)
                    {
                        break;
                    }
                    const std::size_t gt = header.find('>', lt + 1);
                    if (gt == std::string::npos)
                    {
                        break;
                    }
                    const std::string urlPart = header.substr(lt + 1, gt - lt - 1);

                    // Parameters run until the next comma outside quotes or end of header.
                    std::size_t paramEnd = gt + 1;
                    bool inQuotes = false;
                    while (paramEnd < header.size())
                    {
                        const char ch = header[paramEnd];
                        if (ch == '"')
                        {
                            inQuotes = !inQuotes;
                        }
                        else if (ch == ',' && !inQuotes)
                        {
                            break;
                        }
                        ++paramEnd;
                    }

                    const std::string_view params(
                        header.data() + gt + 1,
                        paramEnd - (gt + 1));
                    if (isRelNextParams(params))
                    {
                        std::string resolved;
                        if (!resolveHttpsLocation(currentUrl, urlPart, resolved, error))
                        {
                            return {};
                        }
                        return resolved;
                    }
                    pos = (paramEnd < header.size()) ? (paramEnd + 1) : paramEnd;
                }
            }
            return {};
        }

        std::uint64_t parseRateLimitDelaySeconds(
            const std::string& rateLimitHeader,
            const std::string& retryAfterHeader,
            int attempt)
        {
            // Look for "t=(\d+)" token in RateLimit header, e.g. `"api";r=0;t=45`.
            for (std::size_t i = 0; i + 2 < rateLimitHeader.size(); ++i)
            {
                if ((rateLimitHeader[i] == 't' || rateLimitHeader[i] == 'T') &&
                    rateLimitHeader[i + 1] == '=')
                {
                    const bool validBoundary =
                        (i == 0) ||
                        std::isspace(static_cast<unsigned char>(rateLimitHeader[i - 1])) ||
                        rateLimitHeader[i - 1] == ';' ||
                        rateLimitHeader[i - 1] == ',';
                    if (!validBoundary)
                    {
                        continue;
                    }
                    std::size_t j = i + 2;
                    if (j < rateLimitHeader.size() &&
                        std::isdigit(static_cast<unsigned char>(rateLimitHeader[j])))
                    {
                        std::uint64_t seconds = 0;
                        while (j < rateLimitHeader.size() &&
                            std::isdigit(static_cast<unsigned char>(rateLimitHeader[j])))
                        {
                            seconds = seconds * 10u +
                                static_cast<std::uint64_t>(rateLimitHeader[j] - '0');
                            if (seconds >= kMaxRetrySleepSeconds)
                            {
                                return kMaxRetrySleepSeconds;
                            }
                            ++j;
                        }
                        return std::min<std::uint64_t>(seconds + 1u, kMaxRetrySleepSeconds);
                    }
                }
            }

            const std::string retryTrimmed = trimAscii(retryAfterHeader);
            if (!retryTrimmed.empty())
            {
                bool allDigits = true;
                std::uint64_t seconds = 0;
                for (const char ch : retryTrimmed)
                {
                    if (!std::isdigit(static_cast<unsigned char>(ch)))
                    {
                        allDigits = false;
                        break;
                    }
                    seconds = seconds * 10u + static_cast<std::uint64_t>(ch - '0');
                    if (seconds >= kMaxRetrySleepSeconds)
                    {
                        seconds = kMaxRetrySleepSeconds;
                        break;
                    }
                }
                if (allDigits)
                {
                    return std::min<std::uint64_t>(seconds + 1u, kMaxRetrySleepSeconds);
                }
            }

            const std::uint64_t expShift = static_cast<std::uint64_t>(std::min(attempt, 5));
            return std::min<std::uint64_t>(1ull << expShift, kMaxRetrySleepSeconds);
        }

        struct PackageEntry
        {
            fs::path path;
            std::string leafId;
            std::uint64_t bytes = 0;
            fs::file_time_type mtime = fs::file_time_type::min();
        };

        std::uint64_t computeDirectoryBytes(const fs::path& dir)
        {
            std::uint64_t total = 0;
            std::error_code ec;
            fs::recursive_directory_iterator it(
                dir,
                fs::directory_options::skip_permission_denied,
                ec);
            const fs::recursive_directory_iterator end;
            while (!ec && it != end)
            {
                std::error_code fileEc;
                if (it->is_regular_file(fileEc))
                {
                    const std::uint64_t sz = it->file_size(fileEc);
                    if (!fileEc)
                    {
                        total += sz;
                    }
                }
                it.increment(ec);
            }
            return total;
        }

#ifdef _WIN32
        std::wstring utf8ToWide(std::string_view utf8)
        {
            if (utf8.empty())
            {
                return {};
            }
            const int needed = MultiByteToWideChar(
                CP_UTF8,
                MB_ERR_INVALID_CHARS,
                utf8.data(),
                static_cast<int>(utf8.size()),
                nullptr,
                0);
            if (needed <= 0)
            {
                // Fallback without strict flag so unexpected paths still translate cleanly.
                const int fallbackNeeded = MultiByteToWideChar(
                    CP_UTF8,
                    0,
                    utf8.data(),
                    static_cast<int>(utf8.size()),
                    nullptr,
                    0);
                if (fallbackNeeded <= 0)
                {
                    return {};
                }
                std::wstring out(static_cast<std::size_t>(fallbackNeeded), L'\0');
                MultiByteToWideChar(
                    CP_UTF8,
                    0,
                    utf8.data(),
                    static_cast<int>(utf8.size()),
                    out.data(),
                    fallbackNeeded);
                return out;
            }
            std::wstring out(static_cast<std::size_t>(needed), L'\0');
            MultiByteToWideChar(
                CP_UTF8,
                MB_ERR_INVALID_CHARS,
                utf8.data(),
                static_cast<int>(utf8.size()),
                out.data(),
                needed);
            return out;
        }

        std::string wideToUtf8(std::wstring_view wide)
        {
            if (wide.empty())
            {
                return {};
            }
            const int needed = WideCharToMultiByte(
                CP_UTF8,
                0,
                wide.data(),
                static_cast<int>(wide.size()),
                nullptr,
                0,
                nullptr,
                nullptr);
            if (needed <= 0)
            {
                return {};
            }
            std::string out(static_cast<std::size_t>(needed), '\0');
            WideCharToMultiByte(
                CP_UTF8,
                0,
                wide.data(),
                static_cast<int>(wide.size()),
                out.data(),
                needed,
                nullptr,
                nullptr);
            return out;
        }

        std::string formatWin32Error(const char* prefix, DWORD errCode)
        {
            std::ostringstream oss;
            oss << prefix << " (Win32 error " << errCode << ")";
            return oss.str();
        }

        struct ScopedWinHttpHandle
        {
            HINTERNET handle = nullptr;
            ~ScopedWinHttpHandle()
            {
                reset();
            }
            void reset(HINTERNET next = nullptr)
            {
                if (handle != nullptr)
                {
                    WinHttpCloseHandle(handle);
                }
                handle = next;
            }
            ScopedWinHttpHandle() = default;
            explicit ScopedWinHttpHandle(HINTERNET h) : handle(h) {}
            ScopedWinHttpHandle(const ScopedWinHttpHandle&) = delete;
            ScopedWinHttpHandle& operator=(const ScopedWinHttpHandle&) = delete;
        };

        struct ScopedWinHandle
        {
            HANDLE handle = INVALID_HANDLE_VALUE;
            ~ScopedWinHandle()
            {
                if (handle != INVALID_HANDLE_VALUE && handle != nullptr)
                {
                    CloseHandle(handle);
                }
            }
            explicit ScopedWinHandle(HANDLE h) : handle(h) {}
            ScopedWinHandle(const ScopedWinHandle&) = delete;
            ScopedWinHandle& operator=(const ScopedWinHandle&) = delete;
        };

        struct ScopedBcryptAlg
        {
            BCRYPT_ALG_HANDLE handle = nullptr;
            ~ScopedBcryptAlg()
            {
                if (handle != nullptr)
                {
                    BCryptCloseAlgorithmProvider(handle, 0);
                }
            }
        };

        struct ScopedBcryptHash
        {
            BCRYPT_HASH_HANDLE handle = nullptr;
            ~ScopedBcryptHash()
            {
                if (handle != nullptr)
                {
                    BCryptDestroyHash(handle);
                }
            }
        };

        std::string querySingleHeaderUtf8(HINTERNET hRequest, DWORD queryFlag, LPCWSTR customName)
        {
            DWORD sizeBytes = 0;
            if (!WinHttpQueryHeaders(
                    hRequest,
                    queryFlag,
                    customName,
                    WINHTTP_NO_OUTPUT_BUFFER,
                    &sizeBytes,
                    WINHTTP_NO_HEADER_INDEX))
            {
                if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || sizeBytes < sizeof(wchar_t))
                {
                    return {};
                }
            }
            if (sizeBytes < sizeof(wchar_t))
            {
                return {};
            }
            std::wstring buf(sizeBytes / sizeof(wchar_t), L'\0');
            if (!WinHttpQueryHeaders(
                    hRequest,
                    queryFlag,
                    customName,
                    buf.data(),
                    &sizeBytes,
                    WINHTTP_NO_HEADER_INDEX))
            {
                return {};
            }
            std::size_t charCount = sizeBytes / sizeof(wchar_t);
            while (charCount > 0 && buf[charCount - 1] == L'\0')
            {
                --charCount;
            }
            return wideToUtf8(std::wstring_view(buf.data(), charCount));
        }

        std::vector<std::string> queryMultiHeaderUtf8(HINTERNET hRequest, LPCWSTR customName)
        {
            std::vector<std::string> values;
            DWORD index = 0;
            for (;;)
            {
                DWORD sizeBytes = 0;
                if (!WinHttpQueryHeaders(
                        hRequest,
                        WINHTTP_QUERY_CUSTOM,
                        customName,
                        WINHTTP_NO_OUTPUT_BUFFER,
                        &sizeBytes,
                        &index))
                {
                    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || sizeBytes < sizeof(wchar_t))
                    {
                        break;
                    }
                    std::wstring buf(sizeBytes / sizeof(wchar_t), L'\0');
                    if (!WinHttpQueryHeaders(
                            hRequest,
                            WINHTTP_QUERY_CUSTOM,
                            customName,
                            buf.data(),
                            &sizeBytes,
                            &index))
                    {
                        break;
                    }
                    std::size_t charCount = sizeBytes / sizeof(wchar_t);
                    while (charCount > 0 && buf[charCount - 1] == L'\0')
                    {
                        --charCount;
                    }
                    values.push_back(wideToUtf8(std::wstring_view(buf.data(), charCount)));
                }
                else
                {
                    break;
                }
            }
            return values;
        }

        bool checkFreeSpaceDouble(
            const fs::path& dirPath,
            std::uint64_t expectedBytes,
            std::string& error)
        {
            if (expectedBytes == 0)
            {
                return true;
            }
            if (expectedBytes > (std::numeric_limits<std::uint64_t>::max)() / 2u)
            {
                error = "Expected package size overflows disk space requirement";
                return false;
            }
            const std::uint64_t requiredBytes = expectedBytes * 2u;

            std::error_code ec;
            fs::path probe = dirPath;
            while (!probe.empty() && !fs::exists(probe, ec))
            {
                const fs::path parent = probe.parent_path();
                if (parent == probe)
                {
                    break;
                }
                probe = parent;
            }
            if (probe.empty())
            {
                probe = dirPath;
            }

            ULARGE_INTEGER freeBytesAvailable{};
            const std::wstring wProbe = probe.wstring();
            if (!GetDiskFreeSpaceExW(wProbe.c_str(), &freeBytesAvailable, nullptr, nullptr))
            {
                error = formatWin32Error("GetDiskFreeSpaceExW failed", GetLastError());
                return false;
            }

            if (freeBytesAvailable.QuadPart < requiredBytes)
            {
                std::ostringstream oss;
                oss << "Insufficient disk space: require " << requiredBytes
                    << " bytes (2x package size), only " << freeBytesAvailable.QuadPart
                    << " bytes available";
                error = oss.str();
                return false;
            }
            return true;
        }
#endif
    }

    bool isSafeRelativePath(const std::string& relPath, std::string& error)
    {
        error.clear();
        if (relPath.empty())
        {
            error = "Relative path must not be empty";
            return false;
        }

        if (relPath.front() == '/' || relPath.front() == '\\')
        {
            error = "Relative path must not start with '/' or '\\'";
            return false;
        }

        for (const char ch : relPath)
        {
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (uch < 0x20u)
            {
                error = "Relative path contains NUL or ASCII control character";
                return false;
            }
            if (ch == ':')
            {
                error = "Relative path must not contain ':'";
                return false;
            }
        }

        std::size_t segStart = 0;
        for (std::size_t i = 0; i <= relPath.size(); ++i)
        {
            if (i == relPath.size() || relPath[i] == '/' || relPath[i] == '\\')
            {
                const std::string_view segment(relPath.data() + segStart, i - segStart);
                if (segment == "..")
                {
                    error = "Relative path must not contain '..' components";
                    return false;
                }
                segStart = i + 1;
            }
        }

        return true;
    }

    bool isAllowedSimReadyRedirectHost(const std::string& host)
    {
        if (host.empty())
        {
            return false;
        }

        std::string lower;
        lower.reserve(host.size());
        for (const char ch : host)
        {
            const unsigned char uch = static_cast<unsigned char>(ch);
            const bool isHostnameChar =
                (uch >= 'a' && uch <= 'z') ||
                (uch >= 'A' && uch <= 'Z') ||
                (uch >= '0' && uch <= '9') ||
                ch == '.' || ch == '-';
            if (!isHostnameChar)
            {
                return false;
            }
            lower.push_back(static_cast<char>(std::tolower(uch)));
        }

        if (lower.front() == '.' || lower.back() == '.')
        {
            return false;
        }
        if (lower.find("..") != std::string::npos)
        {
            return false;
        }

        if (lower == "huggingface.co")
        {
            return true;
        }

        constexpr std::string_view kHfSuffix = ".hf.co";
        if (lower.size() > kHfSuffix.size() &&
            lower.compare(lower.size() - kHfSuffix.size(), kHfSuffix.size(), kHfSuffix) == 0)
        {
            return true;
        }

        return false;
    }

    bool sha256FileHex(const std::string& path, std::string& outHex, std::string& error)
    {
        outHex.clear();
        error.clear();

#ifdef _WIN32
        const std::wstring wPath = utf8ToWide(path);
        if (wPath.empty())
        {
            error = "File path is empty or invalid UTF-8";
            return false;
        }

        ScopedWinHandle fileHandle(CreateFileW(
            wPath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr));
        if (fileHandle.handle == INVALID_HANDLE_VALUE)
        {
            error = formatWin32Error("Failed to open file for SHA-256", GetLastError());
            return false;
        }

        ScopedBcryptAlg alg;
        NTSTATUS status = BCryptOpenAlgorithmProvider(
            &alg.handle,
            BCRYPT_SHA256_ALGORITHM,
            nullptr,
            0);
        if (status < 0)
        {
            error = "BCryptOpenAlgorithmProvider(SHA256) failed";
            return false;
        }

        DWORD objLen = 0;
        DWORD hashLen = 0;
        DWORD cbData = 0;
        status = BCryptGetProperty(
            alg.handle,
            BCRYPT_OBJECT_LENGTH,
            reinterpret_cast<PUCHAR>(&objLen),
            sizeof(objLen),
            &cbData,
            0);
        if (status < 0 || objLen == 0)
        {
            error = "BCryptGetProperty(BCRYPT_OBJECT_LENGTH) failed";
            return false;
        }

        status = BCryptGetProperty(
            alg.handle,
            BCRYPT_HASH_LENGTH,
            reinterpret_cast<PUCHAR>(&hashLen),
            sizeof(hashLen),
            &cbData,
            0);
        if (status < 0 || hashLen != 32)
        {
            error = "BCryptGetProperty(BCRYPT_HASH_LENGTH) failed";
            return false;
        }

        std::vector<UCHAR> hashObj(objLen);
        ScopedBcryptHash hash;
        status = BCryptCreateHash(
            alg.handle,
            &hash.handle,
            hashObj.data(),
            objLen,
            nullptr,
            0,
            0);
        if (status < 0)
        {
            error = "BCryptCreateHash failed";
            return false;
        }

        std::array<std::uint8_t, kIoChunkBytes> chunk{};
        for (;;)
        {
            DWORD bytesRead = 0;
            if (!ReadFile(
                    fileHandle.handle,
                    chunk.data(),
                    static_cast<DWORD>(chunk.size()),
                    &bytesRead,
                    nullptr))
            {
                error = formatWin32Error("ReadFile failed during SHA-256", GetLastError());
                return false;
            }
            if (bytesRead == 0)
            {
                break;
            }
            status = BCryptHashData(hash.handle, chunk.data(), bytesRead, 0);
            if (status < 0)
            {
                error = "BCryptHashData failed";
                return false;
            }
        }

        std::array<std::uint8_t, 32> digest{};
        status = BCryptFinishHash(hash.handle, digest.data(), hashLen, 0);
        if (status < 0)
        {
            error = "BCryptFinishHash failed";
            return false;
        }

        outHex = formatHexBytes(digest.data(), digest.size());
        return true;
#else
        (void)path;
        error = "SHA-256 CNG helper is only implemented on Windows";
        return false;
#endif
    }

    std::uint64_t cleanupStaleTempDirs(const std::string& packagesRoot)
    {
        try
        {
            if (packagesRoot.empty())
            {
                return 0;
            }
            const fs::path root = utf8ToPath(packagesRoot);
            std::error_code ec;
            if (!fs::exists(root, ec) || !fs::is_directory(root, ec))
            {
                return 0;
            }

            std::vector<fs::path> toRemove;
            fs::recursive_directory_iterator it(
                root,
                fs::directory_options::skip_permission_denied,
                ec);
            const fs::recursive_directory_iterator end;
            while (!ec && it != end)
            {
                std::error_code dirEc;
                if (it->is_directory(dirEc))
                {
                    const std::string leaf = pathToUtf8(it->path().filename());
                    if (startsWithTmpPrefix(leaf))
                    {
                        toRemove.push_back(it->path());
                        it.disable_recursion_pending();
                    }
                }
                it.increment(ec);
            }

            std::uint64_t removedCount = 0;
            for (const fs::path& dir : toRemove)
            {
                std::error_code rmEc;
                fs::remove_all(dir, rmEc);
                if (!rmEc || !fs::exists(dir, rmEc))
                {
                    ++removedCount;
                }
            }
            return removedCount;
        }
        catch (...)
        {
            return 0;
        }
    }

    std::uint64_t evictCacheLru(
        const std::string& packagesRoot,
        std::uint64_t maxBytes,
        const std::set<std::string>& protectedIds)
    {
        try
        {
            if (packagesRoot.empty())
            {
                return 0;
            }
            const fs::path root = utf8ToPath(packagesRoot);
            std::error_code ec;
            if (!fs::exists(root, ec) || !fs::is_directory(root, ec))
            {
                return 0;
            }

            std::vector<PackageEntry> packages;
            fs::directory_iterator rootIt(
                root,
                fs::directory_options::skip_permission_denied,
                ec);
            const fs::directory_iterator dirEnd;
            while (!ec && rootIt != dirEnd)
            {
                std::error_code d1Ec;
                if (rootIt->is_directory(d1Ec))
                {
                    const std::string d1Name = pathToUtf8(rootIt->path().filename());
                    if (!startsWithTmpPrefix(d1Name))
                    {
                        if (iequalsAscii(d1Name, "simready"))
                        {
                            std::error_code revEc;
                            fs::directory_iterator revIt(
                                rootIt->path(),
                                fs::directory_options::skip_permission_denied,
                                revEc);
                            while (!revEc && revIt != dirEnd)
                            {
                                std::error_code revDirEc;
                                if (revIt->is_directory(revDirEc))
                                {
                                    const std::string revName =
                                        pathToUtf8(revIt->path().filename());
                                    if (!startsWithTmpPrefix(revName))
                                    {
                                        std::error_code pkgEc;
                                        fs::directory_iterator pkgIt(
                                            revIt->path(),
                                            fs::directory_options::skip_permission_denied,
                                            pkgEc);
                                        while (!pkgEc && pkgIt != dirEnd)
                                        {
                                            std::error_code pkgDirEc;
                                            if (pkgIt->is_directory(pkgDirEc))
                                            {
                                                const std::string leaf =
                                                    pathToUtf8(pkgIt->path().filename());
                                                if (!startsWithTmpPrefix(leaf))
                                                {
                                                    PackageEntry entry;
                                                    entry.path = pkgIt->path();
                                                    entry.leafId = leaf;
                                                    packages.push_back(std::move(entry));
                                                }
                                            }
                                            pkgIt.increment(pkgEc);
                                        }
                                    }
                                }
                                revIt.increment(revEc);
                            }
                        }
                        else
                        {
                            PackageEntry entry;
                            entry.path = rootIt->path();
                            entry.leafId = d1Name;
                            packages.push_back(std::move(entry));
                        }
                    }
                }
                rootIt.increment(ec);
            }

            std::uint64_t totalBytes = 0;
            for (PackageEntry& pkg : packages)
            {
                pkg.bytes = computeDirectoryBytes(pkg.path);
                std::error_code timeEc;
                const fs::file_time_type t = fs::last_write_time(pkg.path, timeEc);
                pkg.mtime = timeEc ? fs::file_time_type::min() : t;
                totalBytes += pkg.bytes;
            }

            if (totalBytes <= maxBytes)
            {
                return 0;
            }

            std::vector<PackageEntry> evictable;
            evictable.reserve(packages.size());
            for (const PackageEntry& pkg : packages)
            {
                if (protectedIds.find(pkg.leafId) == protectedIds.end())
                {
                    evictable.push_back(pkg);
                }
            }

            std::sort(
                evictable.begin(),
                evictable.end(),
                [](const PackageEntry& a, const PackageEntry& b)
                {
                    if (a.mtime != b.mtime)
                    {
                        return a.mtime < b.mtime;
                    }
                    return pathToUtf8(a.path) < pathToUtf8(b.path);
                });

            std::uint64_t bytesFreed = 0;
            for (const PackageEntry& pkg : evictable)
            {
                if (totalBytes <= maxBytes)
                {
                    break;
                }
                std::error_code rmEc;
                fs::remove_all(pkg.path, rmEc);
                if (!rmEc || !fs::exists(pkg.path, rmEc))
                {
                    totalBytes = (totalBytes > pkg.bytes) ? (totalBytes - pkg.bytes) : 0;
                    bytesFreed += pkg.bytes;
                }
            }

            return bytesFreed;
        }
        catch (...)
        {
            return 0;
        }
    }

    struct AssetDownloadManager::Impl
    {
        struct JobEntry
        {
            DownloadJobInfo info;
            DownloadRequest req;
            std::atomic<bool> cancelRequested{false};
        };

        mutable std::mutex mutex;
        std::condition_variable cv;
        std::deque<std::string> queue;
        std::vector<std::string> jobOrder;
        std::unordered_map<std::string, std::shared_ptr<JobEntry>> jobsById;
        std::atomic<std::uint64_t> nextJobNumber{1};
        std::atomic<bool> shuttingDown{false};
        std::shared_ptr<JobEntry> activeJob;
        std::thread worker;

        Impl()
        {
            worker = std::thread([this]()
            {
                workerLoop();
            });
        }

        ~Impl()
        {
            shutdown();
        }

        void shutdown()
        {
            bool expected = false;
            if (!shuttingDown.compare_exchange_strong(expected, true))
            {
                if (worker.joinable())
                {
                    worker.join();
                }
                return;
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (activeJob)
                {
                    activeJob->cancelRequested.store(true);
                }
                for (const std::string& id : queue)
                {
                    auto it = jobsById.find(id);
                    if (it != jobsById.end() && it->second->info.state == DownloadState::Queued)
                    {
                        it->second->cancelRequested.store(true);
                        it->second->info.state = DownloadState::Cancelled;
                        it->second->info.error = "Cancelled during shutdown";
                    }
                }
                queue.clear();
            }
            cv.notify_all();
            if (worker.joinable())
            {
                worker.join();
            }
        }

        static bool isTerminalState(DownloadState st)
        {
            return st == DownloadState::Completed ||
                st == DownloadState::Cancelled ||
                st == DownloadState::Failed;
        }

        bool isCancelled(const JobEntry& job) const
        {
            return shuttingDown.load() || job.cancelRequested.load();
        }

        void sleepInterruptibleSeconds(const JobEntry& job, std::uint64_t seconds)
        {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
            while (!isCancelled(job))
            {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline)
                {
                    break;
                }
                const auto remaining = deadline - now;
                const auto slice = std::min<std::chrono::milliseconds>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(remaining),
                    std::chrono::milliseconds(50));
                std::this_thread::sleep_for(slice);
            }
        }

        void setJobState(
            const std::shared_ptr<JobEntry>& job,
            DownloadState state,
            const std::string& error = {})
        {
            std::lock_guard<std::mutex> lock(mutex);
            job->info.state = state;
            if (!error.empty())
            {
                job->info.error = error;
            }
        }

#ifdef _WIN32
        struct ListedFile
        {
            std::string relPath;
            std::uint64_t size = 0;
            std::string expectedSha256;
        };

        bool performHttpsGet(
            HINTERNET hSession,
            const JobEntry& job,
            const std::string& initialUrl,
            std::string* outBody,
            const fs::path* outFilePath,
            std::vector<std::string>* outLinkHeaders,
            std::atomic<std::uint64_t>* sharedBytesDone,
            std::string& error)
        {
            error.clear();

            for (int attempt = 0; attempt < kMaxHttpAttempts; ++attempt)
            {
                if (isCancelled(job))
                {
                    error = "Download cancelled";
                    return false;
                }

                std::uint64_t attemptBytesWritten = 0;
                bool retryable = false;
                std::uint64_t retryDelaySeconds =
                    static_cast<std::uint64_t>(1ull << std::min(attempt, 5));

                std::string currentUrl = initialUrl;
                bool finished = false;

                for (int hop = 0; hop <= kMaxRedirectHops; ++hop)
                {
                    if (isCancelled(job))
                    {
                        error = "Download cancelled";
                        return false;
                    }

                    ParsedHttpsUrl parsed;
                    if (!parseHttpsUrl(currentUrl, parsed, error))
                    {
                        return false;
                    }

                    const std::wstring wHost = utf8ToWide(parsed.host);
                    const std::wstring wPath = utf8ToWide(parsed.pathAndQuery);

                    ScopedWinHttpHandle hConnect(WinHttpConnect(
                        hSession,
                        wHost.c_str(),
                        static_cast<INTERNET_PORT>(parsed.port),
                        0));
                    if (hConnect.handle == nullptr)
                    {
                        error = formatWin32Error("WinHttpConnect failed", GetLastError());
                        retryable = true;
                        break;
                    }

                    ScopedWinHttpHandle hRequest(WinHttpOpenRequest(
                        hConnect.handle,
                        L"GET",
                        wPath.c_str(),
                        nullptr,
                        WINHTTP_NO_REFERER,
                        WINHTTP_DEFAULT_ACCEPT_TYPES,
                        WINHTTP_FLAG_SECURE));
                    if (hRequest.handle == nullptr)
                    {
                        error = formatWin32Error("WinHttpOpenRequest failed", GetLastError());
                        retryable = true;
                        break;
                    }

                    DWORD redirectPolicy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
                    if (!WinHttpSetOption(
                            hRequest.handle,
                            WINHTTP_OPTION_REDIRECT_POLICY,
                            &redirectPolicy,
                            sizeof(redirectPolicy)))
                    {
                        error = formatWin32Error(
                            "WinHttpSetOption(WINHTTP_OPTION_REDIRECT_POLICY_NEVER) failed",
                            GetLastError());
                        return false;
                    }

                    const wchar_t* headers = (outBody != nullptr)
                        ? L"Accept: application/json\r\n"
                        : L"Accept: */*\r\n";

                    if (!WinHttpSendRequest(
                            hRequest.handle,
                            headers,
                            static_cast<DWORD>(-1L),
                            WINHTTP_NO_REQUEST_DATA,
                            0,
                            0,
                            0) ||
                        !WinHttpReceiveResponse(hRequest.handle, nullptr))
                    {
                        const DWORD winErr = GetLastError();
                        error = formatWin32Error("WinHTTP request failed", winErr);
                        retryable = true;
                        break;
                    }

                    DWORD statusCode = 0;
                    DWORD statusSize = sizeof(statusCode);
                    if (!WinHttpQueryHeaders(
                            hRequest.handle,
                            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX,
                            &statusCode,
                            &statusSize,
                            WINHTTP_NO_HEADER_INDEX))
                    {
                        error = formatWin32Error("WinHttpQueryHeaders(STATUS_CODE) failed", GetLastError());
                        retryable = true;
                        break;
                    }

                    if (statusCode == 301 || statusCode == 302 || statusCode == 303 ||
                        statusCode == 307 || statusCode == 308)
                    {
                        if (hop == kMaxRedirectHops)
                        {
                            error = "Too many HTTP redirects";
                            return false;
                        }
                        const std::string loc = querySingleHeaderUtf8(
                            hRequest.handle,
                            WINHTTP_QUERY_LOCATION,
                            WINHTTP_HEADER_NAME_BY_INDEX);
                        std::string nextUrl;
                        if (!resolveHttpsLocation(parsed, loc, nextUrl, error))
                        {
                            return false;
                        }
                        currentUrl = std::move(nextUrl);
                        continue;
                    }

                    if (statusCode == 429 || (statusCode >= 500 && statusCode < 600))
                    {
                        const std::string rateLimit = querySingleHeaderUtf8(
                            hRequest.handle,
                            WINHTTP_QUERY_CUSTOM,
                            L"RateLimit");
                        const std::string retryAfter = querySingleHeaderUtf8(
                            hRequest.handle,
                            WINHTTP_QUERY_RETRY_AFTER,
                            WINHTTP_HEADER_NAME_BY_INDEX);
                        retryDelaySeconds = parseRateLimitDelaySeconds(
                            rateLimit,
                            retryAfter,
                            attempt);
                        error = "HTTP " + std::to_string(statusCode) + " from " + parsed.host;
                        retryable = true;
                        break;
                    }

                    if (statusCode != 200)
                    {
                        error = "HTTP " + std::to_string(statusCode) + " from " + currentUrl;
                        return false;
                    }

                    if (outLinkHeaders != nullptr)
                    {
                        *outLinkHeaders = queryMultiHeaderUtf8(hRequest.handle, L"Link");
                    }

                    if (outBody != nullptr)
                    {
                        outBody->clear();
                    }

                    std::ofstream fileOut;
                    if (outFilePath != nullptr)
                    {
                        fileOut.open(*outFilePath, std::ios::binary | std::ios::trunc);
                        if (!fileOut.is_open())
                        {
                            error = "Failed to open staging file for writing: " +
                                pathToUtf8(*outFilePath);
                            return false;
                        }
                    }

                    std::array<char, kIoChunkBytes> buffer{};
                    bool streamError = false;
                    for (;;)
                    {
                        if (isCancelled(job))
                        {
                            error = "Download cancelled";
                            return false;
                        }

                        DWORD available = 0;
                        if (!WinHttpQueryDataAvailable(hRequest.handle, &available))
                        {
                            error = formatWin32Error("WinHttpQueryDataAvailable failed", GetLastError());
                            streamError = true;
                            break;
                        }
                        if (available == 0)
                        {
                            break;
                        }

                        DWORD toRead = std::min<DWORD>(
                            available,
                            static_cast<DWORD>(buffer.size()));
                        DWORD bytesRead = 0;
                        if (!WinHttpReadData(hRequest.handle, buffer.data(), toRead, &bytesRead))
                        {
                            error = formatWin32Error("WinHttpReadData failed", GetLastError());
                            streamError = true;
                            break;
                        }
                        if (bytesRead == 0)
                        {
                            break;
                        }

                        if (outBody != nullptr)
                        {
                            if (outBody->size() + bytesRead > kMaxListingResponseBytes)
                            {
                                error = "API response exceeded size limit";
                                return false;
                            }
                            outBody->append(buffer.data(), bytesRead);
                        }
                        if (outFilePath != nullptr)
                        {
                            fileOut.write(buffer.data(), static_cast<std::streamsize>(bytesRead));
                            if (!fileOut.good())
                            {
                                error = "Disk write failed for " + pathToUtf8(*outFilePath);
                                return false;
                            }
                        }

                        attemptBytesWritten += bytesRead;
                        if (sharedBytesDone != nullptr)
                        {
                            const std::uint64_t doneNow =
                                sharedBytesDone->fetch_add(bytesRead) + bytesRead;
                            std::lock_guard<std::mutex> lock(mutex);
                            if (auto it = jobsById.find(job.info.jobId); it != jobsById.end())
                            {
                                it->second->info.bytesDone = doneNow;
                            }
                        }
                    }

                    if (outFilePath != nullptr)
                    {
                        fileOut.flush();
                        if (!fileOut.good())
                        {
                            error = "Disk flush failed for " + pathToUtf8(*outFilePath);
                            return false;
                        }
                        fileOut.close();
                    }

                    if (streamError)
                    {
                        retryable = true;
                        break;
                    }

                    finished = true;
                    break;
                }

                if (finished)
                {
                    return true;
                }

                if (sharedBytesDone != nullptr && attemptBytesWritten > 0)
                {
                    sharedBytesDone->fetch_sub(attemptBytesWritten);
                }

                if (!retryable || attempt + 1 >= kMaxHttpAttempts || isCancelled(job))
                {
                    return false;
                }

                sleepInterruptibleSeconds(job, retryDelaySeconds);
            }

            return false;
        }
#endif

        void processJob(const std::shared_ptr<JobEntry>& job)
        {
            if (isCancelled(*job))
            {
                setJobState(job, DownloadState::Cancelled, "Download cancelled");
                return;
            }

#ifndef _WIN32
            setJobState(job, DownloadState::Failed, "AssetDownloadManager requires Windows WinHTTP");
            return;
#else
            const DownloadRequest req = job->req;

            if (!req.source.empty() && !iequalsAscii(req.source, "simready"))
            {
                setJobState(job, DownloadState::Failed, "Unsupported download source: " + req.source);
                return;
            }

            std::string pathErr;
            if (req.assetId.empty() ||
                req.assetId.find('/') != std::string::npos ||
                req.assetId.find('\\') != std::string::npos ||
                !isSafeRelativePath(req.assetId, pathErr))
            {
                setJobState(job, DownloadState::Failed, "Invalid assetId");
                return;
            }

            if (!req.rootRelativePath.empty() && !isSafeRelativePath(req.rootRelativePath, pathErr))
            {
                setJobState(
                    job,
                    DownloadState::Failed,
                    "Unsafe rootRelativePath: " + pathErr);
                return;
            }

            const std::string cleanTargetStr = stripTrailingSlashes(trimAscii(req.targetPackageDir));
            if (cleanTargetStr.empty())
            {
                setJobState(job, DownloadState::Failed, "targetPackageDir must not be empty");
                return;
            }

            const fs::path targetDir = utf8ToPath(cleanTargetStr);
            const fs::path parentDir = targetDir.parent_path();
            if (parentDir.empty())
            {
                setJobState(job, DownloadState::Failed, "targetPackageDir has no parent directory");
                return;
            }

            {
                std::error_code mkEc;
                fs::create_directories(parentDir, mkEc);
                if (mkEc)
                {
                    setJobState(
                        job,
                        DownloadState::Failed,
                        "Failed to create package parent directory: " + mkEc.message());
                    return;
                }
            }

            std::string diskErr;
            if (!checkFreeSpaceDouble(parentDir, req.expectedBytes, diskErr))
            {
                setJobState(job, DownloadState::Failed, diskErr);
                return;
            }

            const std::string repo = req.repo.empty() ? "nvidia/simready-assets" : req.repo;
            const std::string revision = req.revision.empty() ? "main" : req.revision;

            ScopedWinHttpHandle hSession(WinHttpOpen(
                L"RayTrophiStudio-AssetDownloads/1.0",
                WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                WINHTTP_NO_PROXY_NAME,
                WINHTTP_NO_PROXY_BYPASS,
                0));
            if (hSession.handle == nullptr)
            {
                setJobState(
                    job,
                    DownloadState::Failed,
                    formatWin32Error("WinHttpOpen failed", GetLastError()));
                return;
            }

            WinHttpSetTimeouts(hSession.handle, 15000, 15000, 30000, 60000);

            setJobState(job, DownloadState::Listing);

            std::vector<ListedFile> files;
            std::uint64_t totalListedBytes = 0;

            const std::string encodedRepo = percentEncodePathKeepingSlashes(repo);
            const std::string encodedRevision = percentEncodePathKeepingSlashes(revision);
            const std::string encodedAssetId = percentEncodePathKeepingSlashes(req.assetId);

            std::string nextListUrl =
                "https://huggingface.co/api/datasets/" + encodedRepo +
                "/tree/" + encodedRevision + "/" + encodedAssetId +
                "?recursive=true&limit=1000";

            const std::string expectedPrefix = req.assetId + "/";

            while (!nextListUrl.empty())
            {
                if (isCancelled(*job))
                {
                    setJobState(job, DownloadState::Cancelled, "Download cancelled");
                    return;
                }

                ParsedHttpsUrl currentParsed;
                std::string urlErr;
                if (!parseHttpsUrl(nextListUrl, currentParsed, urlErr))
                {
                    setJobState(job, DownloadState::Failed, urlErr);
                    return;
                }

                std::string jsonBody;
                std::vector<std::string> linkHeaders;
                std::string httpErr;
                if (!performHttpsGet(
                        hSession.handle,
                        *job,
                        nextListUrl,
                        &jsonBody,
                        nullptr,
                        &linkHeaders,
                        nullptr,
                        httpErr))
                {
                    setJobState(
                        job,
                        isCancelled(*job) ? DownloadState::Cancelled : DownloadState::Failed,
                        httpErr);
                    return;
                }

                nlohmann::json parsedJson;
                try
                {
                    parsedJson = nlohmann::json::parse(jsonBody);
                }
                catch (const std::exception& e)
                {
                    setJobState(
                        job,
                        DownloadState::Failed,
                        std::string("Failed to parse HuggingFace tree JSON: ") + e.what());
                    return;
                }

                if (!parsedJson.is_array())
                {
                    setJobState(job, DownloadState::Failed, "Expected JSON array from tree API");
                    return;
                }

                for (const nlohmann::json& item : parsedJson)
                {
                    if (!item.is_object())
                    {
                        continue;
                    }
                    const std::string typeStr = item.value("type", "");
                    if (typeStr != "file")
                    {
                        continue;
                    }
                    if (!item.contains("path") || !item["path"].is_string())
                    {
                        setJobState(job, DownloadState::Failed, "Tree entry missing string 'path'");
                        return;
                    }

                    const std::string fullPath = item["path"].get<std::string>();
                    std::string safeErr;
                    if (!isSafeRelativePath(fullPath, safeErr))
                    {
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "Unsafe tree path '" + fullPath + "': " + safeErr);
                        return;
                    }

                    if (fullPath.rfind(expectedPrefix, 0) != 0)
                    {
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "Tree entry outside requested assetId: " + fullPath);
                        return;
                    }

                    const std::string relPath = fullPath.substr(expectedPrefix.size());
                    if (!isSafeRelativePath(relPath, safeErr))
                    {
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "Unsafe package relative path '" + relPath + "': " + safeErr);
                        return;
                    }

                    if (containsDisallowedPackageSegment(relPath))
                    {
                        continue;
                    }

                    std::uint64_t fileSize = 0;
                    bool hasSize = false;
                    if (item.contains("size") && item["size"].is_number_unsigned())
                    {
                        fileSize = item["size"].get<std::uint64_t>();
                        hasSize = true;
                    }
                    else if (item.contains("size") && item["size"].is_number_integer())
                    {
                        const std::int64_t signedSz = item["size"].get<std::int64_t>();
                        if (signedSz >= 0)
                        {
                            fileSize = static_cast<std::uint64_t>(signedSz);
                            hasSize = true;
                        }
                    }

                    std::string expectedSha;
                    if (item.contains("lfs") && item["lfs"].is_object())
                    {
                        const nlohmann::json& lfs = item["lfs"];
                        if (!hasSize && lfs.contains("size") && lfs["size"].is_number_unsigned())
                        {
                            fileSize = lfs["size"].get<std::uint64_t>();
                            hasSize = true;
                        }
                        if (lfs.contains("oid") && lfs["oid"].is_string())
                        {
                            const std::string oidRaw = lfs["oid"].get<std::string>();
                            if (!isValidSha256Hex(oidRaw, expectedSha))
                            {
                                setJobState(
                                    job,
                                    DownloadState::Failed,
                                    "Malformed lfs.oid for " + relPath);
                                return;
                            }
                        }
                    }

                    if (!hasSize)
                    {
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "Missing file size for " + relPath);
                        return;
                    }

                    ListedFile f;
                    f.relPath = relPath;
                    f.size = fileSize;
                    f.expectedSha256 = std::move(expectedSha);
                    totalListedBytes += fileSize;
                    files.push_back(std::move(f));
                }

                std::string linkErr;
                nextListUrl = parseNextLinkUrl(linkHeaders, currentParsed, linkErr);
                if (!linkErr.empty())
                {
                    setJobState(job, DownloadState::Failed, linkErr);
                    return;
                }
            }

            if (files.empty())
            {
                setJobState(job, DownloadState::Failed, "No downloadable files found for package");
                return;
            }

            if (!checkFreeSpaceDouble(parentDir, totalListedBytes, diskErr))
            {
                setJobState(job, DownloadState::Failed, diskErr);
                return;
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                job->info.filesTotal = static_cast<std::uint32_t>(files.size());
                job->info.bytesTotal = totalListedBytes;
                job->info.filesDone = 0;
                job->info.bytesDone = 0;
            }

            const std::string stagingName =
                ".tmp_" + sanitizeFilenameToken(req.assetId) + "_" + makeRandomNonceHex();
            const fs::path stagingDir = parentDir / utf8ToPath(stagingName);

            auto cleanupStaging = [&stagingDir]()
            {
                std::error_code rmEc;
                fs::remove_all(stagingDir, rmEc);
            };

            {
                std::error_code mkEc;
                fs::create_directories(stagingDir, mkEc);
                if (mkEc)
                {
                    setJobState(
                        job,
                        DownloadState::Failed,
                        "Failed to create staging directory: " + mkEc.message());
                    return;
                }
            }

            // Pre-create all parent directories before spawning concurrent workers.
            {
                std::unordered_set<std::string> createdDirs;
                for (const ListedFile& f : files)
                {
                    const fs::path relParent = utf8ToPath(f.relPath).parent_path();
                    if (!relParent.empty())
                    {
                        const std::string key = pathToUtf8(relParent);
                        if (createdDirs.insert(key).second)
                        {
                            std::error_code mkEc;
                            fs::create_directories(stagingDir / relParent, mkEc);
                            if (mkEc)
                            {
                                cleanupStaging();
                                setJobState(
                                    job,
                                    DownloadState::Failed,
                                    "Failed to create staging subdirectory: " + mkEc.message());
                                return;
                            }
                        }
                    }
                }
            }

            setJobState(job, DownloadState::Downloading);

            std::atomic<std::size_t> nextIndex{0};
            std::atomic<bool> anyFailed{false};
            std::atomic<std::uint64_t> sharedBytesDone{0};
            std::atomic<std::uint32_t> sharedFilesDone{0};
            std::mutex errMutex;
            std::string firstError;

            const std::size_t workerCount =
                std::min<std::size_t>(kMaxConcurrentFileDownloads, files.size());
            std::vector<std::thread> downloadWorkers;
            downloadWorkers.reserve(workerCount);

            for (std::size_t w = 0; w < workerCount; ++w)
            {
                downloadWorkers.emplace_back([&]()
                {
                    for (;;)
                    {
                        if (isCancelled(*job) || anyFailed.load())
                        {
                            return;
                        }
                        const std::size_t idx = nextIndex.fetch_add(1);
                        if (idx >= files.size())
                        {
                            return;
                        }

                        const ListedFile& file = files[idx];
                        const std::string encodedRel = percentEncodePathKeepingSlashes(file.relPath);
                        const std::string fileUrl =
                            "https://huggingface.co/datasets/" + encodedRepo +
                            "/resolve/" + encodedRevision + "/" + encodedAssetId +
                            "/" + encodedRel;
                        const fs::path destPath = stagingDir / utf8ToPath(file.relPath);

                        std::string fileErr;
                        if (!performHttpsGet(
                                hSession.handle,
                                *job,
                                fileUrl,
                                nullptr,
                                &destPath,
                                nullptr,
                                &sharedBytesDone,
                                fileErr))
                        {
                            anyFailed.store(true);
                            std::lock_guard<std::mutex> eLock(errMutex);
                            if (firstError.empty())
                            {
                                firstError = std::move(fileErr);
                            }
                            return;
                        }

                        const std::uint32_t doneFiles = sharedFilesDone.fetch_add(1) + 1;
                        std::lock_guard<std::mutex> lock(mutex);
                        job->info.filesDone = doneFiles;
                    }
                });
            }

            for (std::thread& t : downloadWorkers)
            {
                if (t.joinable())
                {
                    t.join();
                }
            }

            if (isCancelled(*job))
            {
                cleanupStaging();
                setJobState(job, DownloadState::Cancelled, "Download cancelled");
                return;
            }

            if (anyFailed.load())
            {
                cleanupStaging();
                setJobState(
                    job,
                    DownloadState::Failed,
                    firstError.empty() ? "One or more files failed to download" : firstError);
                return;
            }

            setJobState(job, DownloadState::Verifying);

            for (const ListedFile& file : files)
            {
                if (isCancelled(*job))
                {
                    cleanupStaging();
                    setJobState(job, DownloadState::Cancelled, "Download cancelled");
                    return;
                }

                const fs::path stagedFile = stagingDir / utf8ToPath(file.relPath);
                std::error_code szEc;
                if (!fs::is_regular_file(stagedFile, szEc))
                {
                    cleanupStaging();
                    setJobState(
                        job,
                        DownloadState::Failed,
                        "Missing downloaded file: " + file.relPath);
                    return;
                }

                const std::uint64_t actualSize = fs::file_size(stagedFile, szEc);
                if (szEc || actualSize != file.size)
                {
                    cleanupStaging();
                    std::ostringstream oss;
                    oss << "Size mismatch for " << file.relPath << ": expected "
                        << file.size << " bytes, got " << actualSize;
                    setJobState(job, DownloadState::Failed, oss.str());
                    return;
                }

                if (!file.expectedSha256.empty())
                {
                    std::string actualSha;
                    std::string shaErr;
                    if (!sha256FileHex(pathToUtf8(stagedFile), actualSha, shaErr))
                    {
                        cleanupStaging();
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "SHA-256 verification failed for " + file.relPath + ": " + shaErr);
                        return;
                    }
                    if (actualSha != file.expectedSha256)
                    {
                        cleanupStaging();
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "SHA-256 mismatch for " + file.relPath +
                            ": expected " + file.expectedSha256 + ", got " + actualSha);
                        return;
                    }
                }
            }

            if (!req.rootRelativePath.empty())
            {
                const fs::path expectedRoot = stagingDir / utf8ToPath(req.rootRelativePath);
                std::error_code rootEc;
                if (!fs::is_regular_file(expectedRoot, rootEc))
                {
                    cleanupStaging();
                    setJobState(
                        job,
                        DownloadState::Failed,
                        "Expected root file missing from package: " + req.rootRelativePath);
                    return;
                }
            }

            if (isCancelled(*job))
            {
                cleanupStaging();
                setJobState(job, DownloadState::Cancelled, "Download cancelled");
                return;
            }

            // Atomically commit staging directory to targetPackageDir.
            fs::path backupDir;
            bool movedExisting = false;
            {
                std::error_code existsEc;
                if (fs::exists(targetDir, existsEc))
                {
                    backupDir = parentDir / utf8ToPath(
                        ".tmp_backup_" + sanitizeFilenameToken(req.assetId) + "_" +
                        makeRandomNonceHex());
                    std::error_code mvEc;
                    fs::rename(targetDir, backupDir, mvEc);
                    if (mvEc)
                    {
                        cleanupStaging();
                        setJobState(
                            job,
                            DownloadState::Failed,
                            "Failed to replace existing package directory: " + mvEc.message());
                        return;
                    }
                    movedExisting = true;
                }
            }

            {
                std::error_code renameEc;
                fs::rename(stagingDir, targetDir, renameEc);
                if (renameEc)
                {
                    if (movedExisting)
                    {
                        std::error_code restoreEc;
                        fs::rename(backupDir, targetDir, restoreEc);
                    }
                    cleanupStaging();
                    setJobState(
                        job,
                        DownloadState::Failed,
                        "Failed to finalize package directory: " + renameEc.message());
                    return;
                }
            }

            if (movedExisting)
            {
                std::error_code rmOldEc;
                fs::remove_all(backupDir, rmOldEc);
            }

            const fs::path resolvedRoot = req.rootRelativePath.empty()
                ? targetDir
                : (targetDir / utf8ToPath(req.rootRelativePath));
            {
                std::lock_guard<std::mutex> lock(mutex);
                job->info.localRootPath = pathToUtf8(resolvedRoot);
                job->info.state = DownloadState::Completed;
                job->info.error.clear();
            }
#endif
        }

        void workerLoop()
        {
            for (;;)
            {
                std::shared_ptr<JobEntry> nextJob;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [this]()
                    {
                        return shuttingDown.load() || !queue.empty();
                    });

                    if (shuttingDown.load() && queue.empty())
                    {
                        return;
                    }

                    while (!queue.empty())
                    {
                        const std::string id = std::move(queue.front());
                        queue.pop_front();
                        auto it = jobsById.find(id);
                        if (it != jobsById.end())
                        {
                            if (it->second->cancelRequested.load() || shuttingDown.load())
                            {
                                it->second->info.state = DownloadState::Cancelled;
                                if (it->second->info.error.empty())
                                {
                                    it->second->info.error = "Download cancelled";
                                }
                                continue;
                            }
                            nextJob = it->second;
                            activeJob = nextJob;
                            break;
                        }
                    }
                }

                if (nextJob)
                {
                    processJob(nextJob);
                    std::lock_guard<std::mutex> lock(mutex);
                    activeJob.reset();
                }

                if (shuttingDown.load())
                {
                    return;
                }
            }
        }
    };

    AssetDownloadManager::AssetDownloadManager()
        : m_impl(std::make_unique<Impl>())
    {
    }

    AssetDownloadManager::~AssetDownloadManager()
    {
        shutdown();
    }

    std::string AssetDownloadManager::enqueue(const DownloadRequest& req)
    {
        auto entry = std::make_shared<Impl::JobEntry>();
        const std::uint64_t num = m_impl->nextJobNumber.fetch_add(1);
        const std::string jobId = "dl_" + std::to_string(num);

        entry->req = req;
        if (entry->req.repo.empty())
        {
            entry->req.repo = "nvidia/simready-assets";
        }
        entry->info.jobId = jobId;
        entry->info.source = req.source;
        entry->info.assetId = req.assetId;
        entry->info.state = DownloadState::Queued;
        entry->info.bytesTotal = req.expectedBytes;

        {
            std::lock_guard<std::mutex> lock(m_impl->mutex);
            if (m_impl->shuttingDown.load())
            {
                entry->cancelRequested.store(true);
                entry->info.state = DownloadState::Cancelled;
                entry->info.error = "Download manager is shutting down";
                m_impl->jobOrder.push_back(jobId);
                m_impl->jobsById.emplace(jobId, entry);
                return jobId;
            }
            m_impl->jobOrder.push_back(jobId);
            m_impl->jobsById.emplace(jobId, entry);
            m_impl->queue.push_back(jobId);
        }

        m_impl->cv.notify_one();
        return jobId;
    }

    bool AssetDownloadManager::cancel(const std::string& jobId)
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        auto it = m_impl->jobsById.find(jobId);
        if (it == m_impl->jobsById.end())
        {
            return false;
        }

        const std::shared_ptr<Impl::JobEntry>& job = it->second;
        if (Impl::isTerminalState(job->info.state))
        {
            return false;
        }

        job->cancelRequested.store(true);
        if (job->info.state == DownloadState::Queued)
        {
            job->info.state = DownloadState::Cancelled;
            job->info.error = "Download cancelled";
        }
        return true;
    }

    std::vector<DownloadJobInfo> AssetDownloadManager::jobs() const
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        std::vector<DownloadJobInfo> out;
        out.reserve(m_impl->jobOrder.size());
        for (const std::string& id : m_impl->jobOrder)
        {
            auto it = m_impl->jobsById.find(id);
            if (it != m_impl->jobsById.end())
            {
                out.push_back(it->second->info);
            }
        }
        return out;
    }

    std::optional<DownloadJobInfo> AssetDownloadManager::getJob(const std::string& jobId) const
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        auto it = m_impl->jobsById.find(jobId);
        if (it == m_impl->jobsById.end())
        {
            return std::nullopt;
        }
        return it->second->info;
    }

    void AssetDownloadManager::setJobAddedObjects(
        const std::string& jobId,
        const std::vector<std::string>& objects)
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        auto it = m_impl->jobsById.find(jobId);
        if (it != m_impl->jobsById.end())
        {
            it->second->info.addedObjects = objects;
        }
    }

    void AssetDownloadManager::shutdown()
    {
        if (m_impl)
        {
            m_impl->shutdown();
        }
    }
}
