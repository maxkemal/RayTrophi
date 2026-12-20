#include "Prefab/PrefabRegistry.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace Blueprint {
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

constexpr std::size_t kMaxDocumentBytes = 1024u * 1024u;
constexpr std::size_t kMaxJsonDepth = 64u;
constexpr std::string_view kPrefabSuffix = ".rtprefab.json";

[[noreturn]] void invalidLibrary(const std::string& message) {
    throw std::invalid_argument("Invalid prefab library: " + message);
}

bool validLibraryId(const std::string& id) {
    if (id.empty() || id.size() > 64u || id[0] < 'a' || id[0] > 'z') {
        return false;
    }
    for (std::size_t index = 1; index < id.size(); ++index) {
        const char character = id[index];
        if (!((character >= 'a' && character <= 'z') ||
              (character >= '0' && character <= '9') || character == '_')) {
            return false;
        }
    }
    return true;
}

fs::path canonicalRoot(const fs::path& root) {
    std::error_code error;
    if (!fs::exists(root, error)) {
        if (error) {
            invalidLibrary("cannot inspect root");
        }
        return {};
    }
    const fs::path resolved = fs::canonical(root, error);
    if (error || !fs::is_directory(resolved, error)) {
        invalidLibrary("root is not a directory");
    }
    return resolved;
}

fs::path resolveLibraryFile(const fs::path& root, const fs::path& candidate) {
    std::error_code error;
    if (!fs::is_regular_file(fs::symlink_status(candidate, error)) || error) {
        return {};
    }
    const auto resolved = fs::canonical(candidate, error);
    if (error || resolved.parent_path() != root ||
        resolved.filename() != candidate.filename()) {
        return {};
    }
    return resolved;
}

std::string prefabIdFromFilename(const fs::path& candidate) {
    const auto name = candidate.filename().native();
    if (std::any_of(name.begin(), name.end(), [](auto codeUnit) {
        return static_cast<unsigned int>(codeUnit) > 127u;
    })) {
        return {};
    }
    std::string filename;
    filename.reserve(name.size());
    for (const auto codeUnit : name) {
        filename.push_back(static_cast<char>(codeUnit));
    }
    if (filename.size() <= kPrefabSuffix.size() || !filename.ends_with(kPrefabSuffix)) {
        return {};
    }

    const auto id = filename.substr(0, filename.size() - kPrefabSuffix.size());
    return validLibraryId(id) ? id : std::string{};
}

void checkJsonDepth(const std::string& text) {
    std::size_t depth = 0;
    bool inString = false;
    bool escaped = false;
    for (const char character : text) {
        if (inString) {
            if (escaped) {
                escaped = false;
            } else if (character == '\\') {
                escaped = true;
            } else if (character == '"') {
                inString = false;
            }
            continue;
        }
        if (character == '"') {
            inString = true;
        } else if (character == '{' || character == '[') {
            if (++depth > kMaxJsonDepth) {
                invalidLibrary("JSON nesting exceeds 64 levels");
            }
        } else if (character == '}' || character == ']') {
            if (depth == 0u) {
                invalidLibrary("malformed JSON nesting");
            }
            --depth;
        }
    }
    if (inString || escaped || depth != 0u) {
        invalidLibrary("malformed JSON nesting");
    }
}

json readPrefab(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        invalidLibrary("cannot open prefab file");
    }
    std::vector<char> bytes(kMaxDocumentBytes + 1u);
    stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (stream.bad() || (stream.fail() && !stream.eof())) {
        invalidLibrary("cannot read prefab file");
    }
    const std::streamsize count = stream.gcount();
    if (count < 0 || static_cast<std::size_t>(count) > kMaxDocumentBytes) {
        invalidLibrary("prefab file exceeds 1 MiB");
    }
    const std::string text(bytes.data(), static_cast<std::size_t>(count));
    checkJsonDepth(text);
    const json document = json::parse(text, nullptr, false);
    if (document.is_discarded()) {
        invalidLibrary("prefab file contains invalid JSON");
    }
    return document;
}

} // namespace

json loadLibraryPrefab(const std::filesystem::path& root, const std::string& id) {
    if (!validLibraryId(id)) {
        invalidLibrary("prefab id must match [a-z][a-z0-9_]{0,63}");
    }
    const auto resolvedRoot = canonicalRoot(root);
    if (resolvedRoot.empty()) {
        invalidLibrary("unknown prefab id: " + id);
    }
    const auto candidate = resolvedRoot / (id + std::string(kPrefabSuffix));
    const auto path = resolveLibraryFile(resolvedRoot, candidate);
    if (path.empty()) {
        invalidLibrary("unknown or inaccessible prefab id: " + id);
    }
    return readPrefab(path);
}

json listLibraryPrefabIds(const std::filesystem::path& root) {
    const auto resolvedRoot = canonicalRoot(root);
    if (resolvedRoot.empty()) {
        return json::array();
    }
    std::vector<std::string> ids;
    std::error_code error;
    auto entry = fs::directory_iterator(resolvedRoot, error);
    const auto end = fs::directory_iterator{};
    for (; !error && entry != end; entry.increment(error)) {
        const auto& path = entry->path();
        const auto id = prefabIdFromFilename(path);
        if (!id.empty() && !resolveLibraryFile(resolvedRoot, path).empty()) {
            ids.push_back(id);
        }
    }
    if (error) {
        invalidLibrary("cannot enumerate root");
    }
    std::sort(ids.begin(), ids.end());
    return json(ids);
}

} // namespace Blueprint
