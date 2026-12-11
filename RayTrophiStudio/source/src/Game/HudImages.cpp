#include "Game/HudImages.h"

#include "Core/RuntimeProjectHost.h"
#include "ProjectManager.h"
#include "stb_image.h"

#include <SDL.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
#include "Viewport/PlayerSwapchainPresenter.h"
#define HUD_IMAGES_PLAYER_PRESENTER 1
#else
extern SDL_Renderer *renderer;
#endif

namespace Game {
namespace {

constexpr std::size_t kMaxImages = 96;
constexpr std::uintmax_t kMaxFileBytes = 16u * 1024u * 1024u;
constexpr int kMaxSide = 4096;
constexpr double kRetrySeconds = 1.0;

struct Entry {
    ImTextureRef ref;
#ifdef HUD_IMAGES_PLAYER_PRESENTER
    ImTextureData *texture = nullptr;
#else
    SDL_Texture *texture = nullptr;
#endif
    int width = 0;
    int height = 0;
    bool failed = false;
    std::string problem; // "" when loaded
    std::filesystem::file_time_type stamp{};
    std::filesystem::path file;
    double checked_s = 0.0;
};

std::mutex g_mutex;
std::unordered_map<std::string, Entry> g_cache;
#ifndef HUD_IMAGES_PLAYER_PRESENTER
struct Retired {
    SDL_Texture *texture;
    int frame;
};
std::vector<Retired> g_retired;
#endif

double nowSeconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void destroyTexture(Entry &entry) {
    if (entry.texture) {
#ifdef HUD_IMAGES_PLAYER_PRESENTER
        // The presenter retains the data until ImGui retired every draw command using it.
        AppRuntime::PlayerSwapchainPresenter::instance().destroyUiTexture(entry.texture);
#else
        // Draw commands already recorded this frame may still reference the texture, so it
        // is destroyed a few frames later (see purgeRetired).
        g_retired.push_back({entry.texture, ImGui::GetCurrentContext() ? ImGui::GetFrameCount() : 0});
#endif
        entry.texture = nullptr;
    }
    entry.ref = ImTextureRef();
}

std::string projectKey() {
    return ProjectManager::getInstance().getCurrentFilePath();
}

// Candidate files in priority order: project folder, then the working directory.
std::vector<std::filesystem::path> candidates(const std::string &path) {
    std::vector<std::filesystem::path> list;
    const std::string project = projectKey();
    const std::filesystem::path relative = AppRuntime::projectPathFromUtf8(path);
    if (!project.empty()) {
        const auto parent = AppRuntime::projectPathFromUtf8(project).parent_path();
        if (!parent.empty()) {
            list.push_back(parent / relative);
        }
    }
    list.push_back(relative);
    return list;
}

std::filesystem::path firstExisting(const std::string &path) {
    for (const auto &candidate : candidates(path)) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec)) {
            return candidate;
        }
    }
    return {};
}

void purgeRetired(bool all) {
#ifndef HUD_IMAGES_PLAYER_PRESENTER
    const int frame = ImGui::GetCurrentContext() ? ImGui::GetFrameCount() : 0;
    for (auto it = g_retired.begin(); it != g_retired.end();) {
        if (all || frame - it->frame >= 3) {
            SDL_DestroyTexture(it->texture);
            it = g_retired.erase(it);
        } else {
            ++it;
        }
    }
#else
    (void)all;
#endif
}

bool upload(Entry &entry, const unsigned char *rgba, int width, int height) {
#ifdef HUD_IMAGES_PLAYER_PRESENTER
    auto &presenter = AppRuntime::PlayerSwapchainPresenter::instance();
    entry.texture = presenter.createUiTexture(width, height);
    if (!entry.texture) {
        return false;
    }
    presenter.updateUiTexture(*entry.texture, rgba, width, height, width * 4);
    entry.ref = entry.texture->GetTexRef();
    return true;
#else
    if (!renderer) {
        return false;
    }
    entry.texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32,
                                      SDL_TEXTUREACCESS_STATIC, width, height);
    if (!entry.texture) {
        return false;
    }
    SDL_UpdateTexture(entry.texture, nullptr, rgba, width * 4);
    SDL_SetTextureBlendMode(entry.texture, SDL_BLENDMODE_BLEND);
    SDL_SetTextureScaleMode(entry.texture, SDL_ScaleModeLinear);
    entry.ref = ImTextureRef(static_cast<ImTextureID>(reinterpret_cast<intptr_t>(entry.texture)));
    return true;
#endif
}

// Decodes and uploads; sets entry.problem on failure. Texture creation stays on the UI thread.
void load(Entry &entry, const std::string &path) {
    entry = Entry{};
    entry.failed = true;
    entry.checked_s = nowSeconds();
    entry.file = firstExisting(path);
    std::vector<unsigned char> bytes;
    if (!entry.file.empty()) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(entry.file, ec);
        if (ec || size == 0 || size > kMaxFileBytes) {
            entry.problem = "decode_failed";
            return;
        }
        std::ifstream stream(entry.file, std::ios::binary);
        bytes.resize(static_cast<std::size_t>(size));
        if (!stream.read(reinterpret_cast<char *>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()))) {
            entry.problem = "decode_failed";
            return;
        }
        entry.stamp = std::filesystem::last_write_time(entry.file, ec);
    } else {
        // Packaged Android builds keep assets inside the APK, which only SDL_RWops can open.
        SDL_RWops *rw = SDL_RWFromFile(path.c_str(), "rb");
        if (!rw) {
            entry.problem = "not_found";
            return;
        }
        const Sint64 size = SDL_RWsize(rw);
        if (size > 0 && static_cast<std::uintmax_t>(size) <= kMaxFileBytes) {
            bytes.resize(static_cast<std::size_t>(size));
            if (SDL_RWread(rw, bytes.data(), 1, bytes.size()) != bytes.size()) {
                bytes.clear();
            }
        }
        SDL_RWclose(rw);
        if (bytes.empty()) {
            entry.problem = "decode_failed";
            return;
        }
    }
    int width = 0;
    int height = 0;
    int channels = 0;
    if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height,
                               &channels) ||
        width <= 0 || height <= 0 || width > kMaxSide || height > kMaxSide) {
        entry.problem = "decode_failed";
        return;
    }
    unsigned char *pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()),
                                                  &width, &height, &channels, 4);
    if (!pixels) {
        entry.problem = "decode_failed";
        return;
    }
    const bool uploaded = upload(entry, pixels, width, height);
    stbi_image_free(pixels);
    if (!uploaded) {
        entry.problem = "decode_failed";
        return;
    }
    entry.width = width;
    entry.height = height;
    entry.failed = false;
    entry.problem.clear();
}

bool changedOnDisk(const Entry &entry, const std::string &path) {
    const auto file = firstExisting(path);
    if (file != entry.file) {
        return true; // appeared, vanished or moved to another candidate
    }
    if (file.empty()) {
        return false;
    }
    std::error_code ec;
    const auto stamp = std::filesystem::last_write_time(file, ec);
    return !ec && stamp != entry.stamp;
}

} // namespace

bool hudImagePathValid(const std::string &path) {
    if (path.empty() || path.size() > 260 || path.front() == '/' || path.front() == '\\' ||
        path.find(':') != std::string::npos) {
        return false;
    }
    std::size_t start = 0;
    while (start <= path.size()) {
        const std::size_t end = path.find_first_of("/\\", start);
        const std::string segment =
            path.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (segment == "..") {
            return false;
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    const std::size_t dot = path.rfind('.');
    if (dot == std::string::npos) {
        return false;
    }
    std::string ext = path.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "tga" || ext == "bmp";
}

bool hudImageAcquire(const std::string &path, ImTextureRef &ref, int &width, int &height) {
    if (!hudImagePathValid(path)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    purgeRetired(false);
    const std::string key = projectKey() + "|" + path;
    auto found = g_cache.find(key);
    const double now = nowSeconds();
    if (found == g_cache.end()) {
        if (g_cache.size() >= kMaxImages) {
            return false;
        }
        found = g_cache.emplace(key, Entry{}).first;
        load(found->second, path);
    } else if (now - found->second.checked_s >= kRetrySeconds) {
        // Throttled disk check: a replaced PNG reloads, a missing one appears when copied in.
        found->second.checked_s = now;
        if (changedOnDisk(found->second, path)) {
            destroyTexture(found->second);
            load(found->second, path);
        }
    }
    const Entry &entry = found->second;
    if (entry.failed) {
        return false;
    }
    ref = entry.ref;
    width = entry.width;
    height = entry.height;
    return true;
}

std::string hudImageProblem(const std::string &path) {
    if (!hudImagePathValid(path)) {
        return "invalid_path";
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto found = g_cache.find(projectKey() + "|" + path);
    if (found != g_cache.end() && !found->second.failed) {
        return std::string();
    }
    if (found != g_cache.end() && found->second.problem == "decode_failed") {
        return found->second.problem;
    }
    // Not decoded yet, or last seen missing: report what the disk says right now.
    return firstExisting(path).empty() ? "not_found" : std::string();
}

void hudImagesRelease() {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (auto &entry : g_cache) {
        destroyTexture(entry.second);
    }
    g_cache.clear();
    purgeRetired(true);
}

} // namespace Game
