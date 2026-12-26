#include "Core/FastEmbeddedTextureCache.h"
#if defined(_WIN32) && defined(RT_PLAYER)
#include "PlayerTextureBin.h"
#endif

#include "Texture.h"

#include <climits>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace RayTrophi::Core {

namespace {

std::shared_mutex& viewMutex() {
    static std::shared_mutex mtx;
    return mtx;
}

std::unordered_map<std::string, EmbeddedTextureView>& viewMap() {
    static std::unordered_map<std::string, EmbeddedTextureView> map;
    return map;
}

void detectAlphaAndGrayscale(const CompactVec4* pixels,
                             size_t pixel_count,
                             int source_channels,
                             bool& out_has_alpha,
                             bool& out_is_grayscale) {
    if (source_channels == 1) {
        out_has_alpha = false;
        out_is_grayscale = true;
        return;
    }

    if (source_channels == 3) {
        out_has_alpha = false;
        bool is_gray = true;
        for (size_t i = 0; i < pixel_count; ++i) {
            const CompactVec4& p = pixels[i];
            if (p.r != p.g || p.r != p.b) {
                is_gray = false;
                break;
            }
        }
        out_is_grayscale = is_gray;
        return;
    }

    bool has_alpha = false;
    bool is_gray = true;
    for (size_t i = 0; i < pixel_count; ++i) {
        const CompactVec4& p = pixels[i];
        if (p.a != 255) {
            has_alpha = true;
        }
        if (is_gray && (p.r != p.g || p.r != p.b)) {
            is_gray = false;
        }
        if (has_alpha && !is_gray) {
            break;
        }
    }
    out_has_alpha = has_alpha;
    out_is_grayscale = is_gray;
}

} // namespace

void clearEmbeddedTextureViews() {
    std::unique_lock<std::shared_mutex> lock(viewMutex());
    viewMap().clear();
}

void registerEmbeddedTextureView(const std::string& name,
                                 const char* data,
                                 size_t size,
                                 TextureType type) {
    if (name.empty() || data == nullptr || size == 0) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(viewMutex());
    viewMap()[name] = EmbeddedTextureView{data, size, type};
}

bool findEmbeddedTextureView(const std::string& name, EmbeddedTextureView& out_view) {
    std::shared_lock<std::shared_mutex> lock(viewMutex());
    const auto& map = viewMap();
    auto it = map.find(name);
    if (it == map.end()) {
        return false;
    }
    out_view = it->second;
    return true;
}

size_t embeddedTextureViewCount() {
    std::shared_lock<std::shared_mutex> lock(viewMutex());
    return viewMap().size();
}

std::shared_ptr<Texture> decodeTextureFromMemoryFast(const char* data,
                                                     size_t size,
                                                     TextureType type,
                                                     const std::string& texture_name) {
    if (data == nullptr || size == 0 || size > static_cast<size_t>(INT_MAX)) {
        return nullptr;
    }

    static_assert(sizeof(CompactVec4) == 4, "CompactVec4 must be packed RGBA8");
#if defined(_WIN32) && defined(RT_PLAYER)
    if (PlayerTextureBin::matches(data, size)) {
        return PlayerTextureBin::decode(data, size, type, texture_name);
    }
#endif

    int w = 0;
    int h = 0;
    int channels = 0;
    stbi_uc* decoded = stbi_load_from_memory(
        reinterpret_cast<const stbi_uc*>(data),
        static_cast<int>(size),
        &w,
        &h,
        &channels,
        4);

    if (decoded != nullptr && w > 0 && h > 0) {
        auto tex = std::make_shared<Texture>(texture_name, w, h, type);
        const size_t pixel_count = static_cast<size_t>(w) * static_cast<size_t>(h);
        std::memcpy(tex->pixels.data(), decoded, pixel_count * sizeof(CompactVec4));
        stbi_image_free(decoded);

        bool has_alpha = false;
        bool is_gray = true;
        detectAlphaAndGrayscale(
            tex->pixels.data(),
            pixel_count,
            channels,
            has_alpha,
            is_gray);
        tex->has_alpha = has_alpha;
        tex->is_gray_scale = is_gray;
        tex->source_content_id = AssetContent::pixels(*tex);
        tex->m_is_loaded = true;
        return tex;
    }

    if (decoded != nullptr) {
        stbi_image_free(decoded);
    }

    // Fallback for formats not decoded by stb_image in this build.
    SDL_RWops* rw = SDL_RWFromConstMem(data, static_cast<int>(size));
    if (!rw) {
        return nullptr;
    }

    SDL_Surface* surface = IMG_Load_RW(rw, 1);
    if (!surface) {
        return nullptr;
    }

    SDL_Surface* converted = SDL_ConvertSurfaceFormat(surface, SDL_PIXELFORMAT_RGBA32, 0);
    SDL_FreeSurface(surface);
    if (!converted) {
        return nullptr;
    }

    if (SDL_LockSurface(converted) != 0) {
        SDL_FreeSurface(converted);
        return nullptr;
    }

    if (converted->format->BytesPerPixel != 4 || converted->w <= 0 || converted->h <= 0) {
        SDL_UnlockSurface(converted);
        SDL_FreeSurface(converted);
        return nullptr;
    }

    const int cw = converted->w;
    const int ch = converted->h;
    auto tex = std::make_shared<Texture>(texture_name, cw, ch, type);
    const uint8_t* src_bytes = static_cast<const uint8_t*>(converted->pixels);
    const int pitch = converted->pitch;
    const size_t row_bytes = static_cast<size_t>(cw) * sizeof(CompactVec4);

    if (pitch == static_cast<int>(row_bytes)) {
        std::memcpy(tex->pixels.data(), src_bytes, static_cast<size_t>(ch) * row_bytes);
    } else {
        for (int y = 0; y < ch; ++y) {
            std::memcpy(
                tex->pixels.data() + static_cast<size_t>(y) * static_cast<size_t>(cw),
                src_bytes + static_cast<size_t>(y) * static_cast<size_t>(pitch),
                row_bytes);
        }
    }

    SDL_UnlockSurface(converted);
    SDL_FreeSurface(converted);

    bool has_alpha = false;
    bool is_gray = true;
    detectAlphaAndGrayscale(
        tex->pixels.data(),
        static_cast<size_t>(cw) * static_cast<size_t>(ch),
        4,
        has_alpha,
        is_gray);
    tex->has_alpha = has_alpha;
    tex->is_gray_scale = is_gray;
    tex->source_content_id = AssetContent::pixels(*tex);
    tex->m_is_loaded = true;
    return tex;
}

} // namespace RayTrophi::Core
