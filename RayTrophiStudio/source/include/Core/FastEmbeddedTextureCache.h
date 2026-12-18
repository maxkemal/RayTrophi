#pragma once

#include <cstddef>
#include <memory>
#include <string>

class Texture;
enum class TextureType;

namespace RayTrophi::Core {

// Non-owning view into a memory-mapped or slurped .rtp.bin embedded texture blob.
// Valid strictly during ProjectManager::openProject() until clearEmbeddedTextureViews().
struct EmbeddedTextureView {
    const char* data = nullptr;
    size_t size = 0;
    TextureType type{};
};

void clearEmbeddedTextureViews();

void registerEmbeddedTextureView(const std::string& name,
                                 const char* data,
                                 size_t size,
                                 TextureType type);

// Copies out the view metadata under a shared lock so concurrent worker threads
// can safely resolve embedded blobs without contending.
bool findEmbeddedTextureView(const std::string& name, EmbeddedTextureView& out_view);

size_t embeddedTextureViewCount();

// Fast zero-copy memory decoder: decodes directly from (data, size) using stb_image
// (with SDL_image fallback), copies RGBA8 via memcpy, and uses channel-aware early-out
// scanning for alpha and grayscale detection.
std::shared_ptr<Texture> decodeTextureFromMemoryFast(const char* data,
                                                     size_t size,
                                                     TextureType type,
                                                     const std::string& texture_name);

} // namespace RayTrophi::Core
