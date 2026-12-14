#include "Game/DynamicTextureFrames.h"

#include "Game/DynamicTextureVideo.h"
#include "Core/RuntimeProjectHost.h"
#include "ProjectManager.h"
#include "SDL.h"
#include "SDL_image.h"
#include "stb_image.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>

namespace Game {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Bytes = std::vector<std::uint8_t>;
constexpr std::size_t maxFile = 16u << 20;
constexpr std::size_t maxDecoded = 64u << 20;
constexpr int maxFrames = 128;
constexpr int maxSide = 1024;

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

bool validPath(const Json& value, const char* extension) {
    if (!value.is_string()) {
        return false;
    }
    auto path = value.get<std::string>();
    if (path.empty() || path.size() > 512 || path.front() == '/' || path.front() == '\\' ||
        path.find(':') != std::string::npos || path.find('\0') != std::string::npos) {
        return false;
    }
    std::replace(path.begin(), path.end(), '\\', '/');
    if (("/" + path + "/").find("/../") != std::string::npos) {
        return false;
    }
    auto dot = path.rfind('.');
    if (dot == std::string::npos) {
        return false;
    }
    auto suffix = path.substr(dot);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return suffix == extension;
}

bool readFile(std::string name, Bytes& data, std::string& error) {
    std::replace(name.begin(), name.end(), '\\', '/');
    const auto project = ProjectManager::getInstance().getCurrentFilePath();
    if (project.empty()) {
        return fail(error, "dynamic_texture_media_missing");
    }
    const auto folder = AppRuntime::projectPathFromUtf8(project).parent_path();
    std::error_code ec;
    const auto requested = folder / AppRuntime::projectPathFromUtf8(name);
    const auto path = fs::weakly_canonical(requested, ec);
    if (!ec && fs::is_regular_file(path, ec)) {
        const auto base = fs::canonical(folder.empty() ? fs::path(".") : folder, ec);
        const auto relative = path.lexically_relative(base);
        if (ec || relative.empty() || *relative.begin() == "..") {
            return fail(error, "dynamic_texture_invalid_path");
        }
        const auto size = fs::file_size(path, ec);
        if (ec || !size || size > maxFile) {
            return fail(error, "dynamic_texture_media_budget");
        }
        std::ifstream file(path, std::ios::binary);
        data.resize(static_cast<std::size_t>(size));
        if (file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
            return true;
        }
    }
#ifdef __ANDROID__
    // Packaged assets can also live inside the APK.
    const auto asset = AppRuntime::projectPathToUtf8(requested);
    std::unique_ptr<SDL_RWops, decltype(&SDL_RWclose)> file(SDL_RWFromFile(asset.c_str(), "rb"),
                                                          SDL_RWclose);
    if (file) {
        const auto size = SDL_RWsize(file.get());
        if (size <= 0 || size > static_cast<Sint64>(maxFile)) {
            return fail(error, "dynamic_texture_media_budget");
        }
        data.resize(static_cast<std::size_t>(size));
        if (SDL_RWread(file.get(), data.data(), 1, data.size()) == data.size()) {
            return true;
        }
    }
#endif
    return fail(error, "dynamic_texture_media_missing");
}

bool dimensions(DynamicTextureFrames& out, int w, int h, int count, std::size_t budget,
                std::string& error) {
    if (w < 1 || h < 1 || w > maxSide || h > maxSide || count < 1 || count > maxFrames ||
        (out.width && (w != out.width || h != out.height))) {
        return fail(error, "dynamic_texture_invalid_frames");
    }
    out.width = w;
    out.height = h;
    if (out.frameBytes() * count > budget) {
        return fail(error, "dynamic_texture_media_budget");
    }
    return true;
}

// SDL_image decodes every GIF frame at once. Bound the canvas and the number
// of image descriptors before asking it to allocate composited surfaces.
int gifFrameCount(const Bytes& bytes, int width, int height) {
    if (bytes.size() < 13 || (std::memcmp(bytes.data(), "GIF89a", 6) &&
                              std::memcmp(bytes.data(), "GIF87a", 6))) {
        return 0;
    }
    auto palette = [](int flags) -> std::size_t {
        return flags & 128 ? (6u << (flags & 7)) : 0;
    };
    auto word = [&](std::size_t pos) { return bytes[pos] + 256 * bytes[pos + 1]; };
    int count = 0;
    std::size_t pos = 13 + palette(bytes[10]);
    while (pos < bytes.size()) {
        const int block = bytes[pos++];
        if (block == 0x3b) {
            return count;
        }
        if (block == 0x21) {
            ++pos;
        } else if (block == 0x2c && pos + 9 <= bytes.size()) {
            const int w = word(pos + 4);
            const int h = word(pos + 6);
            if (!w || !h || word(pos) + w > width || word(pos + 2) + h > height ||
                ++count > maxFrames) {
                return 0;
            }
            pos += 9 + palette(bytes[pos + 8]) + 1;
        } else {
            return 0;
        }
        while (pos < bytes.size() && bytes[pos]) {
            pos += 1 + bytes[pos];
        }
        ++pos;
    }
    return 0;
}

bool decodeGif(const Bytes& data, DynamicTextureFrames& out, std::size_t budget,
               std::string& error) {
    if (data.size() < 13) {
        return fail(error, "dynamic_texture_media_decode");
    }
    const int w = data[6] + 256 * data[7];
    const int h = data[8] + 256 * data[9];
    const int count = gifFrameCount(data, w, h);
    if (!dimensions(out, w, h, count, budget, error)) {
        return false;
    }
    auto* stream = SDL_RWFromConstMem(data.data(), static_cast<int>(data.size()));
    if (!stream) {
        return fail(error, "dynamic_texture_media_decode");
    }
    std::unique_ptr<IMG_Animation, decltype(&IMG_FreeAnimation)> animation(
        IMG_LoadAnimationTyped_RW(stream, 1, "GIF"), IMG_FreeAnimation);
    if (!animation || animation->count != count || animation->w != w || animation->h != h) {
        return fail(error, "dynamic_texture_media_decode");
    }
    out.pixels.resize(count * out.frameBytes());
    double end = 0;
    for (int i = 0; i < count; ++i) {
        auto* frame = animation->frames[i];
        if (!frame || frame->w != w || frame->h != h) {
            return fail(error, "dynamic_texture_media_decode");
        }
        std::unique_ptr<SDL_Surface, decltype(&SDL_FreeSurface)> rgba(
            SDL_ConvertSurfaceFormat(frame, SDL_PIXELFORMAT_RGBA32, 0), SDL_FreeSurface);
        if (!rgba) {
            return fail(error, "dynamic_texture_media_decode");
        }
        for (int row = 0; row < h; ++row) {
            const auto* src = static_cast<const std::uint8_t*>(rgba->pixels) + row * rgba->pitch;
            std::memcpy(out.pixels.data() + i * out.frameBytes() + row * w * 4, src, w * 4);
        }
        end += animation->delays && animation->delays[i] > 0 ? animation->delays[i] / 1000.0 : 0.1;
        out.ends.push_back(end);
    }
    return true;
}

bool decodePng(const Bytes& data, int columns, int rows, int total, int fps,
               DynamicTextureFrames& out, std::size_t budget, std::string& error) {
    int width = 0;
    int height = 0;
    int channels = 0;
    const int size = static_cast<int>(data.size());
    if (size < 8 || std::memcmp(data.data(), "\x89PNG\r\n\x1a\n", 8) ||
        !stbi_info_from_memory(data.data(), size, &width, &height, &channels)) {
        return fail(error, "dynamic_texture_media_decode");
    }
    if (width % columns || height % rows) {
        return fail(error, "dynamic_texture_invalid_frames");
    }
    const int w = width / columns;
    const int h = height / rows;
    if (!dimensions(out, w, h, total, budget, error)) {
        return false;
    }
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> raw(
        stbi_load_from_memory(data.data(), size, &width, &height, &channels, 4), stbi_image_free);
    if (!raw || width != columns * w || height != rows * h) {
        return fail(error, "dynamic_texture_media_decode");
    }
    out.pixels.resize(out.frameBytes() * total);
    for (int tile = 0; tile < columns * rows; ++tile) {
        const auto start = out.ends.size() * out.frameBytes();
        for (int row = 0; row < h; ++row) {
            const int offset = ((tile / columns * h + row) * width + tile % columns * w) * 4;
            std::memcpy(out.pixels.data() + start + row * w * 4, raw.get() + offset, w * 4);
        }
        out.ends.push_back(static_cast<double>(out.ends.size() + 1) / fps);
    }
    return true;
}
} // namespace

std::size_t DynamicTextureFrames::frameAt(double seconds, bool loop) const {
    if (loop) {
        seconds = std::fmod(seconds, ends.back());
    }
    const auto next = std::upper_bound(ends.begin(), ends.end(), seconds);
    return next == ends.end() ? ends.size() - 1 : static_cast<std::size_t>(next - ends.begin());
}

bool validateFrameSource(Json& spec, std::string& error) {
    const bool camera = spec.at("type") == "camera";
    const bool video = spec.at("type") == "mp4";
    const bool timed = video || spec.at("type") == "gif";
    const bool sheet = spec.at("type") == "sprite_sheet";
    const bool sequence = spec.at("type") == "png_sequence";
    if (!camera && !timed && !sheet && !sequence) {
        return fail(error, "dynamic_texture_invalid_type");
    }
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        const auto& key = it.key();
        if (key == "id" || key == "material" || key == "type" || key == "intensity") {
            continue;
        }
        const bool mediaField = key == "loop" || (sequence ? key == "paths" : key == "path");
        const bool gridField = sheet && (key == "columns" || key == "rows");
        if (!camera && (mediaField || gridField || (!timed && key == "fps"))) {
            continue;
        }
        error = "dynamic_texture_unknown_field: " + key;
        return false;
    }
    if (camera) {
        return true;
    }
    if (!spec.contains("loop")) {
        spec["loop"] = true;
    }
    if (!spec["loop"].is_boolean()) {
        return fail(error, "dynamic_texture_invalid_loop");
    }
    auto integer = [&](const char* field, int maximum) {
        if (!spec.contains(field) || !spec[field].is_number_integer() ||
            spec[field].get<double>() < 1 || spec[field].get<double>() > maximum) {
            error = std::string("dynamic_texture_invalid_") + field;
            return false;
        }
        return true;
    };
    if (!timed && !integer("fps", 60)) {
        return false;
    }
    if (sheet && (!integer("columns", 64) || !integer("rows", 64))) {
        return false;
    }
    if (sheet && spec["columns"].get<int>() * spec["rows"].get<int>() > maxFrames) {
        return fail(error, "dynamic_texture_invalid_frames");
    }
    if (sequence) {
        if (!spec.contains("paths") || !spec["paths"].is_array() || spec["paths"].empty() ||
            spec["paths"].size() > maxFrames) {
            return fail(error, "dynamic_texture_invalid_paths");
        }
        for (const auto& path : spec["paths"]) {
            if (!validPath(path, ".png")) {
                return fail(error, "dynamic_texture_invalid_path");
            }
        }
    } else {
        const char* extension = video ? ".mp4" : timed ? ".gif" : ".png";
        if (!spec.contains("path") || !validPath(spec["path"], extension)) {
            return fail(error, "dynamic_texture_invalid_path");
        }
    }
    return true;
}

bool loadFrameSource(const Json& spec, std::size_t remainingBytes, DynamicTextureFrames& output,
                     std::string& error) {
    const auto budget = (std::min)(maxDecoded, remainingBytes);
    const bool sequence = spec.at("type") == "png_sequence";
    const int columns = spec.value("columns", 1);
    const int rows = spec.value("rows", 1);
    const int total = sequence ? static_cast<int>(spec.at("paths").size()) : columns * rows;
    DynamicTextureFrames staged;
    Bytes data;
    for (int i = 0; i < (sequence ? total : 1); ++i) {
        const auto& path = sequence ? spec.at("paths").at(i) : spec.at("path");
        if (!readFile(path.get<std::string>(), data, error)) {
            return false;
        }
        if (spec.at("type") == "mp4") {
            return decodeDynamicVideo(data, budget, maxFrames, maxSide, output, error);
        }
        if (spec.at("type") == "gif") {
            if (!decodeGif(data, staged, budget, error)) {
                return false;
            }
        } else if (!decodePng(data, columns, rows, total, spec.at("fps").get<int>(),
                              staged, budget, error)) {
            return false;
        }
    }
    // The emission sampler reads RGB only. Transparent areas contribute no light.
    for (std::size_t i = 0; i < staged.pixels.size(); i += 4) {
        const auto alpha = staged.pixels[i + 3];
        if (alpha != 255) {
            for (int channel = 0; channel < 3; ++channel) {
                auto& value = staged.pixels[i + channel];
                value = static_cast<std::uint8_t>((value * alpha + 127) / 255);
            }
        }
    }
    output = std::move(staged);
    return true;
}
} // namespace Game
