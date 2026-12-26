#include "CreatureTexture.h"
#include <memory>

#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace Fauna {
namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("CreatureTexture: " + message);
}

std::vector<unsigned char> readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) fail("cannot open image " + path.string());
    const std::streamoff size = file.tellg();
    if (size <= 0 || static_cast<unsigned long long>(size) >
                         static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
        fail("invalid image size " + path.string());
    }
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) fail("cannot read image " + path.string());
    return bytes;
}

int hexDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::vector<unsigned char> decodeDataUri(std::string_view uri) {
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos || uri.substr(0, 5) != "data:") fail("malformed data URI");
    const bool base64 = uri.substr(0, comma).find(";base64") != std::string_view::npos;
    const auto payload = uri.substr(comma + 1);
    std::vector<unsigned char> result;
    if (!base64) {
        result.reserve(payload.size());
        for (size_t i = 0; i < payload.size(); ++i) {
            if (payload[i] == '%') {
                if (i + 2 >= payload.size()) fail("malformed data URI escape");
                const int hi = hexDigit(payload[++i]);
                const int lo = hexDigit(payload[++i]);
                if (hi < 0 || lo < 0) fail("malformed data URI escape");
                result.push_back(static_cast<unsigned char>((hi << 4) | lo));
            } else {
                result.push_back(static_cast<unsigned char>(payload[i]));
            }
        }
        return result;
    }
    uint32_t accumulator = 0;
    int bits = 0;
    for (const char c : payload) {
        if (c == '=') break;
        const int value = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 :
                          c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (value < 0) fail("malformed base64 data URI");
        accumulator = (accumulator << 6) | value;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            result.push_back(static_cast<unsigned char>((accumulator >> bits) & 0xff));
        }
    }
    return result;
}

std::vector<unsigned char> imageBytes(const cgltf_image& image, const std::string& modelPath) {
    if (image.buffer_view) {
        const cgltf_buffer_view& view = *image.buffer_view;
        if (!view.buffer || !view.buffer->data || view.offset > view.buffer->size ||
            view.size > view.buffer->size - view.offset) fail("invalid embedded image bufferView");
        const auto* begin = static_cast<const unsigned char*>(view.buffer->data) + view.offset;
        return {begin, begin + view.size};
    }
    if (!image.uri || !image.uri[0]) fail("image has neither URI nor bufferView");
    if (std::string_view(image.uri).starts_with("data:")) return decodeDataUri(image.uri);
    std::filesystem::path path(image.uri);
    if (path.is_relative()) path = std::filesystem::path(modelPath).parent_path() / path;
    return readFile(path.lexically_normal());
}

float srgbToLinear(float value) {
    return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

float wrapCoordinate(float value, cgltf_wrap_mode mode) {
    if (mode == cgltf_wrap_mode_clamp_to_edge) return std::clamp(value, 0.0f, 1.0f);
    if (mode == cgltf_wrap_mode_mirrored_repeat) {
        const float period = std::floor(value);
        const float fraction = value - period;
        return std::fmod(period, 2.f) == 0.f ? fraction : 1.0f - fraction;
    }
    value -= std::floor(value);
    return value;
}

} // namespace

CreatureTexture::CreatureTexture() : pixels_{1.0f, 1.0f, 1.0f, 1.0f} {}

void CreatureTexture::load(const cgltf_primitive& primitive, const std::string& modelPath,
                           const cgltf_texture_view* dataMap) {
    pixels_ = {1.0f, 1.0f, 1.0f, 1.0f};
    width_ = height_ = 1;
    wrapS_ = wrapT_ = cgltf_wrap_mode_repeat;
    if (!dataMap && (!primitive.material || !primitive.material->has_pbr_metallic_roughness)) return;
    const auto& view = dataMap ? *dataMap : primitive.material->pbr_metallic_roughness.base_color_texture;
    if (!view.texture) return;
    if (!view.texture->image) fail("missing material image");
    if (view.texcoord != 0 || view.has_transform) fail("expected untransformed TEXCOORD_0");
    if (!cgltf_find_accessor(&primitive, cgltf_attribute_type_texcoord, 0)) {
        fail("missing TEXCOORD_0");
    }
    if (view.texture->sampler) {
        wrapS_ = view.texture->sampler->wrap_s;
        wrapT_ = view.texture->sampler->wrap_t;
    }
    const std::vector<unsigned char> bytes = imageBytes(*view.texture->image, modelPath);
    if (bytes.empty()) fail("image is empty");
    int channels = 0;
    const int size = static_cast<int>(bytes.size());
    if (!stbi_info_from_memory(bytes.data(), size, &width_, &height_, &channels) ||
        width_ <= 0 || height_ <= 0 || uint64_t(width_) * height_ > 16777216u) {
        fail("invalid image dimensions or texture exceeds 16 megapixels");
    }
    std::unique_ptr<stbi_uc[], decltype(&stbi_image_free)> decoded(
        stbi_load_from_memory(bytes.data(), size, &width_, &height_, &channels, 4),
        &stbi_image_free);
    if (!decoded) fail("stb_image could not decode material texture");
    pixels_.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4u);
    if (dataMap) {
        for (size_t i = 0; i < pixels_.size(); ++i) {
            pixels_[i] = decoded[i] / 255.0f;
        }
        return;
    }
    for (size_t i = 0; i < pixels_.size(); i += 4) {
        pixels_[i + 0] = srgbToLinear(decoded[i + 0] / 255.0f);
        pixels_[i + 1] = srgbToLinear(decoded[i + 1] / 255.0f);
        pixels_[i + 2] = srgbToLinear(decoded[i + 2] / 255.0f);
        pixels_[i + 3] = decoded[i + 3] / 255.0f;
    }
}

// sRGB colour and linear normal components. Each level stores a start
// offset so fragments can select adjacent levels without walking the chain.
uint32_t CreatureTexture::appendMips(std::vector<uint32_t>& words, bool srgb) const {
    const auto header = static_cast<uint32_t>(words.size());
    words.insert(words.end(), {uint32_t(width_), uint32_t(height_), 0,
                               uint32_t(wrapS_), uint32_t(wrapT_)});
    int w = width_, h = height_;
    const auto levels = uint32_t(std::floor(std::log2((std::max)(w, h)))) + 1;
    words.resize(words.size() + levels);
    auto pack = [](float x, bool color) {
        if (color) {
            x = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
        }
        return uint32_t(std::clamp(x, 0.f, 1.f) * 255.f + 0.5f);
    };
    for (uint32_t i = 0; i < levels; ++i) {
        const auto offset = uint32_t(words.size());
        words[header + 5 + i] = offset;
        words[header + 2] = i;
        const int prevW = w, prevH = h;
        if (i) {
            w = (std::max)(1, w / 2);
            h = (std::max)(1, h / 2);
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                uint32_t rgba = 0;
                for (int c = 0; c < 4; ++c) {
                    const bool color = srgb && c < 3;
                    uint32_t v = 0;
                    if (!i) {
                        v = pack(pixels_[4 * (y * w + x) + c], color);
                    } else {
                        const auto last = words[header + 4 + i];
                        int count = 0;
                        float sum = 0;
                        for (int b = y * prevH / h; b < (y + 1) * prevH / h; ++b) {
                            for (int a = x * prevW / w; a < (x + 1) * prevW / w; ++a) {
                                const auto pixel = words[last + b * prevW + a];
                                const float x8 = float((pixel >> (8 * c)) & 255u) / 255.f;
                                sum += color ? srgbToLinear(x8) : x8;
                                ++count;
                            }
                        }
                        v = pack(sum / count, color);
                    }
                    rgba |= v << (8 * c);
                }
                words.push_back(rgba);
            }
        }
    }
    return header;
}

void CreatureTexture::tint(float* rgba, const float* uv) const {
    if (!rgba || !uv) fail("tint requires non-null rgba and uv");
    const float u = wrapCoordinate(uv[0], wrapS_);
    const float v = wrapCoordinate(uv[1], wrapT_);
    const float x = u * static_cast<float>(width_ - 1);
    const float y = v * static_cast<float>(height_ - 1);
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = (std::min)(x0 + 1, width_ - 1);
    const int y1 = (std::min)(y0 + 1, height_ - 1);
    const float tx = x - x0;
    const float ty = y - y0;
    float sample[4] = {};
    for (int channel = 0; channel < 4; ++channel) {
        const auto at = [&](int px, int py) { return pixels_[(static_cast<size_t>(py) * width_ + px) * 4 + channel]; };
        sample[channel] = (at(x0, y0) * (1.0f - tx) + at(x1, y0) * tx) * (1.0f - ty) +
                          (at(x0, y1) * (1.0f - tx) + at(x1, y1) * tx) * ty;
    }
    for (int channel = 0; channel < 4; ++channel) rgba[channel] *= sample[channel];
}

} // namespace Fauna
