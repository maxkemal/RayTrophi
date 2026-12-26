#include "Vegetation/VegetationAsset.h"

#include "json.hpp"
#include "stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <system_error>

namespace Vegetation {
namespace {

using json = nlohmann::json;
using Bytes = std::vector<uint8_t>;

void append(void* context, void* data, int size) {
    auto& out = *static_cast<Bytes*>(context);
    const auto* bytes = static_cast<const uint8_t*>(data);
    out.insert(out.end(), bytes, bytes + size);
}

// "keepAlpha" false drops the fourth channel: opaque albedo, and the height stored in the ORM map.
Bytes png(const Image& image, bool keepAlpha, float alphaScale = 1.0f) {
    const int size = static_cast<int>(image.size), channels = keepAlpha ? 4 : 3;
    Bytes pixels(static_cast<size_t>(image.size) * image.size * channels);
    for (size_t i = 0, n = image.rgba.size() / 4u; i < n; ++i) {
        std::copy_n(&image.rgba[i * 4u], channels, &pixels[i * channels]);
        if (keepAlpha)
            pixels[i * 4u + 3u] = static_cast<uint8_t>(std::min(255.0f, image.rgba[i * 4u + 3u] * alphaScale + 0.5f));
    }
    Bytes out;
    stbi_write_png_to_func(append, &out, size, size, channels, pixels.data(), size * channels);
    return out;
}

float linear(uint8_t v) {
    const float c = v / 255.0f;
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

uint8_t srgb(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    v = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
}

// Filter each direction from the original in linear light. A partially covered
// pixel has straight RGB, so its contribution must be weighted by its alpha.
Image reduceCard(const Image& source, int mip) {
    const int stride = 1 << mip;
    const int area = stride * stride;
    const int side = static_cast<int>(source.size) / stride;
    Image result;
    result.size = side;
    result.rgba.resize(side * side * 4);
    std::array<int, 256> histogram{};
    int covered = 0;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            float colour[3]{};
            int weight = 0;
            for (int dy = 0; dy < stride; ++dy) {
                const auto row = (y * stride + dy) * source.size + x * stride;
                for (int dx = 0; dx < stride; ++dx) {
                    const auto* pixel = source.rgba.data() + 4 * (row + dx);
                    const int alpha = pixel[3];
                    if (!alpha) {
                        continue;
                    }
                    covered += alpha >= 128;
                    weight += alpha;
                    for (int k = 0; k < 3; ++k) {
                        colour[k] += linear(pixel[k]) * alpha;
                    }
                }
            }
            auto* dst = result.rgba.data() + 4 * (y * side + x);
            if (weight) {
                for (int k = 0; k < 3; ++k) {
                    dst[k] = srgb(colour[k] / weight);
                }
            }
            dst[3] = static_cast<uint8_t>((weight + area / 2) / area);
            ++histogram[dst[3]];
        }
    }

    // Match coverage at the 0.5 cutout threshold. Equal-error plateaus prefer
    // the smallest adjustment. Never amplify faint noise by more than 2x.
    int count = 0;
    int cutoff = 128;
    int best = static_cast<int>(source.size * source.size) + 1;
    for (int a = 255; a >= 64; --a) {
        count += histogram[a];
        const int error = std::abs(count * area - covered);
        if (error < best || (error == best && std::abs(a - 128) < std::abs(cutoff - 128))) {
            cutoff = a;
            best = error;
        }
    }
    if (cutoff != 128) {
        for (size_t i = 3; i < result.rgba.size(); i += 4) {
            const int alpha = result.rgba[i] * 128 / cutoff;
            result.rgba[i] = static_cast<uint8_t>((std::min)(255, alpha));
        }
    }
    return result;
}

float framingSpan(const std::array<float, 3>& lo, const std::array<float, 3>& hi) {
    const float horizontal = std::hypot(hi[0] - lo[0], hi[2] - lo[2]);
    return std::max({horizontal * 0.85f, hi[1] - lo[1], 1e-3f});
}

// Library thumbnail: orthographic view, one sun and sky light, no shadows beyond the vertex colour.
Bytes preview(const BuildResult& build, const std::array<float, 3>& lo,
              const std::array<float, 3>& hi, float yaw = 0.55f, float scale = 1.0f,
              bool jpeg = true, const std::atomic<bool>* cancel = nullptr,
              float pitch = 0.0f, bool perspective = false, Image* tile = nullptr,
              bool unlit = false, std::vector<PreviewCache::Surface>* surface = nullptr) {
    // Retain the native raster for the editor. Published JPEGs keep their
    // original supersampling and dimensions.
    constexpr int kWide = PreviewCache::rasterSize;
    const int kScale = jpeg ? 2 : 1;
    const int kSize = kWide / kScale;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float centreX = (lo[0] + hi[0]) * 0.5f, centreY = (lo[1] + hi[1]) * 0.5f, centreZ = (lo[2] + hi[2]) * 0.5f;
    const float span = framingSpan(lo, hi);
    // The camera stays outside the bounding sphere even at maximum optical zoom.
    const float distance = 2.0f * span;
    const float zoom = kWide * 0.92f * scale / span;
    const std::array<float, 3> sun{0.42f, 0.74f, 0.52f};
    std::vector<float> depth(static_cast<size_t>(kWide) * kWide, -std::numeric_limits<float>::max());
    std::vector<float> colour(depth.size() * 3u);
    if (surface) {
        surface->assign(depth.size(), PreviewCache::Surface{});
    }
    // Impostors resolve only covered samples. Skip the full sky pass for each direction.
    if (!tile) {
        for (int y = 0; y < kWide; ++y) {
            const float v = 0.62f - 0.34f * y / kWide;
            float* row = colour.data() + static_cast<size_t>(y) * kWide * 3u;
            for (int x = 0; x < kWide; ++x) {
                row[3 * x] = v * 0.92f;
                row[3 * x + 1] = v;
                row[3 * x + 2] = v * 1.08f;
            }
        }
    }
    std::vector<std::array<float, 4>> screen;
    for (const Part& part : build.parts) {
        const auto material = std::find_if(build.materials.begin(), build.materials.end(),
                                           [&](const Material& m) { return m.slot == part.slot; });
        if (material == build.materials.end() || !material->albedo.size) continue;
        const Image& map = material->albedo;
        const size_t count = part.position.size() / 3u;
        screen.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const float x = part.position[i * 3u] - centreX, z = part.position[i * 3u + 2u] - centreZ;
            const float y = part.position[i * 3u + 1u] - centreY;
            const float forward = x * sy + z * cy;
            const float depthZ = y * sp + forward * cp;
            const float invW = perspective ? distance / (distance - depthZ) : 1.0f;
            screen[i] = {kWide * 0.5f + (x * cy - z * sy) * zoom * invW,
                         kWide * 0.5f - (y * cp - forward * sp) * zoom * invW,
                         depthZ, invW};
        }
        const auto texel = [&](float v) {
            const float wrapped = material->repeat ? v - std::floor(v) : std::clamp(v, 0.0f, 1.0f);
            return std::min(map.size - 1u, static_cast<uint32_t>(wrapped * map.size));
        };
        for (size_t t = 0; t + 2u < part.indices.size(); t += 3u) {
            if (cancel && t % 3072u == 0 && cancel->load()) {
                return {};
            }
            const uint32_t ids[3] = {part.indices[t], part.indices[t + 1u], part.indices[t + 2u]};
            const auto &a = screen[ids[0]], &b = screen[ids[1]], &c = screen[ids[2]];
            const float area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if (std::abs(area) < 1e-8f) continue;
            const int x0 = std::max(0, static_cast<int>(std::floor(std::min({a[0], b[0], c[0]})))),
                      x1 = std::min(kWide - 1, static_cast<int>(std::ceil(std::max({a[0], b[0], c[0]})))),
                      y0 = std::max(0, static_cast<int>(std::floor(std::min({a[1], b[1], c[1]})))),
                      y1 = std::min(kWide - 1, static_cast<int>(std::ceil(std::max({a[1], b[1], c[1]}))));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const float px = x + 0.5f, py = y + 0.5f;
                    float w1 = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) / area;
                    float w2 = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / area;
                    float w0 = 1.0f - w1 - w2;
                    if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
                    if (perspective) {
                        w0 *= a[3];
                        w1 *= b[3];
                        w2 *= c[3];
                        const float inverse = 1.0f / (w0 + w1 + w2);
                        w0 *= inverse;
                        w1 *= inverse;
                        w2 *= inverse;
                    }
                    const size_t pixel = static_cast<size_t>(y) * kWide + x;
                    const float z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                    if (z <= depth[pixel]) continue;
                    const auto mix = [&](const std::vector<float>& v, size_t width, size_t k) {
                        return w0 * v[ids[0] * width + k] + w1 * v[ids[1] * width + k] + w2 * v[ids[2] * width + k];
                    };
                    const uint8_t* texels = map.rgba.data();
                    if (map.size > 1) {
                        const auto row = static_cast<size_t>(texel(mix(part.uv, 2u, 1u)));
                        const auto column = texel(mix(part.uv, 2u, 0u));
                        texels += (row * map.size + column) * 4u;
                    }
                    if (material->alphaCutoff > 0.0f && texels[3] < material->alphaCutoff * 255.0f) continue;
                    float lit = 0.0f;
                    for (size_t k = 0; k < 3u; ++k) lit += mix(part.normal, 3u, k) * sun[k];
                    lit = 0.45f + 1.25f * (part.slot == Slot::Leaf ? 0.35f + 0.65f * std::abs(lit) : std::max(0.0f, lit));
                    depth[pixel] = z;
                    if (surface) {
                        auto& hit = (*surface)[pixel];
                        hit = {};
                        if (part.uv.size() >= count * 2 && map.size > 1) {
                            const auto coord = [&](size_t axis) {
                                const float uv = mix(part.uv, 2u, axis);
                                return material->repeat ? uv - std::floor(uv)
                                                        : std::clamp(uv, 0.f, 1.f);
                            };
                            hit = {coord(0), coord(1), part.slot};
                        }
                    }
                    for (size_t k = 0; k < 3u; ++k) {
                        const auto tint = part.color.empty() ? 1.f : mix(part.color, 3u, k);
                        colour[pixel * 3u + k] = linear(texels[k]) * tint * (unlit ? 1.f : lit);
                    }
                }
        }
    }
    if (tile) {
        // Resolve coverage independently from colour so the sky never bleeds into cards.
        constexpr int n = PreviewCache::tileSize;
        tile->size = n;
        tile->rgba.resize(n * n * 4);
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                float sum[3]{};
                int hits = 0;
                for (int i = 0; i < 16; ++i) {
                    const size_t src = (4 * y + i / 4) * kWide + 4 * x + i % 4;
                    if (depth[src] == -std::numeric_limits<float>::max()) {
                        continue;
                    }
                    ++hits;
                    for (int k = 0; k < 3; ++k) {
                        sum[k] += colour[src * 3 + k];
                    }
                }
                auto* rgba = tile->rgba.data() + (y * n + x) * 4;
                for (int k = 0; k < 3; ++k) {
                    rgba[k] = hits ? srgb(sum[k] / hits) : 0;
                }
                rgba[3] = static_cast<uint8_t>((hits * 255 + 8) / 16);
            }
        }
        return {};
    }
    Bytes small(static_cast<size_t>(kSize) * kSize * 3u), out;
    for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x)
            for (int k = 0; k < 3; ++k) {
                float sum = 0.0f;
                for (int s = 0; s < kScale * kScale; ++s)
                    sum += std::min(1.0f, colour[(static_cast<size_t>(y * kScale + s / kScale) * kWide + x * kScale + s % kScale) * 3u + k]);
                small[(static_cast<size_t>(y) * kSize + x) * 3u + k] = srgb(sum / (kScale * kScale));
            }
    if (!jpeg) {
        return small;
    }
    stbi_write_jpg_to_func(append, &out, kSize, kSize, 3, small.data(), 88);
    return out;
}

struct Glb {
    json doc = {{"asset", {{"version", "2.0"}, {"generator", "RayTrophi Studio Vegetation"}}},
                {"scene", 0},
                {"samplers", json::array()},
                {"bufferViews", json::array()},
                {"accessors", json::array()},
                {"images", json::array()},
                {"textures", json::array()},
                {"materials", json::array()}};
    Bytes bin;

    size_t view(const void* data, size_t bytes, int target) {
        bin.resize((bin.size() + 3u) & ~size_t{3});
        json v = {{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", bytes}};
        if (target) v["target"] = target;
        const auto* source = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), source, source + bytes);
        doc["bufferViews"].push_back(std::move(v));
        return doc["bufferViews"].size() - 1u;
    }
    size_t stream(const std::vector<float>& values, size_t width) {
        static const char* const kTypes[] = {"", "SCALAR", "VEC2", "VEC3", "VEC4"};
        const size_t v = view(values.data(), values.size() * sizeof(float), 34962);
        doc["accessors"].push_back(
            {{"bufferView", v}, {"componentType", 5126}, {"count", values.size() / width}, {"type", kTypes[width]}});
        return doc["accessors"].size() - 1u;
    }
    size_t texture(const Bytes& image, const std::string& name, size_t sampler) {
        const size_t v = view(image.data(), image.size(), 0);
        doc["images"].push_back({{"bufferView", v}, {"mimeType", "image/png"}, {"name", name}});
        doc["textures"].push_back({{"sampler", sampler}, {"source", doc["images"].size() - 1u}});
        return doc["textures"].size() - 1u;
    }
    Bytes file() {
        doc["buffers"] = json::array({{{"byteLength", bin.size()}}});
        bin.resize((bin.size() + 3u) & ~size_t{3});
        std::string text = doc.dump(-1, ' ', false, json::error_handler_t::replace);
        text.resize((text.size() + 3u) & ~size_t{3}, ' ');
        Bytes out;
        out.reserve(28u + text.size() + bin.size());
        const auto word = [&out](size_t v) {
            for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<uint8_t>(v >> shift));
        };
        word(0x46546C67u), word(2u), word(28u + text.size() + bin.size());
        word(text.size()), word(0x4E4F534Au);
        out.insert(out.end(), text.begin(), text.end());
        word(bin.size()), word(0x004E4942u);
        out.insert(out.end(), bin.begin(), bin.end());
        return out;
    }
};

// Complete file or none: written next to the target, then renamed over it.
bool store(const std::filesystem::path& path, const void* data, size_t bytes) {
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    std::error_code ec;
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        file.close();
        if (!file) {
            std::filesystem::remove(temporary, ec);
            return false;
        }
    }
    std::filesystem::rename(temporary, path, ec);
    if (!ec) return true;
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    return false;
}

bool store(const std::filesystem::path& path, const json& value) {
    const std::string text = value.dump(2, ' ', false, json::error_handler_t::replace) + "\n";
    return store(path, text.data(), text.size());
}

std::string recipeHash(const std::string& text) {
    uint64_t h = 1469598103934665603ull;
    for (const char c : text) h = (h ^ static_cast<uint8_t>(c)) * 1099511628211ull;
    char out[17];
    std::snprintf(out, sizeof(out), "%08x", static_cast<unsigned>(h ^ (h >> 32)));
    return out;
}

} // namespace

float PreviewCache::span() const {
    return framingSpan(boundsMin, boundsMax);
}

std::string PreviewCache::prepare(const Recipe& recipe, const std::atomic<bool>* cancel) {
    reused = false;
    if (cancel && cancel->load()) {
        return "Cancelled";
    }
    if (!plant.parts.empty() && plant.recipeJson == toJson(recipe)) {
        reused = true;
        return {};
    }
    auto next = build(recipe, cancel);
    if (!next.ok()) {
        return next.error;
    }
    if (next.parts.empty()) {
        return "Nothing was generated";
    }
    std::array<float, 3> lo{}, hi{};
    lo.fill(std::numeric_limits<float>::max());
    hi.fill(std::numeric_limits<float>::lowest());
    uint64_t vertexCount = 0;
    uint64_t triangleCount = 0;
    for (const auto& part : next.parts) {
        vertexCount += part.position.size() / 3u;
        triangleCount += part.indices.size() / 3u;
        for (size_t i = 0; i < part.position.size(); ++i) {
            if (!std::isfinite(part.position[i])) {
                return "Generated geometry is not finite";
            }
            lo[i % 3] = std::min(lo[i % 3], part.position[i]);
            hi[i % 3] = std::max(hi[i % 3], part.position[i]);
        }
    }
    if (cancel && cancel->load()) {
        return "Cancelled";
    }
    // Bound all azimuths with the same cylinder for cards, and all pitch
    // angles with a sphere. Neither fit changes as the user orbits.
    float radius2 = 0.0f;
    float horizontal2 = 0.0f;
    for (const auto& part : next.parts) {
        for (size_t i = 0; i < part.position.size(); i += 3) {
            const float x = part.position[i] - (lo[0] + hi[0]) * 0.5f;
            const float y = part.position[i + 1] - (lo[1] + hi[1]) * 0.5f;
            const float z = part.position[i + 2] - (lo[2] + hi[2]) * 0.5f;
            horizontal2 = std::max(horizontal2, x * x + z * z);
            radius2 = std::max(radius2, x * x + z * z + y * y);
        }
    }
    if (cancel && cancel->load()) {
        return "Cancelled";
    }
    orbitSpan = std::max(1e-3f, 2.0f * std::sqrt(radius2));
    cardSpan = std::max({1e-3f, 2.0f * std::sqrt(horizontal2), hi[1] - lo[1]});
    views = {};
    runtimeAtlas.clear();
    reducedViews = {};
    viewMip = 0;
    plant = std::move(next);
    boundsMin = lo;
    boundsMax = hi;
    vertices = vertexCount;
    triangles = triangleCount;
    return {};
}

float PreviewCache::cameraSpan(float pitch, bool perspective) const {
    if (perspective) {
        const float ratio = orbitSpan / (4.0f * span());
        return orbitSpan / std::sqrt(1.0f - ratio * ratio);
    }
    // Ease into the sphere fit to avoid a jump at the first vertical drag.
    const float tilt = std::abs(std::sin(pitch * 0.01745329252f));
    return std::max(span(), std::min(orbitSpan, cardSpan + tilt * orbitSpan));
}

// Fill only RGB under transparent texels. This keeps the renderer's regular
// mip generation from averaging black into thin leaves. Never cross a tile.
static bool padCardColour(std::vector<uint8_t>& pixels, int base, int width) {
    constexpr int pitch = PreviewCache::cardPitch;
    std::array<bool, pitch * pitch> seen{};
    std::array<int, pitch * pitch> queue{};
    int end = 0;
    auto pixel = [&](int i) {
        return pixels.data() + 4 * (base + (i / pitch) * width + i % pitch);
    };
    for (int i = 0; i < pitch * pitch; ++i) {
        if (pixel(i)[3]) {
            seen[i] = true;
            queue[end++] = i;
        }
    }
    for (int head = 0; head < end; ++head) {
        const int i = queue[head];
        auto extend = [&](int next) {
            if (!seen[next]) {
                seen[next] = true;
                std::copy_n(pixel(i), 3, pixel(next));
                queue[end++] = next;
            }
        };
        if (i % pitch > 0) {
            extend(i - 1);
        }
        if (i % pitch < pitch - 1) {
            extend(i + 1);
        }
        if (i >= pitch) {
            extend(i - pitch);
        }
        if (i < pitch * (pitch - 1)) {
            extend(i + pitch);
        }
    }
    return end != 0;
}

bool PreviewCache::bakeRuntimeAtlas(const std::atomic<bool>* cancel) {
    if (cancel && cancel->load()) {
        return false;
    }
    if (!runtimeAtlas.empty()) {
        return true;
    }
    constexpr int side = tileSize / 2;
    constexpr int border = (cardPitch - side) / 2;
    constexpr int width = atlasColumns * cardPitch;
    constexpr float radians = 0.01745329252f;
    Bytes pixels(width * atlasRows * cardPitch * 4, 0);
    for (int i = 0; i < directions; ++i) {
        if (cancel && cancel->load()) {
            return false;
        }
        Image source;
        preview(plant, boundsMin, boundsMax, i * directionStep * radians,
                span() / cardSpan, false, cancel, 0.0f, false, &source, true);
        if (source.rgba.empty()) {
            return false;
        }
        const auto tile = reduceCard(source, 1);
        const int x = (i % atlasColumns) * cardPitch + border;
        const int y = (i / atlasColumns) * cardPitch + border;
        for (int row = 0; row < side; ++row) {
            std::copy_n(tile.rgba.data() + 4 * row * side, 4 * side,
                        pixels.data() + 4 * ((y + row) * width + x));
        }
        if (!padCardColour(pixels, (y - border) * width + x - border, width)) {
            return true; // Empty direction: no atlas, keep the profile fallback.
        }
    }
    if (cancel && cancel->load()) {
        return false;
    }
    runtimeAtlas = std::move(pixels);
    return true;
}

int PreviewCache::directionIndex(float degrees) {
    // Resolve half-step ties in the same direction on both sides of 0 degrees.
    const int nearest = static_cast<int>(std::floor(degrees / directionStep + 0.5f));
    return (nearest % directions + directions) % directions;
}

std::vector<uint8_t> PreviewCache::viewPng() const {
    const auto& tile = card(viewIndex);
    return tile.rgba.empty() ? Bytes{} : png(tile, true);
}

std::vector<uint8_t> PreviewCache::atlasPng() const {
    const int side = tileSize >> viewMip;
    const int width = side * atlasColumns;
    const int height = side * atlasRows;
    Bytes pixels(width * height * 4);
    for (int i = 0; i < directions; ++i) {
        const auto& tile = card(i);
        if (tile.size != unsigned(side) || tile.rgba.size() != size_t(side * side * 4)) {
            return {};
        }
        const int x = (i % atlasColumns) * side;
        const int y = (i / atlasColumns) * side;
        for (int row = 0; row < side; ++row) {
            const auto* src = tile.rgba.data() + 4 * row * side;
            std::copy_n(src, 4 * side, pixels.data() + 4 * ((y + row) * width + x));
        }
    }
    Bytes encoded;
    if (!stbi_write_png_to_func(append, &encoded, width, height, 4, pixels.data(), 4 * width)) {
        return {};
    }
    return encoded;
}

const PreviewCache::Surface* PreviewCache::hit(float x, float y) const {
    if (surface.size() != rasterSize * rasterSize ||
        !(x >= 0 && x <= 1 && y >= 0 && y <= 1)) {
        return nullptr;
    }
    const auto index = [](float t) {
        return std::min(int(t * rasterSize), rasterSize - 1);
    };
    const auto& sample = surface[index(y) * rasterSize + index(x)];
    return sample.u >= 0 && sample.v >= 0 ? &sample : nullptr;
}

std::vector<uint8_t> PreviewCache::render(float degrees, float zoom, bool jpeg,
                                          const std::atomic<bool>* cancel, float pitch,
                                          bool perspective, bool impostor, bool atlas, int mip,
                                          bool captureSurface) {
    surface.clear();
    if (plant.parts.empty() || (cancel && cancel->load()) || mip < 0 || mip > maxMip ||
        (!impostor && mip != 0)) {
        return {};
    }
    constexpr float radians = 0.01745329252f;
    if (!impostor) {
        const float fit = span() / cameraSpan(pitch, perspective);
        return preview(plant, boundsMin, boundsMax, degrees * radians, zoom * fit, jpeg, cancel,
                       pitch * radians, perspective, nullptr, false,
                       captureSurface ? &surface : nullptr);
    }
    viewIndex = directionIndex(degrees);
    if (viewMip != mip) {
        reducedViews = {};
        viewMip = mip;
    }
    const int first = atlas ? 0 : viewIndex;
    const int end = atlas ? directions : viewIndex + 1;
    for (int i = first; i < end; ++i) {
        if (cancel && cancel->load()) {
            return {};
        }
        auto& tile = views[i];
        if (tile.rgba.empty()) {
            preview(plant, boundsMin, boundsMax, i * directionStep * radians,
                    span() / cardSpan, false, cancel, 0.0f, false, &tile);
            if (tile.rgba.empty()) {
                return {};
            }
        }
        if (mip && reducedViews[i].rgba.empty()) {
            reducedViews[i] = reduceCard(tile, mip);
        }
    }
    const int width = jpeg ? size : rasterSize;
    const int cell = atlas ? width / atlasColumns : width;
    const int height = atlas ? cell * atlasRows : width;
    const int offset = (width - height) / 2;
    Bytes pixels(width * width * 3, 36);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int direction = atlas ? (y / cell) * atlasColumns + x / cell : viewIndex;
            const auto& tile = card(direction);
            const auto index = ((y % cell) * tile.size / cell) * tile.size +
                               (x % cell) * tile.size / cell;
            const auto* rgba = tile.rgba.data() + 4 * index;
            const int bg = ((x * 16 / width + y * 16 / width) & 1) ? 96 : 128;
            for (int k = 0; k < 3; ++k) {
                pixels[((y + offset) * width + x) * 3 + k] = static_cast<uint8_t>(
                    (rgba[k] * rgba[3] + bg * (255 - rgba[3]) + 127) / 255);
            }
        }
    }
    if (!jpeg) {
        return pixels;
    }
    Bytes out;
    stbi_write_jpg_to_func(append, &out, width, width, 3, pixels.data(), 88);
    return out;
}

std::string assetStem(const std::string& name) {
    std::string out;
    for (const char c : name) {
        const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
        if (keep) out += c;
        else if (!out.empty() && out.back() != '_') out += '_';
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    if (out.size() > 96u) out.resize(96u);
    return out.empty() ? "Plant" : out;
}

AssetInfo writeAsset(const BuildResult& build, const AssetRequest& request) {
    AssetInfo info;
    const auto fail = [&info](std::string text) {
        info.error = std::move(text);
        return info;
    };
    if (!build.ok()) return fail(build.error);
    if (build.parts.empty() || build.parts.size() != build.materials.size()) return fail("Nothing was generated");
    if (request.stem.empty() || request.stem != assetStem(request.stem)) return fail("name: not a valid file name");

    static std::mutex writing; // two builds may target the same files
    const std::lock_guard lock(writing);
    std::error_code ec;
    std::filesystem::create_directories(request.directory, ec);
    if (ec) return fail("Cannot create the asset folder: " + ec.message());
    const auto file = [&request](const char* ending) { return request.directory / (request.stem + ending); };
    const std::filesystem::path glbPath = file(".glb");
    if (std::filesystem::exists(glbPath, ec)) {
        if (!std::filesystem::exists(file(".recipe.json"), ec))
            return fail("name: an asset that was not generated here already uses this name");
        if (!request.overwrite) return fail("name: already exists; set overwrite to replace it");
    }

    info.materialKey = recipeHash(build.recipeJson + build.generatorVersion);
    for (size_t k = 0; k < 3u; ++k) {
        info.boundsMin[k] = std::numeric_limits<float>::max();
        info.boundsMax[k] = std::numeric_limits<float>::lowest();
    }
    std::vector<std::array<std::array<float, 3>, 2>> bounds;
    for (const Part& part : build.parts) {
        auto& box = bounds.emplace_back();
        box[0].fill(std::numeric_limits<float>::max());
        box[1].fill(std::numeric_limits<float>::lowest());
        for (size_t i = 0; i < part.position.size(); ++i) {
            if (!std::isfinite(part.position[i])) return fail("Generated geometry is not finite");
            box[0][i % 3u] = std::min(box[0][i % 3u], part.position[i]);
            box[1][i % 3u] = std::max(box[1][i % 3u], part.position[i]);
        }
        for (size_t k = 0; k < 3u; ++k) {
            info.boundsMin[k] = std::min(info.boundsMin[k], box[0][k]);
            info.boundsMax[k] = std::max(info.boundsMax[k], box[1][k]);
        }
        info.vertices += part.position.size() / 3u;
        info.triangles += part.indices.size() / 3u;
    }

    struct Encoded {
        std::future<Bytes> albedo, normal, orm;
    };
    std::vector<Encoded> images;
    for (const Material& material : build.materials) {
        const Material* m = &material;
        const bool cutout = m->alphaCutoff > 0.0f;
        const float scale = cutout ? 0.5f / m->alphaCutoff : 1.0f;
        images.push_back({std::async(std::launch::async, [=] { return png(m->albedo, cutout, scale); }),
                          std::async(std::launch::async, [=] { return png(m->normal, false); }),
                          std::async(std::launch::async, [=] { return png(m->orm, false); })});
    }
    const Bytes thumbnail = preview(build, info.boundsMin, info.boundsMax);

    Glb glb;
    json primitives = json::array();
    for (size_t i = 0; i < build.parts.size(); ++i) {
        const Part& part = build.parts[i];
        const Material& material = build.materials[i];
        if (material.slot != part.slot) return fail("Internal error: material order");
        const size_t position = glb.stream(part.position, 3u);
        glb.doc["accessors"][position]["min"] = bounds[i][0];
        glb.doc["accessors"][position]["max"] = bounds[i][1];
        json attributes = {{"POSITION", position}};
        attributes["NORMAL"] = glb.stream(part.normal, 3u);
        attributes["TEXCOORD_0"] = glb.stream(part.uv, 2u); // already glTF direction
        if (!part.color.empty()) {
            attributes["COLOR_0"] = glb.stream(part.color, 3u);
        }
        const size_t indexView = glb.view(part.indices.data(), part.indices.size() * sizeof(uint32_t), 34963);
        glb.doc["accessors"].push_back(
            {{"bufferView", indexView}, {"componentType", 5125}, {"count", part.indices.size()}, {"type", "SCALAR"}});
        primitives.push_back({{"attributes", attributes},
                              {"indices", glb.doc["accessors"].size() - 1u},
                              {"material", i},
                              {"mode", 4}});

        const int wrap = material.repeat ? 10497 : 33071;
        glb.doc["samplers"].push_back({{"magFilter", 9729}, {"minFilter", 9987}, {"wrapS", wrap}, {"wrapT", wrap}});
        // The recipe hash keeps a regenerated plant from reusing the registered material of the old one.
        const std::string name =
            request.name + (part.slot == Slot::Bark ? " Bark " : " Leaf ") + info.materialKey;
        const size_t albedo = glb.texture(images[i].albedo.get(), name + " albedo", i);
        const size_t normal = glb.texture(images[i].normal.get(), name + " normal", i);
        const size_t orm = glb.texture(images[i].orm.get(), name + " orm", i);
        json gltfMaterial = {{"name", name},
                             {"doubleSided", true},
                             {"pbrMetallicRoughness",
                              {{"baseColorTexture", {{"index", albedo}}},
                               {"metallicRoughnessTexture", {{"index", orm}}},
                               {"metallicFactor", 1},
                               {"roughnessFactor", 1}}},
                             {"normalTexture", {{"index", normal}}},
                             {"occlusionTexture", {{"index", orm}}}};
        if (material.alphaCutoff > 0.0f) {
            gltfMaterial["alphaMode"] = "MASK";
            gltfMaterial["alphaCutoff"] = 0.5;
        }
        glb.doc["materials"].push_back(std::move(gltfMaterial));
    }
    glb.doc["meshes"] = json::array({{{"name", request.name}, {"primitives", primitives}}});
    if (!build.treeLod.empty()) {
        // Limb grids and leaf ranges: a forest planted from this file thins like the scene plant.
        glb.doc["meshes"][0]["extras"]["rt_tree_lod"] = build.treeLod;
    }
    glb.doc["nodes"] = json::array({{{"name", request.name}, {"mesh", 0}}});
    glb.doc["scenes"] = json::array({{{"nodes", {0}}}});
    const Bytes data = glb.file();

    const json recipe = json::parse(build.recipeJson, nullptr, false);
    if (!recipe.is_object()) return fail("Internal error: recipe");
    const std::string species = recipe.contains("species") && recipe["species"].is_string()
                                    ? recipe["species"].get_ref<const std::string&>()
                                    : std::string();
    const bool tree = build.growthForm.empty();
    const std::string category = tree ? "trees" : build.growthForm;
    const json metadata = {
        {"id", request.stem},
        {"name", request.name},
        {"type", "asset"},
        {"assetKind", "model"},
        {"category", "vegetation"},
        {"subcategory", category},
        {"version", 1},
        {"entry", request.stem + ".glb"},
        {"preview", request.stem + ".jpg"},
        {"format", "glb"},
        {"fileSizeBytes", data.size()},
        {"source", "vegetation-studio"},
        {"description", species + ", generated from " + request.stem + ".recipe.json"},
        {"license", tree ? "MIT generator - Copyright (c) 2026 SamG-Coder and contributors (assets/licenses/procthreetree)" : ""},
        {"tags", {"vegetation", category, "generated", assetStem(species)}},
        {"dimensions",
         {{"width", info.boundsMax[0] - info.boundsMin[0]},
          {"height", info.boundsMax[1] - info.boundsMin[1]},
          {"depth", info.boundsMax[2] - info.boundsMin[2]}}},
        {"metrics",
         {{"triangleCount", info.triangles}, {"meshCount", build.parts.size()}, {"materialCount", build.materials.size()}}},
        {"placementPivot", {{"mode", "asset-origin"}, {"x", 0.0}, {"y", 0.0}, {"z", 0.0}}}};
    const json source = {{"format", 1}, {"name", request.name}, {"generator", build.generatorVersion}, {"recipe", recipe}};

    // The GLB goes last: a failure before it leaves the previous plant in place.
    if (!store(file(".recipe.json"), source) || !store(file(".asset.json"), metadata) ||
        !store(file(".jpg"), thumbnail.data(), thumbnail.size()) || !store(glbPath, data.data(), data.size()))
        return fail("Cannot write the asset files in " + request.directory.generic_string());
    info.path = glbPath;
    info.bytes = data.size();
    return info;
}

} // namespace Vegetation
