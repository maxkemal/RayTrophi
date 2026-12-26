#include "PreviewSheet.h"

#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Fauna::Authoring {
namespace {

constexpr unsigned kSize = 512;
constexpr unsigned kTile = kSize / 2;
constexpr float kPi = 3.14159265358979323846f;

struct Pixel {
    uint8_t r = 0, g = 0, b = 0, a = 255;
};

struct ImageWriter {
    std::vector<uint8_t> bytes;
    static void write(void *user, void *data, int size) {
        auto &out = static_cast<ImageWriter *>(user)->bytes;
        const auto *first = static_cast<const uint8_t *>(data);
        out.insert(out.end(), first, first + size);
    }
};

std::string base64(const std::vector<uint8_t> &bytes) {
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const uint32_t a = bytes[i];
        const uint32_t b = i + 1 < bytes.size() ? bytes[i + 1] : 0;
        const uint32_t c = i + 2 < bytes.size() ? bytes[i + 2] : 0;
        const uint32_t word = (a << 16) | (b << 8) | c;
        out.push_back(alphabet[(word >> 18) & 63]);
        out.push_back(alphabet[(word >> 12) & 63]);
        out.push_back(i + 1 < bytes.size() ? alphabet[(word >> 6) & 63] : '=');
        out.push_back(i + 2 < bytes.size() ? alphabet[word & 63] : '=');
    }
    return out;
}

void setPixel(std::vector<Pixel> &pixels, unsigned x, unsigned y, const Pixel &value) {
    if (x < kSize && y < kSize)
        pixels[static_cast<size_t>(y) * kSize + x] = value;
}

void drawTile(const std::vector<PreviewFace> &faces, unsigned tileX, unsigned tileY,
              std::vector<Pixel> &pixels, std::vector<float> &depth) {
    if (faces.empty())
        return;
    float minX = std::numeric_limits<float>::max(), maxX = -minX;
    float minY = std::numeric_limits<float>::max(), maxY = -minY;
    for (const auto &face : faces) {
        for (const auto &p : {face.a, face.b, face.c}) {
            minX = (std::min)(minX, p.x);
            maxX = (std::max)(maxX, p.x);
            minY = (std::min)(minY, p.y);
            maxY = (std::max)(maxY, p.y);
        }
    }
    const float width = (std::max)(maxX - minX, 1.e-5f);
    const float height = (std::max)(maxY - minY, 1.e-5f);
    const float scale = 0.88f * static_cast<float>(kTile) / (std::max)(width, height);
    const float cx = (minX + maxX) * .5f, cy = (minY + maxY) * .5f;
    auto project = [&](Kit::Point p) {
        return std::array<float, 3>{tileX * kTile + kTile * .5f + (p.x - cx) * scale,
                                    tileY * kTile + kTile * .5f - (p.y - cy) * scale, p.z};
    };
    for (const auto &face : faces) {
        const auto a = project(face.a), b = project(face.b), c = project(face.c);
        const float area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (std::abs(area) < 1.e-6f)
            continue;
        const unsigned left =
            static_cast<unsigned>((std::max)(0.f, std::floor((std::min)({a[0], b[0], c[0]}))));
        const unsigned right = static_cast<unsigned>(
            (std::min)(float(kSize - 1), std::ceil((std::max)({a[0], b[0], c[0]}))));
        const unsigned top =
            static_cast<unsigned>((std::max)(0.f, std::floor((std::min)({a[1], b[1], c[1]}))));
        const unsigned bottom = static_cast<unsigned>(
            (std::min)(float(kSize - 1), std::ceil((std::max)({a[1], b[1], c[1]}))));
        if (left > right || top > bottom)
            continue;
        const float inv = 1.f / area;
        for (unsigned y = top; y <= bottom; ++y)
            for (unsigned x = left; x <= right; ++x) {
                const float px = x + .5f, py = y + .5f;
                const float u = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) * inv;
                const float v = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) * inv;
                const float w = 1.f - u - v;
                if (u < 0 || v < 0 || w < 0)
                    continue;
                const size_t pixelIndex = static_cast<size_t>(y) * kSize + x;
                const float z = u * a[2] + v * b[2] + w * c[2];
                if (z <= depth[pixelIndex])
                    continue;
                const auto colour = Pixel{
                    static_cast<uint8_t>(std::clamp(face.colour[0], 0.f, 1.f) * 255.f + .5f),
                    static_cast<uint8_t>(std::clamp(face.colour[1], 0.f, 1.f) * 255.f + .5f),
                    static_cast<uint8_t>(std::clamp(face.colour[2], 0.f, 1.f) * 255.f + .5f), 255};
                depth[pixelIndex] = z;
                setPixel(pixels, x, y, colour);
            }
    }
}

} // namespace

bool previewSheet(const Draft &draft, unsigned level, const std::string &clip, unsigned frame,
                  std::string &pngBase64, std::string &error) {
    error.clear();
    pngBase64.clear();
    if (level >= draft.source.levels.size()) {
        error = "preview.level";
        return false;
    }
    std::vector<Pixel> pixels(static_cast<size_t>(kSize) * kSize, {24, 27, 32, 255});
    std::vector<float> depth(static_cast<size_t>(kSize) * kSize,
                             -std::numeric_limits<float>::infinity());
    const std::array<float, 4> yaws{0.f, kPi * .5f, 0.f, kPi * .5f};
    const std::array<float, 4> elevations{.2f, .2f, 1.35f, .2f};
    std::array<std::string, 4> clips{clip, clip, clip, "walk"};
    auto walk = std::find_if(draft.source.clips.begin(), draft.source.clips.end(),
                             [](const ClipTrack &track) { return track.clip == Clip::Walk; });
    if (walk == draft.source.clips.end()) {
        auto swim = std::find_if(draft.source.clips.begin(), draft.source.clips.end(),
                                 [](const ClipTrack &track) { return track.clip == Clip::Swim; });
        clips[3] = swim != draft.source.clips.end() ? "swim" : clip;
    }
    for (unsigned tile = 0; tile < 4; ++tile) {
        unsigned selectedFrame = frame;
        auto it = std::find_if(draft.source.clips.begin(), draft.source.clips.end(),
                               [&](const ClipTrack &track) {
                                   return clips[tile] == clipNames[static_cast<size_t>(track.clip)];
                               });
        if (it == draft.source.clips.end()) {
            if (tile == 3) {
                error = "preview.walk: unavailable";
                return false;
            }
            error = "preview.clip: unavailable";
            return false;
        }
        if (selectedFrame >= it->frames && tile != 3) {
            error = "preview.frame: out of range";
            return false;
        }
        if (tile == 3)
            selectedFrame = it->frames / 4;
        std::vector<PreviewFace> faces;
        const auto result = previewFrame(draft, level, clips[tile], selectedFrame, yaws[tile],
                                         faces, elevations[tile]);
        if (!result) {
            error = result.error;
            return false;
        }
        drawTile(faces, tile & 1u, tile >> 1u, pixels, depth);
    }
    ImageWriter writer;
    if (!stbi_write_png_to_func(ImageWriter::write, &writer, kSize, kSize, 4, pixels.data(),
                                static_cast<int>(kSize * sizeof(Pixel)))) {
        error = "preview.png";
        return false;
    }
    pngBase64 = base64(writer.bytes);
    return !pngBase64.empty();
}

} // namespace Fauna::Authoring
