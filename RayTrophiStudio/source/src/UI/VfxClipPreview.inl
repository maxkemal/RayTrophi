// Orthographic projection of the recorded samples. No scene or transport mutation.
float unpackClipHalf(const uint8_t* p) {
    const int bits = p[0] | (int(p[1]) << 8);
    const int exponent = (bits >> 10) & 31;
    const int mantissa = (bits & 1023) + (exponent ? 1024 : 0);
    return std::ldexp(float(bits & 32768 ? -mantissa : mantissa),
                      (exponent ? exponent : 1) - 25);
}

void projectClipFrame(CardAtlas::PreviewFrame& image, const Game::TransientVfx::Asset& clip,
                      size_t sample) {
    constexpr int w = 192, h = 108;
    if (image.rgba.empty()) {
        image.width = w;
        image.height = h;
        image.rgba.resize(w * h * 4);
        for (int i = 0; i < w * h; ++i) {
            image.rgba[4 * i] = 14;
            image.rgba[4 * i + 1] = 19;
            image.rgba[4 * i + 2] = 27;
            image.rgba[4 * i + 3] = 255;
        }
    }
    const auto paint = [&](float x, float y, float opacity, Color color, int size) {
        const int u = int(w / 2 + x * 49), v = int(h / 2 - y * 49);
        for (int b = v - size; b <= v + size; ++b) {
            for (int a = u - size; a <= u + size; ++a) {
                if (a < 0 || b < 0 || a >= w || b >= h) {
                    continue;
                }
                auto* pixel = image.rgba.data() + 4 * (a + w * b);
                for (int k = 0; k < 3; ++k) {
                    pixel[k] = uint8_t(pixel[k] + (color[k] - pixel[k]) * opacity);
                }
            }
        }
    };
    const int edge = int(clip.edge);
    const auto* data = clip.data.data() + sample * edge * edge * 8;
    if (clip.format == 2) {
        for (int i = 0; i < edge * edge / 2; ++i) {
            const auto* point = data + i * 16;
            if (unpackClipHalf(point + 6) > 0) {
                paint(unpackClipHalf(point), unpackClipHalf(point + 2), .8f,
                      {224, 172, 104}, 1);
            }
        }
        return;
    }
    const bool water = clip.format == 3;
    const int side = water ? 32 : edge / 2;
    const int columns = edge / side;
    for (int z = 0; z < 2 * columns * columns; ++z) {
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const int at = x + side * (z % columns) + edge * (y + side * (z / columns));
                const auto* cell = data + 4 * at;
                if (!cell[0]) {
                    continue;
                }
                float hot = (std::min)(1.f, float(cell[1] + cell[2]) / cell[0]);
                const Color color = water ? Color{48.f + 180 * hot, 149.f + 90 * hot, 240.f} :
                    Color{151.f + 104 * hot, 159.f - 35 * hot, 174.f - 137 * hot};
                paint(2.f * (x + .5f) / side - 1, 2.f * (y + .5f) / side - 1,
                      (std::min)(1.f, cell[0] / 110.f), color, water ? 2 : 1);
            }
        }
    }
}

void refreshClipPreview(const Card& card) {
    if (card.clips.empty() || ImGui::GetTime() < card.nextCheck) {
        return;
    }
    card.nextCheck = ImGui::GetTime() + 1.;
    const auto project = rtapi::currentProjectPath();
    if (project.empty()) {
        return;
    }
    namespace fs = std::filesystem;
    const auto root = AppRuntime::projectPathFromUtf8(project).parent_path();
    std::string stamp = project;
    for (const auto& path : card.clips) {
        std::error_code ec;
        const auto time = fs::last_write_time(root / path, ec);
        stamp += path + std::to_string(time.time_since_epoch().count());
    }
    if (stamp == card.stamp) {
        return;
    }
    card.stamp = stamp;
    std::string key = "clip-projection-v1:" + card.preset.dump();
    std::array<CardAtlas::PreviewFrame, 3> frames{};
    for (const auto& path : card.clips) {
        std::shared_ptr<const Game::TransientVfx::Asset> clip;
        if (Game::TransientVfx::openAsset(path, clip, true) || clip->stream ||
            clip->format == 1) {
            key = "unavailable";
            frames = {};
            break;
        }
        key += ":" + std::to_string(clip->crc);
        for (size_t i = 0; i < frames.size(); ++i) {
            const size_t sample = ((clip->frames - 1) * (1 + i * 3) + 4) / 8;
            projectClipFrame(frames[i], *clip, sample);
        }
    }
    if (card.previewKey != key) {
        cardAtlas.discard(card.previewFrames);
        card.previewFrames = std::move(frames);
        card.previewKey = std::move(key);
    }
}
