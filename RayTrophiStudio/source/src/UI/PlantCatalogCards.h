#pragma once

// Shared vegetation.build preview, with one worker for visible cards only.
// Retain small textures, never the per-species mesh or a GLB.
struct CatalogCards {
    static constexpr int side = 128;
    using Pixels = std::vector<uint8_t>;
    std::vector<std::pair<std::string, SDL_Texture*>> images;
    SDL_Renderer* owner = nullptr;
    std::string pending;
    std::atomic<bool> stop{false};
    std::future<Pixels> job;

    static Pixels thumbnail(const std::string& species, std::atomic<bool>& cancel) {
        constexpr int size = Vegetation::PreviewCache::rasterSize;
        constexpr int scale = size / side;
        static_assert(size % side == 0);
        Vegetation::PreviewCache cache;
        json result;
        const json request = {{"species", species}, {"save", false},
                              {"preview", {{"yaw", 30.0f}}}};
        if (!rtapi::vegetationBuild(request, result, &cancel, &cache).ok ||
            cancel || cache.rgb.size() != size * size * 3u) {
            return {};
        }
        Pixels pixels(side * side * 3);
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                int sum[3] = {};
                for (int j = 0; j < scale; ++j) {
                    for (int i = 0; i < scale; ++i) {
                        const int p = ((y * scale + j) * size + x * scale + i) * 3;
                        for (int c = 0; c < 3; ++c) {
                            sum[c] += cache.rgb[p + c];
                        }
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    pixels[(y * side + x) * 3 + c] = uint8_t(sum[c] / (scale * scale));
                }
            }
        }
        return pixels;
    }

    void update(bool visible) {
        if (!visible || renderer != owner) {
            stop = true;
            for (const auto& entry : images) {
                if (entry.second && owner == renderer) {
                    SDL_DestroyTexture(entry.second);
                }
            }
            images.clear();
            owner = renderer;
        }
        if (!job.valid() || job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return;
        }
        auto pixels = job.get();
        if (stop || !renderer) {
            return;
        }
        SDL_Texture* texture = nullptr;
        if (!pixels.empty()) {
            texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24,
                                        SDL_TEXTUREACCESS_STATIC, side, side);
            if (texture && SDL_UpdateTexture(texture, nullptr, pixels.data(), side * 3)) {
                SDL_DestroyTexture(texture);
                texture = nullptr;
            }
        }
        images.emplace_back(pending, texture);
    }

    SDL_Texture* find(const std::string& species) {
        for (const auto& entry : images) {
            if (entry.first == species) {
                return entry.second;
            }
        }
        if (renderer && owner == renderer && !job.valid() && !running.valid() &&
            !live.job.valid() && !state.draft.busy) {
            pending = species;
            stop = false;
            job = std::async(std::launch::async, [this, species] {
                try {
                    return thumbnail(species, stop);
                } catch (const std::exception&) {
                    return Pixels{};
                }
            });
        }
        return nullptr;
    }
};

CatalogCards catalogCards;
