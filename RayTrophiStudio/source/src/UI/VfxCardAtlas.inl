// Studio only. SDL releases its textures when the UI renderer is destroyed.
#include <SDL.h>
#include "Game/VfxAsset.h"
#include "stb_image.h"
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

extern SDL_Renderer* renderer;

namespace VfxLibraryUI {
namespace {
struct CardAtlas {
    using Document = nlohmann::json;
    struct PreviewFrame {
        int width = 0;
        int height = 0;
        std::vector<stbi_uc> rgba;
    };
    Document rows;
    SDL_Renderer* owner = nullptr;
    SDL_Texture* texture = nullptr;
    struct DynamicPreview {
        const PreviewFrame* source = nullptr;
        SDL_Texture* texture = nullptr;
    };
    mutable std::vector<DynamicPreview> dynamicPreviews;

    bool load(const std::filesystem::path& folder) {
        std::ifstream input(folder / "cards.json");
        if (!input) {
            return false;
        }
        const auto data = Document::parse(input, nullptr, false);
        if (!data.is_object() || !data.contains("version") || data["version"] != 1 ||
            !data.contains("cards") || !data["cards"].is_array() || data["cards"].empty() ||
            data["cards"].size() > 128 || !data.contains("png_bytes")) {
            return false;
        }
        for (const auto& row : data["cards"]) {
            if (!row.contains("action") || !row["action"].is_object() ||
                !row.contains("poster") || !row["poster"].is_number_integer() ||
                row["poster"] < 0 || row["poster"] > 2) {
                return false;
            }
        }
        std::ifstream file(folder / "cards.png", std::ios::binary | std::ios::ate);
        const auto length = static_cast<std::streamoff>(file.tellg());
        if (length <= 0 || length > 16 * 1024 * 1024 || data["png_bytes"] != length) {
            return false;
        }
        std::vector<stbi_uc> bytes(static_cast<size_t>(length));
        if (!file.seekg(0).read(reinterpret_cast<char*>(bytes.data()), length)) {
            return false;
        }
        int width = 0;
        int height = 0;
        const int size = static_cast<int>(length);
        if (!stbi_info_from_memory(bytes.data(), size, &width, &height, nullptr) ||
            width != 576 || height != 108 * static_cast<int>(data["cards"].size())) {
            return false;
        }
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load_from_memory(bytes.data(), size, &width, &height, nullptr, 4),
            stbi_image_free);
        if (!pixels) {
            return false;
        }
        auto* image = SDL_CreateTexture(owner, SDL_PIXELFORMAT_RGBA32,
                                        SDL_TEXTUREACCESS_STATIC, width, height);
        if (!image || SDL_UpdateTexture(image, nullptr, pixels.get(), width * 4) != 0) {
            SDL_DestroyTexture(image);
            return false;
        }
        SDL_SetTextureScaleMode(image, SDL_ScaleModeLinear);
        texture = image;
        rows = data["cards"];
        return true;
    }

    void prepare() {
        if (owner == renderer) {
            return;
        }
        owner = renderer;
        texture = nullptr;
        rows.clear();
        dynamicPreviews.clear();
        if (!owner) {
            return;
        }
        const std::filesystem::path folder("assets/ui/vfx");
        std::unique_ptr<char, decltype(&SDL_free)> base(SDL_GetBasePath(), SDL_free);
        if (base) {
            const std::string_view utf8(base.get());
            const std::filesystem::path exe(std::u8string(utf8.begin(), utf8.end()));
            if (load(exe / "../../RayTrophiStudio" / folder) || load(exe / folder)) {
                return;
            }
        }
        if (!load(folder)) {
            load("RayTrophiStudio" / folder);
        }
    }

    int find(const Document& action) const {
        for (size_t row = 0; row < rows.size(); ++row) {
            if (rows[row]["action"] == action) {
                return static_cast<int>(row);
            }
        }
        return -1;
    }

    bool draw(int row, ImVec2 pos, float width, float height, bool animate) const {
        if (!texture || row < 0 || row >= static_cast<int>(rows.size())) {
            return false;
        }
        const auto start = ImGui::GetID("##cycle");
        auto* state = ImGui::GetStateStorage();
        const float now = static_cast<float>(ImGui::GetTime());
        int frame = rows[row]["poster"].get<int>();
        if (animate) {
            const float since = state->GetFloat(start, -1.f);
            if (since < 0.f) {
                state->SetFloat(start, now);
                frame = 0;
            } else {
                frame = static_cast<int>((now - since) / .45f) % 3;
            }
        } else if (state->GetFloat(start, -1.f) >= 0.f) {
            state->SetFloat(start, -1.f);
        }
        auto* list = ImGui::GetWindowDrawList();
        list->AddRectFilled(pos, {pos.x + width, pos.y + height}, IM_COL32(25, 28, 32, 255));
        const float w = (std::min)(width, height * 16.f / 9.f);
        const float h = w * 9.f / 16.f;
        const float x = pos.x + (width - w) * .5f;
        const float y = pos.y + (height - h) * .5f;
        const float total = 108.f * static_cast<float>(rows.size());
        list->AddImage((ImTextureID)(intptr_t)texture, {x, y}, {x + w, y + h},
                       {(192.f * frame + .5f) / 576.f, (108.f * row + .5f) / total},
                       {(192.f * frame + 191.5f) / 576.f, (108.f * row + 107.5f) / total});
        return true;
    }

    void discard(const std::array<PreviewFrame, 3>& frames) {
        for (const auto& frame : frames) {
            for (auto it = dynamicPreviews.begin(); it != dynamicPreviews.end();) {
                if (it->source == &frame) {
                    SDL_DestroyTexture(it->texture);
                    it = dynamicPreviews.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    bool drawFrames(const std::array<PreviewFrame, 3>& frames, ImVec2 pos, float width,
                    float height, bool animate) const {
        const int frame = animate ? (static_cast<int>(ImGui::GetTime() / .45f) % 3) : 0;
        const auto& image = frames[frame];
        if (image.width <= 0 || image.height <= 0 ||
            image.rgba.size() != static_cast<size_t>(image.width) * image.height * 4) {
            return false;
        }
        auto found = std::find_if(dynamicPreviews.begin(), dynamicPreviews.end(),
            [&](const DynamicPreview& item) { return item.source == &image; });
        if (found == dynamicPreviews.end()) {
            auto* texture = SDL_CreateTexture(owner, SDL_PIXELFORMAT_RGBA32,
                                              SDL_TEXTUREACCESS_STATIC, image.width, image.height);
            if (!texture || SDL_UpdateTexture(texture, nullptr, image.rgba.data(), image.width * 4) != 0) {
                SDL_DestroyTexture(texture);
                return false;
            }
            SDL_SetTextureScaleMode(texture, SDL_ScaleModeLinear);
            dynamicPreviews.push_back({&image, texture});
            found = std::prev(dynamicPreviews.end());
        }
        auto* list = ImGui::GetWindowDrawList();
        list->AddRectFilled(pos, {pos.x + width, pos.y + height}, IM_COL32(25, 28, 32, 255));
        const float w = (std::min)(width, height * 16.f / 9.f);
        const float h = w * 9.f / 16.f;
        const float x = pos.x + (width - w) * .5f;
        const float y = pos.y + (height - h) * .5f;
        list->AddImage((ImTextureID)(intptr_t)found->texture, {x, y}, {x + w, y + h});
        return true;
    }
};

CardAtlas cardAtlas;
} // namespace
} // namespace VfxLibraryUI
