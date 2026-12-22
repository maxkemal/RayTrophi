// The tool samples the completed live atlas only. Dabs belong to the recipe,
// never the shared material or the in-flight preview cache.
struct PlantTextureBrush {
    SDL_Renderer* owner = nullptr;
    SDL_Texture* texture = nullptr;
    int size = 0;
    int slot = 0;
    int uploadedSlot = -1;
    uint64_t uploadedRevision = 0;
    uint64_t strokeRevision = 0;
    float rgb[3] = {0.53f, 0.32f, 0.14f};
    float radius = 0.035f;
    float opacity = 0.8f;
    float falloff = 0.65f;
    float spacing = 0.5f;
    json stroke = json::array();

#include "PlantTextureLayers.h"

    void release() {
        if (texture && renderer == owner) {
            SDL_DestroyTexture(texture);
        }
        owner = nullptr;
        texture = nullptr;
        draggingSurface = false;
        trail.clear();
        stroke.clear();
    }

    void commit(json dabs, const std::string& gesture = {}) {
        auto next = state.values;
        if (dabs.empty()) {
            next.erase("texturePaint");
        } else {
            next["texturePaint"] = std::move(dabs);
        }
        json result;
        const auto status = rtapi::vegetationDraft(
            {{"action", "set"}, {"revision", state.draft.revision},
             {"gesture", gesture}, {"parameters", next}}, result);
        if (!status.ok) {
            report(status, {});
        }
    }

    bool upload(const Vegetation::Image& map) {
        if (!renderer || !map.size || map.rgba.size() != size_t(map.size) * map.size * 4) {
            return false;
        }
        if (!texture || size != int(map.size) || owner != renderer) {
            release();
            size = int(map.size);
            owner = renderer;
            texture = SDL_CreateTexture(owner, SDL_PIXELFORMAT_RGBA32,
                                        SDL_TEXTUREACCESS_STATIC, size, size);
            if (!texture) {
                return false;
            }
            SDL_SetTextureBlendMode(texture, SDL_BLENDMODE_BLEND);
            uploadedSlot = -1;
        }
        if (uploadedSlot != slot || uploadedRevision != state.draft.revision) {
            if (SDL_UpdateTexture(texture, nullptr, map.rgba.data(), size * 4)) {
                return false;
            }
            uploadedSlot = slot;
            uploadedRevision = state.draft.revision;
        }
        return true;
    }

    void draw() {
        if (!supportsBranches() || !ImGui::CollapsingHeader("Paint bark and leaves")) {
            stroke.clear();
            return;
        }
        ImGui::PushID("atlasBrush");
        controls();
        ImGui::PopID();
    }

    void controls() {
        if (ImGui::Checkbox("Paint on 3D mesh", &surfaceMode)) {
            stroke.clear();
            draggingSurface = false;
        }
        auto list = layers();
        if (!layerTools(list)) {
            return;
        }
        panelFrame = ImGui::GetFrameCount();
        const auto total = dabCount(list);
        auto& dabs = list[selected]["dabs"];
        ImGui::RadioButton("Bark", &slot, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Leaves", &slot, 1);
        const char* name = slot == 0 ? "bark" : "leaf";
        ImGui::TextWrapped("Shared UVs repeat paint on matching surfaces.");
        if (ImGui::Button("Use Mesh Paint brush", ImVec2(-1, 0))) {
            json settings;
            const auto status = rtapi::vegetationDraft({{"action", "mesh_brush"}}, settings);
            if (status.ok) {
                for (int i = 0; i < 3; ++i) {
                    rgb[i] = settings["rgb"][i].get<float>();
                }
                radius = settings["radius"].get<float>();
                opacity = settings["opacity"].get<float>();
                falloff = settings["falloff"].get<float>();
                spacing = settings["spacing"].get<float>();
            } else {
                report(status, {});
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Copy color, radius, strength x flow, spacing and falloff. "
                              "Uses a round brush on the plant atlas.");
        }
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##falloff", &falloff, 0, 1, "Falloff %.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##spacing", &spacing, 0.05f, 1, "Spacing %.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(-1);
        ImGui::ColorEdit3("##Color", rgb, ImGuiColorEditFlags_NoLabel);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##radius", &radius, 0.002f, 0.125f, "Radius %.3f",
                           ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##opacity", &opacity, 0.01f, 1, "Opacity %.2f",
                           ImGuiSliderFlags_AlwaysClamp);
        ImGui::TextDisabled("%zu / 512 dabs", total + stroke.size());
        if (ImGui::SmallButton("Clear selected map in layer")) {
            json keep = json::array();
            for (const auto& dab : dabs) {
                if (dab.at("slot") != name) {
                    keep.push_back(dab);
                }
            }
            stroke.clear();
            if (keep.size() != dabs.size()) {
                dabs = std::move(keep);
                saveLayers(std::move(list));
            }
            return;
        }
        if (total + stroke.size() >= 512) {
            ImGui::TextWrapped("Dab limit reached. Undo a stroke or clear a map.");
        }
        if (!ready()) {
            stroke.clear();
            ImGui::TextWrapped("Use the live mesh preview and wait for it to finish.");
            return;
        }
        if (surfaceMode) {
            ImGui::TextWrapped("Drag on the live mesh to paint bark or leaves. Shift + drag orbits. "
                               "Release to apply. Esc cancels. Radius is in UV units.");
            return;
        }
        const auto& materials = live.b.cache.plant.materials;
        const auto target = slot ? Vegetation::Slot::Leaf : Vegetation::Slot::Bark;
        const auto it = std::find_if(materials.begin(), materials.end(),
            [&](const auto& mat) { return mat.slot == target; });
        if (it == materials.end() || !upload(it->albedo)) {
            ImGui::TextWrapped("No map available. Check foliage, season and preview.");
            return;
        }
        const auto origin = ImGui::GetCursorScreenPos();
        const float side = std::max(1.f, ImGui::GetContentRegionAvail().x);
        const ImVec2 end(origin.x + side, origin.y + side);
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(origin, end, ImGui::GetColorU32(ImGuiCol_FrameBg));
        draw->AddImage((ImTextureID)(intptr_t)texture, origin, end);
        ImGui::InvisibleButton("##PaintMap", {side, side});
        const auto mouse = ImGui::GetMousePos();
        if (ImGui::IsItemActivated()) {
            strokeRevision = state.draft.revision;
            stroke.clear();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape) || strokeRevision != state.draft.revision) {
            stroke.clear();
            strokeRevision = UINT64_MAX;
        }
        if (ImGui::IsItemHovered()) {
            draw->AddCircle(mouse, radius * side, IM_COL32_WHITE);
        }
        if (ImGui::IsItemActive() && ImGui::IsItemHovered() &&
            state.draft.revision == strokeRevision) {
            const float u = std::clamp((mouse.x - origin.x) / side, 0.f, 1.f);
            const float v = std::clamp((mouse.y - origin.y) / side, 0.f, 1.f);
            const float x = stroke.empty() ? u : stroke.back()["u"].get<float>();
            const float y = stroke.empty() ? v : stroke.back()["v"].get<float>();
            const float distance = std::hypot(x - u, y - v);
            if (stroke.empty() || distance >= radius * spacing) {
                const int count = std::max(1, int(std::ceil(distance / (radius * spacing))));
                for (int i = 1; i <= count && stroke.size() + total < 512; ++i) {
                    const float t = float(i) / count;
                    stroke.push_back({{"slot", name}, {"rgb", {rgb[0], rgb[1], rgb[2]}},
                                      {"radius", double(radius)}, {"opacity", opacity},
                                      {"falloff", falloff},
                                      {"u", std::lerp(x, u, t)}, {"v", std::lerp(y, v, t)}});
                }
            }
        }
        draw->PushClipRect(origin, end, true);
        for (const auto& dab : stroke) {
            const ImVec2 p(origin.x + side * dab["u"].get<float>(),
                           origin.y + side * dab["v"].get<float>());
            draw->AddCircleFilled(p, radius * side,
                ImGui::GetColorU32(ImVec4(rgb[0], rgb[1], rgb[2], opacity)));
        }
        draw->PopClipRect();
        if (ImGui::IsItemDeactivated() && !stroke.empty()) {
            for (const auto& dab : stroke) {
                dabs.push_back(dab);
            }
            stroke.clear();
            saveLayers(std::move(list));
        }
        ImGui::TextDisabled("Release to apply. Esc cancels.");
    }
};
static PlantTextureBrush textureBrush;

bool capturePaintSurface() {
    return textureBrush.activeSurface();
}

bool paintPreviewInput(ImVec2 origin, float side) {
    return textureBrush.surfaceInput(origin, side);
}
