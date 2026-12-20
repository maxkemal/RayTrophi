// Included by GameToolsUI.cpp. Only the selected card starts a real preview.
namespace VfxLibraryUI {
namespace {
using Json = nlohmann::json;
using Color = std::array<float, 3>;

struct Card {
    std::string id;
    std::string title;
    std::string category;
    std::string subcategory;
    bool placeable = true;
    int atlasRow = -1;
    std::string caption;

    std::string source() const {
        return category == "Project" ? "project" : "builtin";
    }

    std::string key() const {
        return source() + ":" + id;
    }
    std::string description;
    std::string kind;
    std::string search;
    Json preset;
    int count = 0;
    float duration = 0.f;
    std::vector<std::string> clips;
    mutable std::string stamp, previewKey;
    mutable double nextCheck = 0;
    mutable std::array<CardAtlas::PreviewFrame, 3> previewFrames{};
};

#include "VfxClipPreview.inl"

std::string lower(std::string value) {
    for (auto& c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

Card makeCard(std::string id, std::string title, std::string category, const Json& preset) {
    Card card;
    card.id = id;
    card.title = title;
    card.category = category;
    card.caption = title;
    if (category != "Project" && id.size() > 3 && id.compare(id.size() - 3, 3, "_v2") == 0) {
        const auto split = title.find(" - ");
        if (split != std::string::npos) {
            card.caption = title.substr(split + 3) + "  V2";
        }
    }
    if (preset.contains("description") && preset.at("description").is_string()) {
        card.description = preset.at("description").get<std::string>();
    }
    card.preset = preset;
    const auto& action = preset.at("actions").at(0);
    card.atlasRow = cardAtlas.find(action);
    const auto inspect = [&](const Json& child) {
        const auto kind = child.at("kind").get<std::string>();
        if (child.contains("cache_asset")) {
            card.clips.push_back(child.at("cache_asset").get<std::string>());
        }
        if (kind == "plasma") {
            card.placeable = false;
        }
        if (!card.count++) {
            card.kind = kind;
        }
        card.search += " " + kind;
        const float duration = child.value("duration_s", Game::TransientVfx::defaults(kind).duration);
        card.duration = (std::max)(card.duration, child.value("delay_s", 0.f) + duration);
    };
    if (action.at("kind") == "layers") {
        for (const auto& layer : action.at("layers")) {
            inspect(layer.at("action"));
        }
    } else {
        inspect(action);
    }
    card.search = lower(id + " " + title + " " + card.caption + " " + category + " " +
                        card.description + card.search);
    return card;
}

struct Browser {
    std::vector<Card> stock;
    std::vector<Card> saved;
    Json previous;
    std::string project;
    std::string selected;
    std::string message;
    char search[96]{};
    std::string category = "All";
    std::string subcategory;
    std::map<std::string, std::map<std::string, int>> categories;
    std::vector<std::string> recent;
    bool reveal = false;

    void clearSaved() {
        for (const auto& card : saved) {
            cardAtlas.discard(card.previewFrames);
        }
        saved.clear();
    }

    void selectCapturedProject(const Json& capture) {
        if (!capture.is_object() || !capture.contains("id") || !capture.at("id").is_string()) {
            return;
        }
        const auto id = capture.at("id").get<std::string>();
        search[0] = 0;
        selected = "project:" + id;
        reveal = true;
        category = "Project";
        subcategory.clear();
        message.clear();
    }

    void remember(const Card& card) {
        const auto key = card.key();
        recent.erase(std::remove(recent.begin(), recent.end(), key), recent.end());
        recent.insert(recent.begin(), key);
        if (recent.size() > 16) {
            recent.pop_back();
        }
    }

    void navigation(bool compact) {
        const auto choose = [&](const std::string& group, const std::string& sub = "") {
            if (ImGui::Selectable((sub.empty() ? group : sub).c_str(),
                                  category == group && subcategory == sub)) {
                category = group;
                subcategory = sub;
            }
        };
        choose("All");
        if (cardAtlas.texture) {
            choose("Rendered");
        }
        choose("Favorites");
        choose("Recently used");
        choose("Project");
        ImGui::Separator();
        for (const auto& group : categories) {
            ImGui::PushID(group.first.c_str());
            if (compact) {
                choose(group.first);
                ImGui::Indent();
                for (const auto& sub : group.second) {
                    choose(group.first, sub.first);
                }
                ImGui::Unindent();
            } else {
                auto flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
                if (category == group.first && subcategory.empty()) {
                    flags |= ImGuiTreeNodeFlags_Selected;
                }
                const bool open = ImGui::TreeNodeEx(group.first.c_str(), flags);
                if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
                    category = group.first;
                    subcategory.clear();
                }
                if (open) {
                    for (const auto& sub : group.second) {
                        choose(group.first, sub.first);
                    }
                    ImGui::TreePop();
                }
            }
            ImGui::PopID();
        }
    }

    void refresh(const std::string& path) {
        if (cardAtlas.owner != renderer) {
            cardAtlas.prepare();
            stock.clear();
            categories.clear();
            previous = nullptr;
        }
        if (path != project) {
            selected.clear();
            recent.clear();
            message.clear();
            project = path;
            previous = nullptr;
            clearSaved();
        }
        if (stock.empty()) {
            Json result;
            const auto status = rtapi::gameEffectsCommand("library", Json::object(), result);
            if (!status.ok) {
                message = status.error;
                return;
            }
            for (const auto& item : result.at("items")) {
                // Keep legacy IDs resolvable for existing actors and project files.
                static constexpr std::array<std::string_view, 6> hidden = {
                    "candle_wick", "kiln_pulse", "wheel_hit",
                    "vault_drop", "pipe_burst", "glass_snap"
                };
                const auto& id = item.at("id").get_ref<const std::string&>();
                if (std::find(hidden.begin(), hidden.end(), std::string_view(id)) != hidden.end()) {
                    continue;
                }
                stock.push_back(makeCard(id,
                                         item.at("title").get<std::string>(),
                                         item.at("category").get<std::string>(), item.at("preset")));
                auto& card = stock.back();
                card.subcategory = item.at("subcategory").get<std::string>();
                card.search += " " + lower(card.subcategory);
                ++categories[card.category][card.subcategory];
            }
            std::stable_sort(stock.begin(), stock.end(), [](const Card& a, const Card& b) {
                if (a.atlasRow < 0 || b.atlasRow < 0) {
                    return a.atlasRow >= 0 && b.atlasRow < 0;
                }
                return a.atlasRow < b.atlasRow;
            });
            message.clear();
        }
        const auto& effects = Game::authoredEffects();
        if (previous == effects) {
            return;
        }
        previous = effects;
        clearSaved();
        for (const auto& item : effects.items()) {
            const auto& actions = item.value().at("actions");
            if (actions.size() == 1 && actions.front().at("type") == "vfx.spawn") {
                saved.push_back(makeCard(item.key(), item.key(), "Project", item.value()));
            }
        }
    }

    void preview(const Card& card, UIContext& context) {
        if (!context.scene.camera) {
            message = "Select a scene camera to preview.";
            return;
        }
        const auto& camera = *context.scene.camera;
        const auto point = camera.lookfrom + (camera.lookat - camera.lookfrom).normalize() * 3.f;
        Json config = {{"action", card.preset.at("actions").front()}};
        if (config.at("action").at("kind") == "layers") {
            config["origin"] = {point.x, point.y, point.z};
        } else {
            // Group single effects as well, so a new card replaces the previous preview.
            Json layer = {{"action", config.at("action")}};
            layer["action"]["position"] = "$position";
            config["action"] = {{"type", "vfx.spawn"}, {"kind", "layers"},
                                {"layers", Json::array({layer})}};
            config["origin"] = {point.x, point.y, point.z};
        }
        Json result;
        const auto status = rtapi::gameEffectsCommand("preview", config, result);
        message = status.ok ? "" : status.error;
    }

};

void draw() {
    static Browser browser;
    auto* context = rtapi::boundContext();
    if (!context) {
        return;
    }
    browser.refresh(context->active_model_path);
    if (!capturedCardPreview.is_null()) {
        if (capturedCardPreview.value("project", "") == rtapi::currentProjectPath()) {
            browser.selectCapturedProject(capturedCardPreview);
        }
        capturedCardPreview = nullptr;
    }
    const float unit = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const bool compact = width < 52.f * unit;
    if (!compact) {
        if (ImGui::BeginChild("##vfxTree", ImVec2(12.f * unit, 0.f))) {
            browser.navigation(false);
        }
        ImGui::EndChild();
        ImGui::SameLine();
    }
    if (!ImGui::BeginChild("##vfxShelf", ImVec2(0.f, 0.f))) {
        ImGui::EndChild();
        return;
    }
    if (compact) {
        const auto path = browser.category + (browser.subcategory.empty() ? "" :
                                              " / " + browser.subcategory);
        ImGui::SetNextItemWidth(width < 26.f * unit ? -1.f : 12.f * unit);
        if (ImGui::BeginCombo("##category", path.c_str())) {
            browser.navigation(true);
            ImGui::EndCombo();
        }
        if (width >= 26.f * unit) {
            ImGui::SameLine();
        }
    }
    ImGui::SetNextItemWidth(compact ? -1.f : 11.f * unit);
    ImGui::InputTextWithHint("##search", "Search VFX", browser.search, sizeof(browser.search));
    const auto query = lower(browser.search);
    const auto favorites = Game::VfxActors::document().at("favorites");
    const auto favorite = [&](const Card& card) {
        return std::find(favorites.begin(), favorites.end(), card.key()) != favorites.end();
    };
    std::vector<const Card*> cards;
    const Card* selected = nullptr;
    for (const auto* collection : {&browser.stock, &browser.saved}) {
        for (const auto& card : *collection) {
            const bool match = browser.category == "All" ||
                (browser.category == "Rendered" && card.atlasRow >= 0) ||
                (browser.category == "Favorites" && favorite(card)) ||
                (browser.category == "Recently used" &&
                 std::find(browser.recent.begin(), browser.recent.end(), card.key()) !=
                    browser.recent.end()) ||
                (browser.category == card.category && (browser.subcategory.empty() ||
                                                        browser.subcategory == card.subcategory));
            if (match && card.search.find(query) != std::string::npos) {
                cards.push_back(&card);
                if (browser.selected == card.key()) {
                    selected = &card;
                }
            }
        }
    }
    if (browser.category == "Recently used") {
        const auto& recent = browser.recent;
        std::sort(cards.begin(), cards.end(), [&](const Card* a, const Card* b) {
            return std::find(recent.begin(), recent.end(), a->key()) <
                   std::find(recent.begin(), recent.end(), b->key());
        });
    }
    const bool locked = Game::playtestActive();
    if (!compact) {
        ImGui::SameLine();
    }
    ImGui::BeginDisabled(locked);
    ImGui::BeginDisabled(!selected);
    const bool edit = ImGui::Button(selected && selected->source() == "project" ?
                                    "Edit preset" : "Edit copy");
    beside("Unfavorite");
    const bool starred = selected && favorite(*selected);
    const bool toggle = ImGui::Button(starred ? "Unfavorite" : "Favorite");
    beside("Place");
    ImGui::BeginDisabled(!selected || !selected->placeable || !context->scene.camera);
    if (ImGui::Button("Place") && selected && context->scene.camera) {
        const auto& cam = *context->scene.camera;
        const auto p = cam.lookfrom + (cam.lookat - cam.lookfrom).normalize() * 3.f;
        Json result;
        const auto status = rtapi::gameEffectsCommand("actor.create",
            {{"source", selected->source()}, {"preset", selected->id},
             {"position", {p.x, p.y, p.z}}}, result);
        browser.message = status.ok ? "" : status.error;
        if (status.ok) {
            browser.remember(*selected);
        }
    }
    ImGui::SetItemTooltip("Place three units in front of the camera. Drag cards for surface placement.");
    if (!Game::VfxActors::selection().empty()) {
        beside("Assign to actor");
        if (ImGui::Button("Assign to actor") && selected) {
            Json result;
            const auto status = rtapi::gameEffectsCommand("actor.update",
                {{"id", Game::VfxActors::selection()}, {"source", selected->source()},
                 {"preset", selected->id}}, result);
            browser.message = status.ok ? "" : status.error;
        }
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    beside("Stop preview");
    if (ImGui::Button("Stop preview")) {
        Json output;
        const auto result = rtapi::gameEffectsCommand("stop_preview", Json::object(), output);
        browser.message = result.ok ? "" : result.error;
    }
    ImGui::SetItemTooltip("Stop all transient effect previews");
    ImGui::EndDisabled();
    if (locked) {
        ImGui::TextWrapped("Stop Playtest to preview or edit.");
    } else if (!browser.message.empty()) {
        ImGui::TextWrapped("%s", browser.message.c_str());
    } else {
        ImGui::TextWrapped("%zu effects   |   Click to preview, double-click to edit, drag to place.",
                           cards.size());
    }
    const Card* target = edit ? selected : nullptr;
    ImGui::PushID(browser.category.c_str());
    if (ImGui::BeginChild("##vfxCards", ImVec2(0.f, 0.f))) {
        const float available = (std::max)(1.f, ImGui::GetContentRegionAvail().x);
        const int columns = (std::max)(1, int((available + gap) / (10.6f * unit + gap)));
        const float size = (available + gap) / columns - gap;
        auto* draw = ImGui::GetWindowDrawList();
        int shown = 0;
        ImGui::BeginDisabled(locked);
        for (const auto* entry : cards) {
            const auto& card = *entry;
            if (shown++ % columns) {
                ImGui::SameLine();
            }
            ImGui::PushID(card.key().c_str());
            const auto pos = ImGui::GetCursorScreenPos();
            const auto key = card.key();
            const bool active = browser.selected == key;
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(
                active ? ImGuiCol_HeaderActive : ImGuiCol_FrameBg));
            const float artWidth = (std::max)(1.f, size - 6.f);
            const float artHeight = (std::min)(6.5f * unit, artWidth * 9.f / 16.f);
            const bool clicked = ImGui::Button("##card", {size, artHeight + 3.1f * unit});
            ImGui::PopStyleColor();
            if (active && browser.reveal) {
                ImGui::SetScrollHereY(.5f);
                browser.reveal = false;
            }
            const bool hovered = ImGui::IsItemHovered();
            if (hovered && ImGui::IsMouseDoubleClicked(0)) {
                target = &card;
            }
            if (clicked) {
                browser.selected = key;
                browser.remember(card);
                browser.preview(card, *context);
            }
            if (ImGui::IsItemVisible()) {
                const auto end = ImGui::GetItemRectMax();
                const ImVec2 origin(pos.x + 3.f, pos.y + 3.f);
                const bool animate = !locked && (hovered || ImGui::IsItemFocused());
                draw->PushClipRect(pos, end, true);
                refreshClipPreview(card);
                if (!cardAtlas.drawFrames(card.previewFrames, origin, artWidth, artHeight, animate) &&
                    !cardAtlas.draw(card.atlasRow, origin, artWidth, artHeight, animate)) {
                    const char* label = "No preview";
                    const auto extent = ImGui::CalcTextSize(label);
                    draw->AddText({origin.x + (artWidth - extent.x) * .5f,
                                   origin.y + (artHeight - extent.y) * .5f},
                                  ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
                }
                if (favorite(card)) {
                    draw->AddText({pos.x + .4f * unit, pos.y + .25f * unit},
                                  IM_COL32(255, 202, 84, 255), "FAV");
                }
                draw->AddText({pos.x + .45f * unit, pos.y + artHeight + .32f * unit},
                              ImGui::GetColorU32(ImGuiCol_Text), card.caption.c_str());
                char meta[80];
                std::snprintf(meta, sizeof(meta), "%s  /  %dL  /  %.2gs",
                              card.category.c_str(), card.count, card.duration);
                draw->AddText({pos.x + .45f * unit, pos.y + artHeight + 1.6f * unit},
                              ImGui::GetColorU32(ImGuiCol_TextDisabled), meta);
                draw->PopClipRect();
                if (active || hovered) {
                    draw->AddRect(pos, end, ImGui::GetColorU32(ImGuiCol_SliderGrabActive),
                                  4.f, 0, 2.f);
                }
            }
            ImGui::SetItemTooltip("%s\n%s / %s\n%s\n%s", card.title.c_str(), card.category.c_str(),
                card.subcategory.empty() ? card.kind.c_str() : card.subcategory.c_str(),
                card.description.c_str(), card.placeable ? "Drag to place an FX Actor" :
                "Playback only: projectile");
            if (card.placeable && !locked && ImGui::BeginDragDropSource()) {
                const auto data = Json{{"source", card.source()}, {"preset", card.id}}.dump();
                ImGui::SetDragDropPayload("RT_VFX_PRESET", data.c_str(), data.size() + 1);
                ImGui::TextUnformatted(card.title.c_str());
                ImGui::EndDragDropSource();
            }
            ImGui::PopID();
        }
        ImGui::EndDisabled();
        if (!shown) {
            ImGui::TextWrapped("No matching effects. Clear the search or change category.");
        }
    }
    ImGui::EndChild();
    ImGui::PopID();
    if (target && !locked) {
        pending = {browser.project, target->id,
                   target->source() == "project" ? Json(nullptr) : target->preset};
        browser.remember(*target);
    }
    if (toggle && selected && !locked) {
        Json result;
        const auto status = rtapi::gameEffectsCommand("library.favorite",
            {{"source", selected->source()}, {"preset", selected->id}, {"value", !starred}}, result);
        browser.message = status.ok ? "" : status.error;
    }
    ImGui::EndChild();
}
} // namespace
} // namespace VfxLibraryUI
