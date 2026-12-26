#include "UI/ModelLibraryUI.h"

#include "Api/RtApiMeshBoolean.h"
#include "Api/RtApiModelLibrary.h"
#include "Api/RtApiScene.h"
#include "ModelGen/ModelGen.h"
#include "TriangleMesh.h"
#include "UI/MeshBooleanUI.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "scene_ui.h"
#include "ui_modern.h"

#include <SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <map>

extern SDL_Renderer* renderer;

namespace ModelLibraryUI {
namespace {

using json = nlohmann::json;
constexpr const char* kQualities[] = {"mobile", "game", "cinematic"};
constexpr const char* kPayload = "RT_SOLID_MODEL";
constexpr const char* kQualityLabels = "Mobile\0Game\0Cinematic\0";
const ImVec4 kAccent(0.72f, 0.84f, 1.0f, 1.0f);

struct Message {
    std::string text;
    bool failed = false;
    void set(const rtapi::Result& r, std::string good) {
        failed = !r.ok;
        text = r.ok ? std::move(good) : r.error;
    }
    void draw() const {
        if (text.empty()) return;
        if (failed) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.6f, 0.6f, 1.0f));
        ImGui::TextWrapped("%s", text.c_str());
        if (failed) ImGui::PopStyleColor();
    }
};

// One worker draws the cards that are on screen; only small pictures are kept.
struct Pictures {
    static constexpr int side = 160;
    using Pixels = std::vector<uint8_t>;
    std::map<std::string, SDL_Texture*> images;
    SDL_Renderer* owner = nullptr;
    std::string pending;
    std::future<Pixels> job;

    static Pixels render(const std::string& source) {
        ModelGen::Output model;
        ModelGen::Error error;
        std::string why;
        Pixels rgb;
        int w = 0, h = 0;
        if (!ModelGen::build(source, ModelGen::Quality::Game, model, error) || !ModelGen::renderSheet(model, {"iso"}, side, rgb, w, h, why)) return {};
        return rgb;
    }
    void update() {
        if (renderer != owner) images.clear(), owner = renderer; // a new renderer destroyed the old textures
        if (!job.valid() || job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        const Pixels pixels = job.get();
        SDL_Texture* texture = nullptr;
        if (!pixels.empty() && renderer) {
            texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STATIC, side, side);
            if (texture && SDL_UpdateTexture(texture, nullptr, pixels.data(), side * 3)) {
                SDL_DestroyTexture(texture);
                texture = nullptr;
            }
        }
        if (!pending.empty()) images[pending] = texture;
        else if (texture) SDL_DestroyTexture(texture);
        pending.clear();
    }
    SDL_Texture* find(const rtapi::ModelLibraryItem& item) {
        const auto it = images.find(item.id);
        if (it != images.end()) return it->second;
        if (renderer && !job.valid()) {
            pending = item.id;
            job = std::async(std::launch::async, [source = item.source] { return render(source); });
        }
        return nullptr;
    }
    void forget(const std::string& id) {
        if (id == pending) pending.clear(); // a picture of the old text is still being drawn
        const auto it = images.find(id);
        if (it == images.end()) return;
        if (it->second && owner == renderer) SDL_DestroyTexture(it->second);
        images.erase(it);
    }
};

struct Library {
    bool loaded = false, openRequested = false;
    std::vector<rtapi::ModelLibraryItem> items;
    std::vector<std::string> rejected;
    unsigned long long stamp = 0;
    double checked = 0;
    char search[64] = "";
    std::string selected;
    std::string source; // the selected model with the sizes chosen in the panel
    int quality = 1;
    float detailWidth = 280.0f;
    Message message;

    void load() {
        stamp = rtapi::modelLibraryStamp();
        checked = ImGui::GetTime();
        items = rtapi::modelLibraryScan(rejected);
        loaded = true;
    }
    // Files written while the panel is open, by hand or by an agent, show up by themselves.
    void refresh();
    void select(const rtapi::ModelLibraryItem& item) {
        if (selected == item.id) return; // a second click keeps the sizes chosen so far
        selected = item.id;
        source = item.source;
        message = {};
    }
};

struct Settings {
    std::string object, source, quality;
    std::string built, builtQuality; // what the scene has; `source` may hold values not applied yet
    const void* geometry = nullptr;
    size_t vertices = 0, indices = 0;
    double checked = -1;
    int state = 0;
    char id[64] = "";
    bool overwrite = false;
    Message message;
};

Library library;
Pictures pictures;
Settings settings;

void Library::refresh() {
    if (ImGui::GetTime() < checked + 2 || ImGui::IsAnyItemActive()) return;
    checked = ImGui::GetTime();
    if (rtapi::modelLibraryStamp() == stamp) return;
    std::map<std::string, std::string> before;
    for (auto& item : items) before[item.id] = std::move(item.source);
    load();
    bool kept = false;
    for (const auto& item : items) {
        const auto old = before.find(item.id);
        const bool same = old != before.end() && old->second == item.source;
        if (!same) pictures.forget(item.id);
        if (item.id != selected) continue;
        kept = true;
        if (!same) source = item.source; // the text changed, so sizes chosen from the old one are void
    }
    if (!kept) selected.clear();
}

std::string categoryLabel(const std::string& id) {
    std::string out = id;
    bool start = true;
    for (char& c : out) {
        if (c == '_') c = ' ';
        else if (start && c >= 'a' && c <= 'z') c = char(c - 32);
        start = c == ' ';
    }
    return out;
}

// Edits `source`. True once an edit is finished, not on every step of a drag.
bool drawParameters(std::string& source, Message& message) {
    ModelGen::Header header;
    ModelGen::Error error;
    if (!ModelGen::readHeader(source, header, error)) return message = {error.message, true}, false;
    if (header.parameters.empty()) {
        ImGui::TextDisabled("This model has no settings.");
        return false;
    }
    bool finished = false;
    std::map<std::string, double> edited;
    ImGui::TextDisabled("Sizes in %s", header.unit.c_str());
    for (const ModelGen::Parameter& p : header.parameters) {
        ImGui::PushID(p.name.c_str());
        double value = p.value;
        bool changed = false;
        if (p.whole) {
            int whole = int(std::lround(std::clamp(value, -1e9, 1e9)));
            changed = ImGui::DragInt(p.label.c_str(), &whole, 0.1f, int(std::clamp(p.min, -1e9, 1e9)), int(std::clamp(p.max, -1e9, 1e9)), "%d", ImGuiSliderFlags_AlwaysClamp);
            value = whole;
        } else {
            // Speed follows the value, so a screw and a building are equally easy to size.
            const float speed = float(std::max(std::fabs(value), std::min(p.max - p.min, 1.0) * 0.1) * 0.005);
            changed = ImGui::DragScalar(p.label.c_str(), ImGuiDataType_Double, &value, speed, &p.min, &p.max, "%.4g",
                                        ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_NoRoundToFormat);
        }
        finished |= ImGui::IsItemDeactivatedAfterEdit();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%.4g to %.4g %s. Ctrl+click to type.", p.min, p.max, p.whole ? "" : header.unit.c_str());
        ImGui::PopID();
        if (changed) edited[p.name] = value;
    }
    std::vector<std::string> adjusted;
    if (!edited.empty() && !ModelGen::setParameters(source, edited, true, source, adjusted, error)) message = {error.message, true};
    return finished;
}

std::string selectedMesh(const UIContext& ctx) {
    const auto& s = ctx.selection.selected;
    return s.type == SelectableType::Object && s.object ? s.object->getNodeName() : std::string();
}

void add(UIContext& ctx, bool cutter, const Vec3* at = nullptr) {
    const std::string target = cutter ? selectedMesh(ctx) : std::string();
    json request = {{"source", library.source}, {"quality", kQualities[std::clamp(library.quality, 0, 2)]}, {"add", true}};
    if (at) request["position"] = {at->x, at->y, at->z};
    rtapi::ObjectInfo info;
    if (!target.empty() && rtapi::getObjectInfo(target, info).ok && info.has_bounds)
        request["position"] = {(info.world_min.x + info.world_max.x) / 2, (info.world_min.y + info.world_max.y) / 2, (info.world_min.z + info.world_max.z) / 2};
    rtapi::ModelDraft draft;
    json out;
    rtapi::Result r = rtapi::modelCompile(request, out, draft);
    if (r.ok) r = rtapi::modelCommit(request, draft, out);
    std::string good;
    if (r.ok) {
        const std::string object = out["object"].get<std::string>();
        good = object + " added, " + out["triangles"].dump() + " triangles";
        if (!target.empty()) {
            MeshEditUI::suggestCutter(target, object);
            good = object + " added. Move it into place, select " + target + ", then use Boolean in Edit Mesh.";
        }
    }
    library.message.set(r, std::move(good));
}

// Bounds in metres of the model being dragged, with the sizes chosen in the panel.
struct Dragged {
    std::string id, source, title;
    Vec3 min, max;
    bool valid = false;
};
Dragged dragged;

void beginDrag(const rtapi::ModelLibraryItem& item) {
    library.select(item);
    if (dragged.id != item.id || dragged.source != library.source) {
        dragged = {item.id, library.source, item.title, Vec3(0.0f), Vec3(0.0f), false};
        ModelGen::Output model;
        ModelGen::Error error;
        if (ModelGen::build(library.source, ModelGen::Quality::Mobile, model, error)) {
            const double m = model.metresPerUnit;
            dragged.min = Vec3(float(model.min[0] * m), float(model.min[1] * m), float(model.min[2] * m));
            dragged.max = Vec3(float(model.max[0] * m), float(model.max[1] * m), float(model.max[2] * m));
            dragged.valid = true;
        } else {
            library.message = {error.message, true};
        }
    }
    ImGui::SetDragDropPayload(kPayload, item.id.c_str(), item.id.size() + 1);
    ImGui::TextUnformatted(item.title.c_str());
    ImGui::TextDisabled("Drop it on a surface or the ground");
}

// The folders under assets/models are the groups.
void drawCards(UIContext& ctx, const std::vector<const rtapi::ModelLibraryItem*>& shown) {
    const float em = ImGui::GetFontSize(), gap = ImGui::GetStyle().ItemSpacing.x;
    ImGui::BeginChild("##Models", ImVec2(0, 19 * em), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    const float width = ImGui::GetContentRegionAvail().x;
    const int columns = std::clamp(int((width + gap) / (6.5f * em + gap)), 1, 6);
    const float side = std::max(1.0f, (width - gap * (columns - 1)) / columns);
    const float picture = std::min(side - 0.6f * em, 6.0f * em), height = picture + 1.9f * em;
    // A search opens every group that has a match; its open and closed state is kept apart, so
    // clearing the search brings back the groups as they were.
    const bool searching = library.search[0] != 0;
    std::map<std::string, int> counts;
    for (const auto* item : shown) ++counts[item->category];
    std::string group;
    bool open = false;
    int index = 0;
    for (const auto* item : shown) {
        if (item->category != group) {
            group = item->category;
            index = 0;
            const std::string title = categoryLabel(group) + "  (" + std::to_string(counts[group]) + ")###" + (searching ? "found_" : "group_") + group;
            open = ImGui::CollapsingHeader(title.c_str(), searching || group == "basic" ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None);
        }
        if (!open) continue;
        if (index++ % columns) ImGui::SameLine();
        ImGui::PushID(item->id.c_str());
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const bool selected = library.selected == item->id;
        if (ImGui::Selectable("##card", selected, ImGuiSelectableFlags_AllowDoubleClick, ImVec2(side, height))) {
            library.select(*item);
            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) add(ctx, false);
        }
        if (ImGui::BeginDragDropSource()) {
            beginDrag(*item);
            ImGui::EndDragDropSource();
        } else if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s\n%s\nDouble-click to add, or drag into the scene.", item->title.c_str(), item->about.c_str());
        }
        if (ImGui::IsItemVisible()) {
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 end(pos.x + side, pos.y + height), at(pos.x + (side - picture) / 2, pos.y + 0.3f * em);
            if (SDL_Texture* image = pictures.find(*item))
                draw->AddImageRounded((ImTextureID)(intptr_t)image, at, ImVec2(at.x + picture, at.y + picture), ImVec2(0, 0), ImVec2(1, 1), IM_COL32_WHITE, 4.0f);
            draw->AddRect(pos, end, ImGui::GetColorU32(selected ? ImGuiCol_CheckMark : ImGuiCol_Border), 4.0f, 0, selected ? 2.0f : 1.0f);
            const float natural = ImGui::CalcTextSize(item->title.c_str()).x, room = side - 0.5f * em;
            const ImVec2 label(pos.x + 0.25f * em + std::max(0.0f, (room - natural) / 2), at.y + picture + 0.25f * em);
            const ImVec2 right(end.x - 0.25f * em, label.y + 1.2f * em);
            ImGui::RenderTextEllipsis(draw, label, right, right.x, item->title.c_str(), nullptr, nullptr);
        }
        ImGui::PopID();
    }
    if (shown.empty()) ImGui::TextDisabled("No matching model.");
    ImGui::EndChild();
}

} // namespace

void open() { library.openRequested = true; }

bool consumeOpenRequest() {
    const bool requested = library.openRequested;
    library.openRequested = false;
    return requested;
}

void drawBrowser(UIContext& ctx) {
    pictures.update();
    ImGui::PushID("ModelLibraryBrowser");
    if (!library.loaded) {
        library.load();
    } else {
        library.refresh();
    }

    std::vector<const rtapi::ModelLibraryItem*> shown;
    const rtapi::ModelLibraryItem* chosen = nullptr;
    for (const auto& item : library.items) {
        if (item.id == library.selected) {
            chosen = &item;
        }
        if (rtapi::modelLibraryMatches(item, library.search)) {
            shown.push_back(&item);
        }
    }

    ImGui::SetNextItemWidth(260.0f);
    ImGui::InputTextWithHint("##ModelSearch", "Search models...", library.search,
                             sizeof(library.search));
    ImGui::SameLine();
    ImGui::TextDisabled("%zu models", shown.size());
    for (const std::string& r : library.rejected) {
        ImGui::SameLine();
        ImGui::TextDisabled("| Skipped %s", r.c_str());
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const bool showDetail = avail.x >= 540.0f;
    const float splitterW = 6.0f;
    const float splitterGap = 2.0f;
    const float maxDetailW = std::max(220.0f, std::min(520.0f, avail.x - 180.0f));
    library.detailWidth = std::clamp(library.detailWidth, 220.0f, maxDetailW);
    const float detailW = showDetail ? library.detailWidth : 0.0f;
    const float gridW = showDetail
        ? std::max(120.0f, avail.x - detailW - (splitterW + splitterGap * 2.0f))
        : avail.x;
    const float paneH = std::max(120.0f, avail.y);
    const float em = ImGui::GetFontSize();
    const float gap = ImGui::GetStyle().ItemSpacing.x;

    if (ImGui::BeginChild("##ModelBrowserGrid", ImVec2(gridW, paneH), true,
                          ImGuiWindowFlags_AlwaysVerticalScrollbar)) {
        const float innerW = ImGui::GetContentRegionAvail().x;
        const float tileW = 112.0f;
        const int columns = std::max(1, static_cast<int>((innerW + gap) / (tileW + gap)));
        const float side = std::max(64.0f, (innerW - gap * static_cast<float>(columns - 1)) /
                                               static_cast<float>(columns));
        const float picture = std::min(side - 0.6f * em, 96.0f);
        const float height = picture + 1.9f * em;

        const bool searching = library.search[0] != 0;
        std::map<std::string, int> counts;
        for (const auto* item : shown) {
            ++counts[item->category];
        }
        std::string group;
        bool openGroup = false;
        int index = 0;
        for (const auto* item : shown) {
            if (item->category != group) {
                group = item->category;
                index = 0;
                const std::string title =
                    categoryLabel(group) + "  (" + std::to_string(counts[group]) + ")###" +
                    (searching ? "bfound_" : "bgroup_") + group;
                openGroup = ImGui::CollapsingHeader(title.c_str(), ImGuiTreeNodeFlags_DefaultOpen);
            }
            if (!openGroup) {
                continue;
            }
            if (index++ % columns) {
                ImGui::SameLine();
            }
            ImGui::PushID(item->id.c_str());
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const bool selected = library.selected == item->id;
            if (ImGui::Selectable("##card", selected, ImGuiSelectableFlags_AllowDoubleClick,
                                  ImVec2(side, height))) {
                library.select(*item);
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    add(ctx, false);
                }
            }
            if (ImGui::BeginDragDropSource()) {
                beginDrag(*item);
                ImGui::EndDragDropSource();
            } else if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s\n%s\nDouble-click to add, or drag into the scene.",
                                  item->title.c_str(), item->about.c_str());
            }
            if (ImGui::IsItemVisible()) {
                ImDrawList* draw = ImGui::GetWindowDrawList();
                const ImVec2 end(pos.x + side, pos.y + height);
                const ImVec2 at(pos.x + (side - picture) * 0.5f, pos.y + 0.3f * em);
                if (SDL_Texture* image = pictures.find(*item)) {
                    draw->AddImageRounded(reinterpret_cast<ImTextureID>(image), at,
                                          ImVec2(at.x + picture, at.y + picture),
                                          ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                                          IM_COL32_WHITE, 4.0f);
                }
                draw->AddRect(pos, end,
                              ImGui::GetColorU32(selected ? ImGuiCol_CheckMark : ImGuiCol_Border),
                              4.0f, 0, selected ? 2.0f : 1.0f);
                const float natural = ImGui::CalcTextSize(item->title.c_str()).x;
                const float room = side - 0.5f * em;
                const ImVec2 label(pos.x + 0.25f * em + std::max(0.0f, (room - natural) * 0.5f),
                                   at.y + picture + 0.25f * em);
                const ImVec2 right(end.x - 0.25f * em, label.y + 1.2f * em);
                ImGui::RenderTextEllipsis(draw, label, right, right.x,
                                          item->title.c_str(), nullptr, nullptr);
            }
            ImGui::PopID();
        }
        if (shown.empty()) {
            ImGui::TextDisabled("No matching model.");
        }
    }
    ImGui::EndChild();

    if (showDetail) {
        ImGui::SameLine(0.0f, splitterGap);
        ImGui::InvisibleButton("##ModelDetailSplitter", ImVec2(splitterW, paneH));
        const bool splitterHovered = ImGui::IsItemHovered();
        const bool splitterActive = ImGui::IsItemActive();
        if (splitterHovered || splitterActive) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
        if (splitterActive) {
            library.detailWidth = std::clamp(
                library.detailWidth - ImGui::GetIO().MouseDelta.x, 220.0f, maxDetailW);
        }
        {
            const ImVec2 sMin = ImGui::GetItemRectMin();
            const ImVec2 sMax = ImGui::GetItemRectMax();
            const float cx = (sMin.x + sMax.x) * 0.5f;
            const ImU32 lineCol = ImGui::GetColorU32(
                splitterActive ? ImGuiCol_SeparatorActive
                               : (splitterHovered ? ImGuiCol_SeparatorHovered
                                                  : ImGuiCol_Separator));
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(cx - 1.0f, sMin.y + 4.0f), ImVec2(cx + 1.0f, sMax.y - 4.0f), lineCol, 1.0f);
        }
        ImGui::SameLine(0.0f, splitterGap);
        if (ImGui::BeginChild("##ModelBrowserDetail", ImVec2(detailW, paneH), true)) {
            if (chosen) {
                ImGui::TextUnformatted(chosen->title.c_str());
                ImGui::TextWrapped("%s", chosen->about.c_str());
                ImGui::Separator();
                drawParameters(library.source, library.message);
                ImGui::Combo("Quality", &library.quality, kQualityLabels);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("How finely curves are divided. Sizes stay exact.");
                }
                if (UIWidgets::PrimaryButton("Add to Scene", ImVec2(-1.0f, 0.0f))) {
                    add(ctx, false);
                }
                const std::string target = selectedMesh(ctx);
                const bool usable = !target.empty() && rtapi::meshBooleanTargetProblem(target).empty();
                if (UIWidgets::SecondaryButton("Add as Cutter", ImVec2(-1.0f, 0.0f), usable)) {
                    add(ctx, true);
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip(
                        usable ? "Places it at the middle of the selected object, ready for Boolean."
                               : "Select the closed object you want to cut first.");
                }
            } else {
                ImGui::TextDisabled(
                    "Select a model to inspect parameters, double-click or drag into viewport.");
            }
            library.message.draw();
        }
        ImGui::EndChild();
    }
    ImGui::PopID();
}

void drawLibrary(UIContext& ctx) {
    pictures.update();
    if (library.openRequested) {
        ImGui::SetNextItemOpen(true);
        library.openRequested = false;
    }
    if (!UIWidgets::BeginSection("Model Library", kAccent, false)) return;
    ImGui::PushID("ModelLibrary");
    if (!library.loaded) library.load();
    else library.refresh();

    ImGui::InputTextWithHint("Search", "box, flange, kutu...", library.search, sizeof library.search);
    std::vector<const rtapi::ModelLibraryItem*> shown;
    const rtapi::ModelLibraryItem* chosen = nullptr;
    for (const auto& item : library.items) {
        if (item.id == library.selected) chosen = &item;
        if (rtapi::modelLibraryMatches(item, library.search)) shown.push_back(&item);
    }
    drawCards(ctx, shown);
    for (const std::string& r : library.rejected) ImGui::TextWrapped("Skipped %s", r.c_str());

    if (chosen) {
        ImGui::Separator();
        ImGui::TextUnformatted(chosen->title.c_str());
        ImGui::TextWrapped("%s", chosen->about.c_str());
        drawParameters(library.source, library.message);
        ImGui::Combo("Quality", &library.quality, kQualityLabels);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("How finely curves are divided. Sizes stay exact.");
        const float width = UIWidgets::GetInspectorActionWidth();
        if (UIWidgets::PrimaryButton("Add to Scene", ImVec2(width, 0))) add(ctx, false);
        const std::string target = selectedMesh(ctx);
        const bool usable = !target.empty() && rtapi::meshBooleanTargetProblem(target).empty();
        if (UIWidgets::SecondaryButton("Add as Cutter", ImVec2(width, 0), usable)) add(ctx, true);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(usable ? "Places it at the middle of the selected object, ready for Boolean." : "Select the closed object you want to cut first.");
    }
    library.message.draw();
    ImGui::PopID();
    UIWidgets::EndSection();
}

void drop(UIContext& ctx, unsigned dock, float left, float top, float right, float bottom, void* owner, Raycast cast, Outline outline) {
    const ImGuiPayload* payload = ImGui::GetDragDropPayload();
    if (!payload || !payload->IsDataType(kPayload) || !dragged.valid || !ctx.scene.camera) return;
    ImVec2 start(left, top), end = ImGui::GetIO().DisplaySize;
    end.x -= right;
    end.y -= bottom;
    if (const auto* central = dock ? ImGui::DockBuilderGetCentralNode(dock) : nullptr) {
        start = central->Pos;
        end = ImVec2(start.x + central->Size.x, start.y + central->Size.y);
    }
    if (end.x <= start.x || end.y <= start.y) return;
    ImGui::SetNextWindowPos(start);
    ImGui::SetNextWindowSize(ImVec2(end.x - start.x, end.y - start.y));
    ImGui::SetNextWindowBgAlpha(0.0f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoNav |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    if (ImGui::Begin("##ModelPlacement", nullptr, flags)) {
        ImGui::InvisibleButton("##surface", ImVec2(end.x - start.x, end.y - start.y));
        if (ImGui::BeginDragDropTarget()) {
            const ImGuiPayload* data = ImGui::AcceptDragDropPayload(kPayload, ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            Vec3 hit, normal;
            if (data && cast(owner, ctx, ImGui::GetMousePos(), hit, normal)) {
                if (data->IsDelivery()) {
                    // The middle of the base goes where the outline showed it, also for parts that
                    // are not centred on their own origin.
                    const Vec3 at(hit.x - (dragged.min.x + dragged.max.x) * 0.5f, hit.y - dragged.min.y, hit.z - (dragged.min.z + dragged.max.z) * 0.5f);
                    add(ctx, false, &at);
                } else {
                    outline(owner, ctx, dragged.title, hit, dragged.min, dragged.max);
                }
            }
            ImGui::EndDragDropTarget();
        }
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

void drawSettings(UIContext& ctx) {
    const std::string object = selectedMesh(ctx);
    const auto* mesh = object.empty() ? nullptr : dynamic_cast<const TriangleMesh*>(ctx.selection.selected.object.get());
    const DNA::GeometryDetail* g = mesh ? mesh->geometry.get() : nullptr;
    const size_t vertices = g ? g->get_vertex_count() : 0, indices = g ? g->indices.size() : 0;
    // The scene is the authority. It is asked again when the mesh is replaced, and twice a second
    // for edits that move points in place, but never while a value is being dragged.
    const double now = ImGui::GetTime();
    if (object != settings.object || g != settings.geometry || vertices != settings.vertices || indices != settings.indices ||
        (now > settings.checked + 0.5 && !ImGui::IsAnyItemActive())) {
        const bool fresh = object != settings.object;
        if (fresh) settings.message = {}, settings.id[0] = 0;
        settings.object = object;
        settings.geometry = g;
        settings.vertices = vertices;
        settings.indices = indices;
        settings.checked = now;
        settings.state = object.empty() ? 0 : rtapi::modelState(object);
        rtapi::ModelDraft draft;
        json found;
        if (settings.state && rtapi::modelFind(object, true, found, draft).ok) {
            const std::string quality = found["quality"].get<std::string>();
            if (fresh || draft.source != settings.built || quality != settings.builtQuality) {
                settings.source = settings.built = draft.source;
                settings.quality = settings.builtQuality = quality;
            }
        } else {
            settings.state = 0;
        }
    }
    if (!settings.state) return;
    if (!UIWidgets::BeginSection("Model Settings", kAccent)) return;
    ImGui::PushID("ModelSettings");
    std::string source = settings.source;
    bool rebuild = drawParameters(source, settings.message);
    int quality = 1;
    for (int i = 0; i < 3; ++i)
        if (settings.quality == kQualities[i]) quality = i;
    if (ImGui::Combo("Quality", &quality, kQualityLabels)) {
        settings.quality = kQualities[std::clamp(quality, 0, 2)];
        rebuild = true;
    }
    settings.source = source;
    if (settings.state == 2) {
        ImGui::TextWrapped("This shape was edited after it was built. Changing a setting would discard those edits.");
        rebuild = UIWidgets::SecondaryButton("Rebuild from Settings");
    }
    if (rebuild) {
        json request = {{"source", settings.source}, {"quality", settings.quality}, {"overwrite", settings.state == 2}};
        rtapi::ModelDraft draft;
        json out;
        rtapi::Result r = rtapi::modelFind(object, true, out, draft); // names the object and the mesh this edit started from
        if (r.ok) r = rtapi::modelCompile(request, out, draft);
        if (r.ok) r = rtapi::modelCommit(request, draft, out);
        settings.message.set(r, r.ok ? out["triangles"].dump() + " triangles" : std::string());
        settings.checked = -1;
    }
    if (settings.state == 1 && ImGui::TreeNode("Save to My Models")) {
        ImGui::InputTextWithHint("Name", "a-z, 0-9, _", settings.id, sizeof settings.id);
        ImGui::Checkbox("Replace an existing one", &settings.overwrite);
        if (UIWidgets::SecondaryButton("Save", ImVec2(0, 0), settings.id[0] != 0)) {
            json out;
            const rtapi::Result r = rtapi::modelLibrarySave({{"id", settings.id}, {"overwrite", settings.overwrite}}, settings.source, out);
            settings.message.set(r, std::string("Saved as ") + settings.id);
            if (r.ok) pictures.forget(settings.id), library.load();
        }
        ImGui::TreePop();
    }
    settings.message.draw();
    ImGui::PopID();
    UIWidgets::EndSection();
}

} // namespace ModelLibraryUI
