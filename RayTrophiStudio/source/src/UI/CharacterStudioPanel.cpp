#include "CharacterStudioPanel.h"
#include "CharacterStudioView.h"
#include "Api/RtApiAnimation.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiGameFur.h"
#include "Api/RtApiHairCards.h"
#include "Api/RtApiMeshTools.h"
#include "Api/RtApiPhysicalAnimation.h"
#include "Api/RtApiProject.h"
#include "Api/RtApiRig.h"
#include "Api/RtApiRigBody.h"
#include "Api/RtApiCinematicAnatomy.h"
#include "Api/RtApiRigEditing.h"
#include "Api/RtApiRigMotion.h"
#include "Api/RtApiRigPoseAuthoring.h"
#include "Api/RtApiRigPoseView.h"
#include "Api/RtApiRigWeightMap.h"
#include "Api/RtApiRigTemplates.h"
#include "Animation/BodyCage.h"
#include "Animation/RigBodyMotion.h"
#include <array>
#include <cctype>
#include <cmath>
#include <map>
#include "Api/RtApiViewport.h"
#include "Api/SimulationTransportApi.h"
#include "UI/AuthoringKit.h"
#include "UI/RigAnatomyUI.h"
#include "UI/RigBindingUI.h"
#include "UI/RigEditingUI.h"
#include "UI/RigFittingUI.h"
#include "UI/RigJointProfileUI.h"
#include "UI/RigMappingUI.h"
#include "UI/RigMirrorUI.h"
#include "UI/RigPoseAuthoringUI.h"
#include "UI/RigPoseViewUI.h"
#include "UI/RigWeightMapUI.h"
#include "imgui.h"
#include "imgui_internal.h"
#include <algorithm>
#include <cstdio>
#include <unordered_map>

namespace CharacterStudio {
std::string currentShadingMode();
namespace {
using Json = nlohmann::json;
enum Stage { Build, Control, Animate, Test };
enum BuildStep { Proportions, Skeleton, Skinning, Surface, Face };
// Widget inputs and last operation feedback only. Selection and authored values belong to rtapi.
struct Controls {
    Stage stage = Control;
    BuildStep buildStep = Skeleton;
    bool showNewCatalog = false;
    ImGuiTextFilter search;
    char name[96]{};
    float height = 0;
    std::string body, message, motion, reportFor, selectedControl;
    Json report, choices;
    std::string library;
    bool focus = false, playing = false, playWhenReady = false;
    std::string playingClip, requested;
};
Controls ui;

bool accept(const rtapi::Result& result, const char* success = "") {
    ui.message = result.ok ? success : result.error;
    return result.ok;
}

std::string selected() {
    std::string mode, character;
    if (!rtapi::getRigMode(mode, character)) {
        return {};
    }
    if (!character.empty()) {
        return character;
    }
    RigAuthoring::BoneView bone;
    bool found = false;
    if (rtapi::getSelectedRigBone(bone, found) && found) {
        return bone.character;
    }
    return {};
}

void choose(const std::string& character) {
    if (isolated()) rtapi::characterStudioView("");
    std::vector<RigAuthoring::BoneView> bones;
    if (!accept(rtapi::listRigBones(character, bones)) || bones.empty()) {
        return;
    }
    std::string mode, active;
    if (!accept(rtapi::getRigMode(mode, active))) {
        return;
    }
    if (mode != "scene" && active != character && !accept(rtapi::setRigMode("scene"))) {
        return;
    }
    accept(rtapi::selectRigBone(character, bones.front().name));
}

// Project the same generated geometry used by createRigBody. Cache compact
// silhouette scan lines, never meshes or character instances in the project.
struct Card {
    static constexpr int width = 56, height = 34;
    std::array<std::array<bool, width>, height> mask{};
    std::string family;
};

Card makeCard(const std::string& id, const std::string& rigId) {
    Card card;
    RigMotion::Rig rig;
    std::string error;
    std::vector<RigBody::Part> parts;
    try {
        for (const auto& doc : RigAuthoring::characterRigDefinitions()) {
            if (doc.value("id", "") == rigId && !RigMotion::readRig(doc, rig, error)) return {};
        }
        if (rig.rest.empty()) return {};
        for (const auto& body : RigBody::definitions()) {
            if (body.value("id", "") != id) continue;
            if (!RigBody::build(body, rig, 1, parts, error)) return {};
            break;
        }
    } catch (const std::exception&) {
        return {};
    }
    if (parts.empty()) return {};
    double left = 1e9, right = -1e9, top = -1e9, bottom = 1e9;
    for (const auto& part : parts) {
        for (const auto& v : part.points) {
            left = (std::min)(left, v.z);
            right = (std::max)(right, v.z);
            top = (std::max)(top, v.y);
            bottom = (std::min)(bottom, v.y);
        }
    }
    if (!(top > bottom && right > left)) return {};
    const double scale = (std::min)(54. / (right - left), 32. / (top - bottom));
    for (const auto& part : parts) {
        for (size_t i = 0; i + 2 < part.triangles.size(); i += 3) {
            double x[3], y[3];
            for (size_t j = 0; j < 3; ++j) {
                const auto index = part.triangles[i + j];
                if (index >= part.points.size()) return {};
                const auto& v = part.points[index];
                x[j] = 28. + (v.z - (left + right) * .5) * scale;
                y[j] = 17. + ((top + bottom) * .5 - v.y) * scale;
            }
            const int first = static_cast<int>((std::min)({y[0], y[1], y[2]}));
            const int last = static_cast<int>((std::max)({y[0], y[1], y[2]}));
            for (int r = first; r <= last; ++r) {
                double lo = 56., hi = -1.;
                for (int j = 0; j < 3; ++j) {
                    const int k = (j + 1) % 3;
                    if ((y[j] > r + .5) == (y[k] > r + .5)) continue;
                    const double u = (r + .5 - y[j]) / (y[k] - y[j]);
                    const double at = x[j] + (x[k] - x[j]) * u;
                    lo = (std::min)(lo, at);
                    hi = (std::max)(hi, at);
                }
                for (int col = static_cast<int>(lo); col <= hi; ++col) card.mask[r][col] = true;
            }
        }
    }
    if (rig.isBird) card.family = "Birds";
    else if (id == "bear") card.family = "Bears";
    else if (id == "cat" || id == "lynx" || id == "puma") card.family = "Cats";
    else if (id == "horse" || id == "red_deer" || id == "mountain_goat" || id == "boar") card.family = "Hoofed animals";
    else if (id == "hare" || id == "squirrel") card.family = "Small mammals";
    else card.family = "Canines";
    return card;
}

void thumbnail(const Card& card, ImVec2 origin, float height) {
    const float s = height / Card::height;
    const auto color = ImGui::GetColorU32(ImGuiCol_Text);
    for (int y = 0; y < Card::height; ++y) {
        for (int x = 0; x < Card::width;) {
            if (!card.mask[y][x]) {
                ++x;
                continue;
            }
            const int first = x;
            while (x < Card::width && card.mask[y][x]) ++x;
            ImGui::GetWindowDrawList()->AddRectFilled(
                {origin.x + first * s, origin.y + y * s},
                {origin.x + x * s, origin.y + (y + 1) * s}, color);
        }
    }
}

void pickBody(const Json& row) {
    ui.body = row.at("body").get<std::string>();
    ui.height = row.value("default_height", 0.f);
    std::string name;
    if (accept(rtapi::getNextRigName(ui.body, name))) {
        std::snprintf(ui.name, sizeof(ui.name), "%s", name.c_str());
    }
}

void catalog() {
    static std::map<std::string, Card> cards;
    Json bodies;
    if (!rtapi::listRigBodies(bodies) || bodies.empty()) {
        ImGui::TextWrapped("Check assets/characters/bodies and the matching rig files.");
        return;
    }
    for (const auto& row : bodies) {
        if (!row.value("rig_found", false)) continue;
        const auto id = row.at("body").get<std::string>();
        if (!cards.count(id)) cards.emplace(id, makeCard(id, row.value("template_id", "")));
    }
    ImGui::TextDisabled("Search species");
    ui.search.Draw("##SpeciesSearch", -1);
    const float line = ImGui::GetTextLineHeightWithSpacing();
    const float availY = ImGui::GetContentRegionAvail().y;
    const float reserveFooter = ui.body.empty() ? line * 11.f : line * 16.f;
    const float listHeight = (std::max)(line * 14.f, availY - reserveFooter);
    ImGui::BeginChild("Species", ImVec2(0, listHeight), true);
    for (const char* group : {"Canines", "Bears", "Cats", "Hoofed animals", "Small mammals", "Birds"}) {
        bool header = false;
        for (const auto& row : bodies) {
            const auto id = row.at("body").get<std::string>();
            const auto found = cards.find(id);
            if (found == cards.end() || found->second.family != group) continue;
            const auto label = row.value("label", id);
            if (!ui.search.PassFilter(label.c_str()) && !ui.search.PassFilter(id.c_str())) continue;
            if (!header) ImGui::SeparatorText(group);
            header = true;
            ImGui::PushID(id.c_str());
            const auto origin = ImGui::GetCursorScreenPos();
            const float h = 2.f * line;
            const bool requested = id == ui.requested;
            const bool isSelected = (ui.body == id || requested);
            if (ImGui::Selectable("##Species", isSelected, 0, {0, h}) || requested) {
                pickBody(row);
                if (requested) ImGui::SetScrollHereY(.5f);
                ui.requested.clear();
            }
            thumbnail(found->second, origin, h);
            const float x = origin.x + 1.8f * h;
            auto* draw = ImGui::GetWindowDrawList();
            draw->AddText({x, origin.y}, ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
            char size[40];
            std::snprintf(size, sizeof(size), "%.3f m", row.value("default_height", 0.));
            draw->AddText({x, origin.y + line}, ImGui::GetColorU32(ImGuiCol_TextDisabled), size);
            if (isSelected) {
                const float rx = ImGui::GetItemRectMax().x - ImGui::GetFontSize() * 1.1f;
                draw->AddCircleFilled({rx, origin.y + h * 0.5f}, 4.f,
                                      ImGui::GetColorU32(ImGuiCol_Text));
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s   %s", label.c_str(), size);
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    if (!ui.requested.empty()) {
        ui.message = "No matching body. Choose an available species.";
        ui.requested.clear();
    }
    if (ui.body.empty()) {
        ImGui::TextWrapped("Select a species to create a character.");
        return;
    }
    ImGui::TextUnformatted("Character name");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##Name", ui.name, sizeof(ui.name));
    ImGui::TextUnformatted("Height (m)");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputFloat("##Height", &ui.height, 0.01f, 0.1f, "%.3f");
    ImGui::BeginDisabled(!ui.name[0] || !(ui.height > 0));
    if (ImGui::Button("Create character", ImVec2(-1, 0))) {
        Json report;
        if (accept(rtapi::createRigBody(ui.name, ui.body, ui.height, report))) {
            choose(ui.name);
            ui.showNewCatalog = false;
            ui.stage = Animate;
            ui.motion.clear();
            ui.playWhenReady = true;
            std::string next;
            if (rtapi::getNextRigName(ui.body, next)) {
                std::snprintf(ui.name, sizeof(ui.name), "%s", next.c_str());
            }
        }
    }
    ImGui::EndDisabled();
}

std::string stripBonePrefix(const std::string& boneName, const std::string& character) {
    const std::string prefix = character + "_";
    if (!character.empty() && boneName.rfind(prefix, 0) == 0 && boneName.size() > prefix.size()) {
        return boneName.substr(prefix.size());
    }
    return boneName;
}

bool isFeatherBone(const std::string& shortName) {
    return shortName.find("feather") != std::string::npos ||
           shortName.find("covert") != std::string::npos ||
           shortName.find("plum") != std::string::npos;
}

void drawBoneSubtree(const std::string& character,
                     const std::string& boneName,
                     const std::unordered_map<std::string, std::vector<std::string>>& children,
                     const std::string& selectedBone,
                     bool allowFeathers,
                     const ImGuiTextFilter& filter,
                     int depth = 0) {
    const std::string label = stripBonePrefix(boneName, character);
    if (!allowFeathers && isFeatherBone(label)) {
        return;
    }
    const bool matchesSelf = filter.PassFilter(label.c_str());
    std::vector<std::string> visibleChildren;
    const auto it = children.find(boneName);
    if (it != children.end()) {
        for (const auto& child : it->second) {
            if (allowFeathers || !isFeatherBone(stripBonePrefix(child, character))) {
                visibleChildren.push_back(child);
            }
        }
    }
    const bool isSelected = (!selectedBone.empty() && selectedBone == boneName);
    const bool indentChildren = (depth < 2);
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow |
                               ImGuiTreeNodeFlags_OpenOnDoubleClick |
                               ImGuiTreeNodeFlags_SpanAvailWidth;
    if (isSelected) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }
    if (!filter.IsActive() || matchesSelf) {
        if (visibleChildren.empty()) {
            flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
            ImGui::TreeNodeEx(boneName.c_str(), flags, "%s", label.c_str());
            if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
                accept(rtapi::selectRigBone(character, boneName));
            }
            return;
        }
        if (depth < 2) {
            flags |= ImGuiTreeNodeFlags_DefaultOpen;
        }
        const bool open = ImGui::TreeNodeEx(boneName.c_str(), flags, "%s", label.c_str());
        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
            accept(rtapi::selectRigBone(character, boneName));
        }
        if (open) {
            if (!indentChildren) {
                ImGui::Unindent(ImGui::GetTreeNodeToLabelSpacing());
            }
            for (const auto& child : visibleChildren) {
                drawBoneSubtree(character, child, children, selectedBone, allowFeathers,
                                filter, depth + 1);
            }
            if (!indentChildren) {
                ImGui::Indent(ImGui::GetTreeNodeToLabelSpacing());
            }
            ImGui::TreePop();
        }
    } else {
        for (const auto& child : visibleChildren) {
            drawBoneSubtree(character, child, children, selectedBone, allowFeathers,
                            filter, depth);
        }
    }
}

void drawControlPicker(const std::string& character) {
    std::string jsonOut;
    if (!rtapi::listRigControlRig(character, jsonOut)) {
        return;
    }
    Json doc;
    try {
        doc = Json::parse(jsonOut);
    } catch (const std::exception&) {
        return;
    }
    if (!doc.contains("controls") || doc["controls"].empty()) {
        return;
    }
    const auto& controls = doc["controls"];
    ImGui::SeparatorText("Control picker");
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float w = (std::max)(140.f, avail.x);
    const float h = 110.f;
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + w, p0.y + h);
    auto* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, ImGui::GetColorU32(ImGuiCol_FrameBg), 4.f);
    dl->AddRect(p0, p1, ImGui::GetColorU32(ImGuiCol_Border), 4.f);

    // Normalized side-view silhouette picker coordinates for common controls.
    struct DotPos { const char* id; float u; float v; };
    static constexpr DotPos kDots[] = {
        {"root",       0.48f, 0.92f},
        {"body",       0.48f, 0.44f},
        {"hips",       0.28f, 0.42f},
        {"chest",      0.62f, 0.42f},
        {"spine",      0.45f, 0.36f},
        {"neck",       0.72f, 0.30f},
        {"head",       0.80f, 0.22f},
        {"jaw",        0.84f, 0.30f},
        {"ear_L",      0.78f, 0.12f},
        {"ear_R",      0.74f, 0.14f},
        {"look_at",    0.93f, 0.22f},
        {"tail",       0.12f, 0.48f},
        {"tail_tip",   0.06f, 0.56f},
        {"scapula_L",  0.65f, 0.36f},
        {"scapula_R",  0.59f, 0.36f},
        {"paw_FL",     0.66f, 0.82f},
        {"paw_FR",     0.60f, 0.82f},
        {"paw_HL",     0.30f, 0.82f},
        {"paw_HR",     0.24f, 0.82f},
        {"pole_FL",    0.72f, 0.62f},
        {"pole_FR",    0.55f, 0.62f},
        {"pole_HL",    0.34f, 0.62f},
        {"pole_HR",    0.19f, 0.62f},
        {"hand_L",     0.62f, 0.54f},
        {"hand_R",     0.36f, 0.54f},
        {"wing_L",     0.52f, 0.32f},
        {"wing_R",     0.44f, 0.32f},
        {"foot_L",     0.50f, 0.84f},
        {"foot_R",     0.42f, 0.84f},
    };
    const auto textCol = ImGui::GetColorU32(ImGuiCol_Text);
    const auto selCol = IM_COL32(255, 175, 50, 255);
    const auto leftCol = IM_COL32(90, 175, 255, 235);
    const auto rightCol = IM_COL32(255, 105, 105, 235);
    const auto centerCol = IM_COL32(245, 220, 100, 235);

    // Draw actual side-view body silhouette derived from the rig's body mesh behind the dots.
    std::vector<RigAuthoring::BoneView> bones;
    if (rtapi::listRigBones(character, bones) && !bones.empty() && !bones.front().template_id.empty()) {
        static std::map<std::string, Card> s_pickerCards;
        const std::string& tpl = bones.front().template_id;
        if (!s_pickerCards.count(tpl)) {
            s_pickerCards.emplace(tpl, makeCard(tpl, tpl));
        }
        const Card& sil = s_pickerCards.at(tpl);
        const float sw = w * 0.90f;
        const float sh = h * 0.86f;
        const float ox = p0.x + (w - sw) * 0.5f;
        const float oy = p0.y + (h - sh) * 0.5f;
        const float cx = sw / static_cast<float>(Card::width);
        const float cy = sh / static_cast<float>(Card::height);
        ImVec4 sc = ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
        sc.w *= 0.45f;
        const ImU32 silCol = ImGui::GetColorU32(sc);
        for (int y = 0; y < Card::height; ++y) {
            for (int x = 0; x < Card::width;) {
                if (!sil.mask[y][x]) {
                    ++x;
                    continue;
                }
                const int start = x;
                while (x < Card::width && sil.mask[y][x]) ++x;
                dl->AddRectFilled(
                    ImVec2(ox + start * cx, oy + y * cy),
                    ImVec2(ox + x * cx, oy + (y + 1) * cy),
                    silCol);
            }
        }
    }

    const bool shiftHeld = ImGui::GetIO().KeyShift;
    for (const auto& d : kDots) {
        const Json* match = nullptr;
        for (const auto& c : controls) {
            if (c.value("id", "") == d.id) {
                match = &c;
                break;
            }
        }
        if (!match) continue;
        const ImVec2 center(p0.x + d.u * w, p0.y + d.v * h);
        const bool isSel = (ui.selectedControl == d.id || match->value("selected", false));
        const std::string side = match->value("side", std::string("center"));
        const std::string mirrorId = match->value("mirror_id", std::string());
        const ImU32 sideColor = side == "left" ? leftCol : (side == "right" ? rightCol : centerCol);
        const float r = isSel ? 6.5f : 4.5f;
        ImGui::SetCursorScreenPos(ImVec2(center.x - 8.f, center.y - 8.f));
        ImGui::PushID(d.id);
        if (ImGui::InvisibleButton("##dot", ImVec2(16.f, 16.f))) {
            ui.selectedControl = d.id;
            std::string rOut;
            accept(rtapi::selectRigControl(character, d.id, shiftHeld, rOut));
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0) && !mirrorId.empty()) {
            ui.selectedControl = mirrorId;
            std::string rOut;
            accept(rtapi::selectRigControl(character, mirrorId, false, rOut));
        }
        const bool hovered = ImGui::IsItemHovered();
        if (hovered) {
            const std::string grp = match->value("group", std::string());
            if (!grp.empty()) {
                ImGui::SetTooltip("%s (%s)", match->value("label", std::string(d.id)).c_str(), grp.c_str());
            } else {
                ImGui::SetTooltip("%s", match->value("label", std::string(d.id)).c_str());
            }
        }
        dl->AddCircleFilled(center, hovered && !isSel ? r + 1.5f : r, isSel ? selCol : sideColor);
        dl->AddCircle(center, hovered && !isSel ? r + 1.5f : r, textCol, 0, isSel ? 2.f : 1.f);
        ImGui::PopID();
    }
    ImGui::SetCursorScreenPos(ImVec2(p0.x, p1.y + 4.f));
    ImGui::Dummy(ImVec2(w, 2.f));

    // Single searchable control list filling remaining rail height.
    static ImGuiTextFilter ctrlFilter;
    ctrlFilter.Draw("Search controls##CtrlSearch", -1);
    const float listH = (std::max)(180.f, ImGui::GetContentRegionAvail().y - 96.f);
    ImGui::BeginChild("RailControls", ImVec2(0, listH), true);
    for (const auto& c : controls) {
        const std::string id = c.value("id", "");
        const std::string label = c.value("label", id);
        const std::string mirrorId = c.value("mirror_id", std::string());
        if (!ctrlFilter.PassFilter(label.c_str()) && !ctrlFilter.PassFilter(id.c_str())) continue;
        const bool sel = (ui.selectedControl == id || c.value("selected", false));
        ImGui::PushID(id.c_str()); // Two controls may share a display label.
        if (ImGui::Selectable(label.c_str(), sel)) {
            ui.selectedControl = id;
            std::string rOut;
            accept(rtapi::selectRigControl(character, id, shiftHeld, rOut));
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0) && !mirrorId.empty()) {
            ui.selectedControl = mirrorId;
            std::string rOut;
            accept(rtapi::selectRigControl(character, mirrorId, false, rOut));
        }
        ImGui::PopID();
    }
    ImGui::EndChild();
}

void skeleton(const std::string& character) {
    const std::string shading = currentShadingMode();
    const float halfW = (std::max)(1.f, (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f);
    for (int i = 0; i < 2; ++i) {
        const char* mode = i == 0 ? "solid" : "material";
        const bool active = (shading == mode);
        if (i > 0) ImGui::SameLine();
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(mode, ImVec2(halfW, 0))) {
            accept(rtapi::setViewportShading(mode));
        }
        if (active) {
            ImGui::PopStyleColor();
        }
    }
    bool visible = false;
    if (rtapi::getRigOverlayVisible(visible) && ImGui::Checkbox("Bones", &visible)) {
        accept(rtapi::setRigOverlayVisible(visible));
    }
    ImGui::SameLine();
    if (rtapi::getRigWeightMapVisible(visible) && ImGui::Checkbox("Weights", &visible)) {
        accept(rtapi::setRigWeightMapVisible(visible));
    }
    std::vector<RigAuthoring::BoneView> bones;
    if (!rtapi::listRigBones(character, bones) || bones.empty()) {
        return;
    }
    RigAuthoring::BoneView current;
    bool found = false;
    rtapi::getSelectedRigBone(current, found);
    const std::string selectedBone = found ? current.name : std::string{};

    std::unordered_map<std::string, bool> known;
    std::unordered_map<std::string, std::vector<std::string>> children;
    std::vector<std::string> roots;
    std::vector<std::string> featherBones;
    for (const auto& bone : bones) {
        known[bone.name] = true;
    }
    for (const auto& bone : bones) {
        if (isFeatherBone(stripBonePrefix(bone.name, character))) {
            featherBones.push_back(bone.name);
        }
        if (bone.parent.empty() || !known.count(bone.parent)) {
            roots.push_back(bone.name);
        } else {
            children[bone.parent].push_back(bone.name);
        }
    }
    static ImGuiTextFilter boneFilter;
    boneFilter.Draw("Search bones##BoneSearch", -1);
    ImGui::BeginChild("BoneTree", ImVec2(0, 260.f), true);
    for (const auto& root : roots) {
        drawBoneSubtree(character, root, children, selectedBone, false, boneFilter, 0);
    }
    if (!featherBones.empty()) {
        char groupLabel[64];
        std::snprintf(groupLabel, sizeof(groupLabel), "Feathers & Coverts (%zu)", featherBones.size());
        if (ImGui::TreeNodeEx("FeatherGroup", ImGuiTreeNodeFlags_SpanAvailWidth, "%s", groupLabel)) {
            for (const auto& fb : featherBones) {
                const std::string shortName = stripBonePrefix(fb, character);
                if (ImGui::Selectable(shortName.c_str(), selectedBone == fb)) {
                    accept(rtapi::selectRigBone(character, fb));
                }
            }
            ImGui::TreePop();
        }
    }
    ImGui::EndChild();
}

void surface(const std::string& character) {
    const auto mesh = character + "_Body";
    std::vector<rtapi::HairGroomInfo> all;
    const auto status = rtapi::listHairGrooms(all);
    if (!status) {
        accept(status);
        return;
    }
    const auto it = std::find_if(all.begin(), all.end(), [&](const auto& groom) {
        return groom.bound_mesh == mesh && groom.settings.use_mesh_map;
    });
    if (it == all.end()) {
        ImGui::TextWrapped("Use the body's length, direction and color maps.");
        if (ImGui::Button("Add fur", ImVec2(-1, 0))) {
            rtapi::HairSettings settings;
            settings.use_mesh_map = true;
            settings.length = 1.f;
            rtapi::HairGroomInfo groom;
            accept(rtapi::createHairGroom(mesh, character + "_Fur", settings, groom));
        }
        return;
    }
    auto settings = it->settings;
    bool show = it->visible;
    if (ImGui::Checkbox("Show fur", &show)) {
        accept(rtapi::updateHairGroom(it->name, settings, &show));
    }
    if (ImGui::Button("Remove fur")) {
        ImGui::OpenPopup("Remove mapped fur?");
    }
    if (ImGui::BeginPopup("Remove mapped fur?")) {
        ImGui::TextUnformatted("Remove this groom?");
        if (ImGui::Button("Remove")) {
            accept(rtapi::removeHairGroom(it->name));
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    // Commit a drag once. A groom regeneration is expensive and owns one undo entry.
    auto field = [](const char* label, float& value, float low, float high, const char* format) {
        ImGuiStorage* storage = ImGui::GetStateStorage();
        const ImGuiID key = ImGui::GetID(label);
        float pending = storage->GetFloat(key, value);
        ImGui::SliderFloat(label, &pending, low, high, format, ImGuiSliderFlags_AlwaysClamp);
        const bool commit = ImGui::IsItemDeactivatedAfterEdit();
        if (commit) {
            value = pending;
        }
        storage->SetFloat(key, ImGui::IsItemActive() ? pending : value);
        return commit;
    };
    float guides = static_cast<float>(settings.guide_count);
    bool edit = field("Density", guides, 100.f, 30000.f, "%.0f");
    settings.guide_count = static_cast<uint32_t>(guides + .5f);
    edit |= field("Lift", settings.lift, 0.f, 1.f, "%.2f");
    edit |= field("Length", settings.length, .05f, 3.f, "%.2fx");
    if (edit) {
        accept(rtapi::updateHairGroom(it->name, settings));
    }
    if (ImGui::Button("Bake game cards", ImVec2(-1, 0))) {
        rtapi::HairCardsRequest request;
        request.groom = it->name;
        Json output;
        accept(rtapi::bakeHairCards(request, output), "Cards added. Undo to restore strands.");
    }
    if (ImGui::Button("Oyun kurku pisir", ImVec2(-1, 0))) {
        rtapi::GameFurRequest request;
        request.character = character;
        Json output;
        accept(rtapi::bakeGameFur(request, output), "Game fur baked. Undo to restore.");
    }
}

void face(const std::string& character) {
    Json state;
    const auto status = rtapi::faceMotionCommand("get", {{"character", character}}, state);
    if (!status || state.value("status", "") != "ready") {
        ImGui::TextWrapped("%s", status ? "Select a rig with facial joints." : status.error.c_str());
        return;
    }
    Json patch = {{"character", character}};
    bool enabled = state.at("enabled");
    if (ImGui::Checkbox("Animate face", &enabled)) {
        patch["enabled"] = enabled;
    }
    const auto expression = state.value("expression", "calm");
    if (ImGui::BeginCombo("Expression", expression.c_str())) {
        for (auto preset : {"calm", "alert", "pant", "snarl", "bite", "howl", "pain"}) {
            if (ImGui::Selectable(preset, expression == preset)) {
                patch["expression"] = preset;
            }
        }
        ImGui::EndCombo();
    }
    float strength = state.at("strength"), jaw = state.at("jaw");
    if (ImGui::SliderFloat("Strength", &strength, 0, 1)) {
        patch["strength"] = strength;
    }
    if (ImGui::SliderFloat("Jaw", &jaw, 0, 35, "%.1f deg")) {
        patch["jaw"] = jaw;
    }
    const auto tongue = state.value("tongue", "rest");
    if (ImGui::BeginCombo("Tongue", tongue.c_str())) {
        for (auto value : {"rest", "pant", "lick"}) {
            if (ImGui::Selectable(value, tongue == value)) {
                patch["tongue"] = value;
            }
        }
        ImGui::EndCombo();
    }
    float target[3] = {0, 1, 2};
    bool gaze = state.at("target").is_array();
    if (gaze) {
        for (int i = 0; i < 3; ++i) {
            target[i] = state["target"][i].get<float>();
        }
    }
    if (ImGui::Checkbox("Look at world point", &gaze)) {
        patch["target"] = gaze ? Json::array({0, 1, 2}) : Json(nullptr);
    }
    if (gaze) {
        ImGui::SetNextItemWidth(-1);
        if (ImGui::DragFloat3("##XYZ", target, .01f)) {
            patch["target"] = {target[0], target[1], target[2]};
        }
    }
    if (ImGui::Button("Reset face", ImVec2(-1, 0))) {
        patch = {{"character", character}, {"enabled", false}, {"target", nullptr},
                 {"expression", "calm"}, {"strength", 1}};
    }
    if (patch.size() > 1) {
        accept(rtapi::faceMotionCommand("set", patch, state));
    }
}

void strips(const Json& contacts, float cursor) {
    for (const char* leg : {"left_front", "right_front", "left_hind", "right_hind"}) {
        if (!contacts.contains(leg)) {
            continue;
        }
        const auto color = leg[0] == 'l' ? IM_COL32(235, 150, 65, 255) : IM_COL32(72, 160, 233, 255);
        ImGui::TextUnformatted(leg);
        ImGui::SameLine(ImGui::GetFontSize() * 7);
        const auto p = ImGui::GetCursorScreenPos();
        const float w = (std::max)(1.f, ImGui::GetContentRegionAvail().x);
        const float h = ImGui::GetTextLineHeight();
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(p, {p.x + w, p.y + h}, ImGui::GetColorU32(ImGuiCol_FrameBg));
        for (const auto& range : contacts[leg]) {
            draw->AddRectFilled({p.x + w * range[0].get<float>(), p.y + 2},
                                {p.x + w * range[1].get<float>(), p.y + h - 2}, color, 2);
        }
        const float x = p.x + w * cursor;
        draw->AddLine({x, p.y}, {x, p.y + h}, ImGui::GetColorU32(ImGuiCol_Text), 2);
        ImGui::Dummy({w, h});
    }
}

bool birdRig(const std::string& id) {
    for (const auto& body : RigBody::definitions()) {
        if (body.value("rig", "") == id) return body.value("plan", "") == "bird";
    }
    return false;
}

constexpr const char* previewClip = "CharacterStudio_Preview";

const Json* motionRow(const std::string& name) {
    for (const auto& row : ui.choices) {
        if (row.value("motion", "") == name) return &row;
    }
    return nullptr;
}

std::string motionLabel(const std::string& name) {
    if (name == "flap_glide") return "Flap and glide";
    if (name == "settle") return "Fold wings";
    if (name == "unfold") return "Open wings";
    std::string label = name;
    std::replace(label.begin(), label.end(), '_', ' ');
    if (!label.empty()) label[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(label[0])));
    return label;
}

// Clips can only be written in pose mode; the panel always hands the scene back.
bool writeClip(const std::string& character, const RigAuthoring::BoneView& rig,
               const std::string& clip, const RigAuthoring::BodyMotionSettings& settings) {
    std::string mode, active;
    if (!accept(rtapi::getRigMode(mode, active))) return false;
    if (mode != "scene" && active != character && !accept(rtapi::setRigMode("scene"))) return false;
    if ((mode != "pose" || active != character) && !accept(rtapi::setRigMode("pose", character))) return false;
    const auto created = rtapi::createRigMotionClip(character, clip, settings, rig.rig_revision);
    const auto returned = rtapi::setRigMode("scene");
    rtapi::selectRigBone(character, rig.name);
    requestOpen();
    return accept(created) && accept(returned);
}

bool runTimeline(bool play) {
    try {
        rtapi::setTimelinePlaying(play);
        return true;
    } catch (const std::exception& e) {
        ui.message = e.what();
        return false;
    }
}

// Plays through the scene timeline, not by scrubbing poses: soft tissue, face and
// secondary motion only advance with the real clock.
void playMotion(const std::string& character, const RigAuthoring::BoneView& rig,
                const RigAuthoring::BodyMotionSettings& base, const Json& transport) {
    ui.playingClip.clear();
    if (!accept(rtapi::previewRigMotion(character, base, -1, ui.report))) return;
    auto settings = base;
    const double seconds = (std::max)(.05, ui.report.value("seconds", 1.));
    if (ui.report.value("loops", true)) {
        const double range = (transport.value("end_frame", 250) - transport.value("start_frame", 0)) /
                             (std::max)(1., transport.value("fps", 24.));
        settings.cycles = std::clamp(static_cast<int>(std::ceil(range / seconds)), 1, 64);
    }
    runTimeline(false);
    if (!writeClip(character, rig, previewClip, settings)) return;
    if (!accept(rtapi::setRigPoseView(character, "animated"))) return;
    if (!accept(rtapi::setFrame(transport.value("start_frame", 0)))) return;
    if (runTimeline(true)) ui.playingClip = ui.motion;
}

void motionList(const std::string& character, const RigAuthoring::BoneView& rig, const Json& transport) {
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    std::string clicked;
    bool first = true;
    for (const auto& row : ui.choices) {
        const auto name = row.at("motion").get<std::string>();
        const auto label = motionLabel(name);
        const float width = ImGui::CalcTextSize(label.c_str()).x + 2 * ImGui::GetStyle().FramePadding.x;
        if (!first && ImGui::GetItemRectMax().x + gap + width < right) ImGui::SameLine();
        first = false;
        const bool isCurrent = ui.motion == name;
        if (isCurrent) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        ImGui::PushID(name.c_str());
        if (ImGui::Button(label.c_str())) clicked = name;
        ImGui::PopID();
        if (isCurrent) ImGui::PopStyleColor();
    }
    if (ui.playWhenReady && clicked.empty()) clicked = ui.motion;
    ui.playWhenReady = false;
    if (clicked.empty()) return;
    ui.motion = clicked;
    RigAuthoring::BodyMotionSettings settings;
    settings.definition = rig.template_id;
    settings.motion = clicked;
    playMotion(character, rig, settings, transport);
}

void playback(const std::string& character, const RigAuthoring::BoneView& rig, const Json& transport) {
    RigAuthoring::BodyMotionSettings settings;
    settings.definition = rig.template_id;
    settings.motion = ui.motion;
    const int start = transport.value("start_frame", 0);
    const int end = (std::max)(start + 1, transport.value("end_frame", 250));
    int frame = transport.value("frame", start);
    const bool loaded = !ui.playingClip.empty() && ui.playingClip == ui.motion;
    if (ImGui::Button(ui.playing ? "Pause" : "Play")) {
        if (ui.playing) {
            runTimeline(false);
        } else if (loaded && frame < end) {
            runTimeline(true);
        } else {
            playMotion(character, rig, settings, transport);
        }
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!loaded);
    if (ImGui::Button("Stop")) {
        runTimeline(false);
        accept(rtapi::setFrame(start));
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Save clip")) {
        runTimeline(false);
        if (writeClip(character, rig, ui.motion, settings)) {
            ui.playingClip.clear();
            ui.message = "Saved clip: " + ui.motion;
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Stores one cycle of this motion as a named clip on the character.");
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%s", motionLabel(ui.motion).c_str());
    if (!loaded || !ui.report.contains("metrics")) return;

    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##Frame", &frame, start, end, "Frame %d")) {
        runTimeline(false);
        accept(rtapi::setFrame(frame));
    }
    const auto& metrics = ui.report["metrics"];
    if (metrics.contains("contacts")) {
        const double seconds = (std::max)(.05, ui.report.value("seconds", 1.));
        double cycle = (frame - start) / (std::max)(1., transport.value("fps", 24.)) / seconds;
        cycle = ui.report.value("loops", true) ? cycle - std::floor(cycle) : (std::min)(cycle, 1.);
        strips(metrics["contacts"], static_cast<float>(cycle));
        if (metrics.contains("outside_limits") && ImGui::TreeNode("Motion check")) {
            ImGui::TextWrapped("Slip %.3f mm/frame    Limits exceeded: %d",
                               metrics.value("slip_per_frame", 0.) * 1000,
                               static_cast<int>(metrics.at("outside_limits").size()));
            ImGui::TreePop();
        }
    }
}

void motion(const std::string& character) {
    std::vector<RigAuthoring::BoneView> bones;
    if (!rtapi::listRigBones(character, bones) || bones.empty()) {
        return;
    }
    const auto& rig = bones.front();
    // Listing a library solves every clip. Cache only this read-only, file-backed catalogue.
    if (ui.library != rig.template_id || ui.choices.is_null()) {
        if (!accept(rtapi::listRigMotions(ui.choices, rig.template_id))) {
            return;
        }
        ui.library = rig.template_id;
    }
    if (ui.choices.empty()) {
        ImGui::TextWrapped("No motion library for this rig.");
        return;
    }
    if (ui.reportFor != character) {
        ui.reportFor = character;
        ui.motion.clear();
        ui.report.clear();
        ui.playingClip.clear();
    }
    if (!motionRow(ui.motion)) {
        ui.motion = motionRow("walk") ? "walk" : motionRow("flap") ? "flap"
            : ui.choices.front().at("motion").get<std::string>();
    }
    Json transport;
    try {
        transport = rtapi::timelineTransport();
    } catch (const std::exception& e) {
        ImGui::TextWrapped("%s", e.what());
        return;
    }
    ui.playing = !ui.playingClip.empty() && transport.value("playing", false);

    // Wide dock: motions left, playback right. Narrow: playback stays on top, always in reach.
    const auto avail = ImGui::GetContentRegionAvail();
    const float line = ImGui::GetFrameHeightWithSpacing();
    if (avail.x > ImGui::GetFontSize() * 44.f) {
        const float height = (std::max)(line * 6.f, avail.y - line * 1.5f);
        if (ImGui::BeginChild("Motions", ImVec2(avail.x * .5f, height), true)) {
            motionList(character, rig, transport);
        }
        ImGui::EndChild();
        ImGui::SameLine();
        if (ImGui::BeginChild("Playback", ImVec2(0, height), true)) {
            playback(character, rig, transport);
        }
        ImGui::EndChild();
    } else {
        playback(character, rig, transport);
        ImGui::SeparatorText("Motions");
        motionList(character, rig, transport);
    }
}

void inspectorControl(const std::string& character) {
    std::string jsonOut;
    if (!rtapi::listRigControlRig(character, jsonOut)) {
        ImGui::TextDisabled("No control rig available.");
        return;
    }
    Json doc;
    try {
        doc = Json::parse(jsonOut);
    } catch (const std::exception&) {
        return;
    }
    const auto& controls = doc["controls"];
    if (controls.empty()) {
        ImGui::TextDisabled("No controls derived.");
        return;
    }
    const Json* active = nullptr;
    for (const auto& c : controls) {
        if (!ui.selectedControl.empty() && c.value("id", "") == ui.selectedControl) {
            active = &c;
            break;
        }
        if (!active && c.value("selected", false)) {
            active = &c;
        }
    }
    if (!active) {
        active = &controls[0];
    }
    const std::string cid = active->value("id", "");
    const std::string label = active->value("label", cid);
    const std::string binding = active->value("binding", "fk");
    ImGui::SeparatorText(label.c_str());
    ImGui::TextDisabled("ID: %s   Binding: %s   Side: %s",
                        cid.c_str(), binding.c_str(), active->value("side", "center").c_str());
    if (ImGui::Button("Reset")) {
        std::string rOut;
        accept(rtapi::resetRigControl(character, cid, rOut), "Control reset");
    }
    const std::string mirrorId = active->value("mirror_id", "");
    if (!mirrorId.empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Mirror")) {
            std::string rOut;
            accept(rtapi::mirrorRigControl(character, cid, rOut), "Mirrored");
        }
    }
    const auto& values = (*active)["values"];
    if (binding == "ik" || binding == "aim" || binding == "pole") {
        if (binding != "pole") {
            bool en = values.value("enabled", true);
            if (ImGui::Checkbox("IK Enabled", &en)) {
                Json payload = {{"enabled", en}};
                std::string rOut;
                accept(rtapi::setRigControl(character, cid, payload.dump(), rOut));
            }
        }
        float pos[3] = {
            values.value("tx", 0.0f),
            values.value("ty", 0.0f),
            values.value("tz", 0.0f),
        };
        if (ImGui::DragFloat3(binding == "pole" ? "Pole" : "Position", pos, 0.005f, -10.f, 10.f, "%.3f")) {
            Json payload = {{"tx", pos[0]}, {"ty", pos[1]}, {"tz", pos[2]}};
            if (binding != "pole") {
                payload["enabled"] = true;
            }
            std::string rOut;
            accept(rtapi::setRigControl(character, cid, payload.dump(), rOut));
        }
        if (binding != "pole") {
            float rot[3] = {
                values.value("rx", 0.0f),
                values.value("ry", 0.0f),
                values.value("rz", 0.0f),
            };
            if (ImGui::DragFloat3("Rotation (deg)", rot, 0.5f, -180.f, 180.f, "%.1f")) {
                Json payload = {{"rx", rot[0]}, {"ry", rot[1]}, {"rz", rot[2]}, {"enabled", true}};
                std::string rOut;
                accept(rtapi::setRigControl(character, cid, payload.dump(), rOut));
            }
            if (values.value("limited", false)) {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.25f, 1.0f), "(limited)");
            }
            float w = values.value("ik_weight", 1.0f);
            if (ImGui::SliderFloat("IK weight", &w, 0.0f, 1.0f, "%.2f")) {
                Json payload = {{"ik_weight", w}, {"enabled", true}};
                std::string rOut;
                accept(rtapi::setRigControl(character, cid, payload.dump(), rOut));
            }
        }
    } else if (binding == "driven") {
        ImGui::TextDisabled("Driven control binding pending.");
    } else {
        bool hasTrans = false;
        if (active->contains("channels")) {
            for (const auto& ch : (*active)["channels"]) {
                if (ch.value("id", "") == "tx") {
                    hasTrans = true;
                    break;
                }
            }
        }
        if (hasTrans) {
            float pos[3] = {
                values.value("tx", 0.0f),
                values.value("ty", 0.0f),
                values.value("tz", 0.0f),
            };
            if (ImGui::DragFloat3("Offset (m)", pos, 0.005f, -10.f, 10.f, "%.3f")) {
                Json payload = {{"tx", pos[0]}, {"ty", pos[1]}, {"tz", pos[2]}};
                std::string rOut;
                accept(rtapi::setRigControl(character, cid, payload.dump(), rOut));
            }
        }
        float rot[3] = {
            values.value("rx", 0.0f),
            values.value("ry", 0.0f),
            values.value("rz", 0.0f),
        };
        if (ImGui::DragFloat3("Rotation (deg)", rot, 0.5f, -180.f, 180.f, "%.1f")) {
            Json payload = {{"rx", rot[0]}, {"ry", rot[1]}, {"rz", rot[2]}};
            std::string rOut;
            accept(rtapi::setRigControl(character, cid, payload.dump(), rOut));
        }
    }
}

void cinematicAnatomyDisplay(const std::string& character) {
    Json report;
    const auto status = rtapi::getCinematicAnatomy(character, report);
    if (!status.ok) {
        ImGui::TextWrapped("Anatomy unavailable: %s", status.error.c_str());
        return;
    }
    const auto apply = [&](const Json& settings) {
        Json updated;
        if (accept(rtapi::setCinematicAnatomy(character, settings, updated))) {
            report = std::move(updated);
        }
    };
    static constexpr const char* qualityValues[] = {"game", "cinematic"};
    static constexpr const char* qualityLabels[] = {"Game (current body)", "Cinematic"};
    auto quality = report.value("quality", std::string("game"));
    const float labelWidth = ImGui::GetFontSize() * 4.f;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Quality");
    ImGui::SameLine(labelWidth);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##AnatomyQuality", quality == "cinematic" ? qualityLabels[1] : qualityLabels[0])) {
        for (int i = 0; i < 2; ++i) {
            const bool selected = quality == qualityValues[i];
            if (ImGui::Selectable(qualityLabels[i], selected)) {
                apply({{"quality", qualityValues[i]}});
            }
            if (selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    quality = report.value("quality", std::string("game"));
    const bool cinematic = quality == "cinematic";
    const auto loadError = report.value("last_error", std::string{});
    if (!loadError.empty()) {
        ImGui::TextColored(ImVec4(1.f, .50f, .28f, 1.f), "Anatomy asset unavailable");
        ImGui::TextWrapped("%s", loadError.c_str());
        ImGui::TextWrapped("The existing game body is kept.");
    }

    static constexpr const char* viewValues[] = {"skin", "muscle", "bone", "xray"};
    static constexpr const char* viewLabels[] = {"Skin", "Muscles", "Skeleton", "X-ray"};
    std::string view = report.value("view", std::string("skin"));
    int shown = 0;
    for (int i = 0; i < 4; ++i) if (view == viewValues[i]) shown = i;
    ImGui::BeginDisabled(!cinematic);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("View");
    ImGui::SameLine(labelWidth);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##AnatomyView", viewLabels[shown])) {
        for (int i = 0; i < 4; ++i) {
            const bool selected = shown == i;
            if (ImGui::Selectable(viewLabels[i], selected)) {
                apply({{"view", viewValues[i]}});
            }
            if (selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    if (!cinematic) {
        return;
    }
    if (!ImGui::TreeNode("Muscle and swing")) {
        return;
    }
    float effort = report.value("effort_multiplier", .8f);
    ImGui::TextUnformatted("Effort multiplier");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderFloat("##AnatomyEffort", &effort, 0.f, 2.f, "%.2f")) {
        apply({{"effort_multiplier", effort}});
    }
    Json swing = report.value("swing", Json::object());
    bool enabled = swing.value("enabled", true);
    float amount = swing.value("amount", 1.f);
    bool swingChanged = ImGui::Checkbox("Soft tissue swing", &enabled);
    ImGui::BeginDisabled(!enabled);
    ImGui::TextUnformatted("Swing amount");
    ImGui::SetNextItemWidth(-1);
    swingChanged |= ImGui::SliderFloat("##AnatomySwing", &amount, 0.f, 2.f, "%.2f");
    ImGui::EndDisabled();
    if (swingChanged) {
        apply({{"swing", {{"enabled", enabled}, {"amount", amount}}}});
    }
    ImGui::TreePop();
}

void inspector(UIContext& ctx, const std::string& character) {
    if (character.empty()) {
        ImGui::TextWrapped("Create or select a character first.");
        return;
    }
    ImGui::PushID(character.c_str());
    // Shared rig sections reuse plain labels, so each one gets its own ID scope.
    const auto section = [](const char* id, auto&& draw) {
        ImGui::PushID(id);
        draw();
        ImGui::PopID();
    };
    if (ui.stage == Build) {
        if (ui.buildStep == Surface) {
            surface(character);
        } else if (ui.buildStep == Face) {
            face(character);
        } else if (ui.buildStep == Skinning) {
            static std::string skinTargetMesh;
            section("Weights", [&] { RigUI::drawRigWeightMapControls(ctx); });
            section("Fitting", [&] { RigUI::drawRigFitting(ctx, character, skinTargetMesh); });
            section("Binding", [&] { RigUI::drawRigBinding(ctx, character, skinTargetMesh); });
        } else {
            section("PoseView", [&] { RigUI::drawRigPoseViewControls(ctx, character); });
            section("Bones", [&] { skeleton(character); });
            section("Joints", [&] { RigUI::drawRigJointProfile(ctx, character); });
            section("Anatomy", [&] { RigUI::drawRigAnatomy(ctx, character); });
            section("Mirror", [&] { RigUI::drawRigMirror(ctx, character); });
            if (UIWidgets::CollapsingHeader("Advanced rig editing")) {
                section("Advanced", [&] { RigUI::drawRigEditing(ctx); });
            }
        }
    } else if (ui.stage == Control) {
        section("Control", [&] { inspectorControl(character); });
        section("PoseKeys", [&] { RigUI::drawRigPoseAuthoring(ctx); });
    } else if (ui.stage == Animate) {
        section("Motion", [&] { motion(character); });
        if (UIWidgets::CollapsingHeader("Retarget from another character")) {
            section("Retarget", [&] { RigUI::drawMapping(ctx); });
        }
    } else {
        ImGui::TextWrapped("Test mode: run physics and playback checks in the viewport.");
    }
    ImGui::PopID();
}

bool narrow() {
    return ImGui::GetMainViewport()->Size.x < 1280;
}
} // namespace

void request(const std::string& species) {
    ui.requested = species.substr(species.find_last_of('.') + 1);
    ui.search.Clear();
    ui.body.clear();
    ui.stage = Build;
    ui.buildStep = Skeleton;
    ui.showNewCatalog = true;
    ui.playing = false;
    requestOpen();
}

void requestOpen() {
    ui.focus = true;
}

bool takeRequest() {
    const bool requested = ui.focus;
    ui.focus = false;
    return requested;
}

void drawRail(UIContext& ctx) {
    ImGui::TextUnformatted("Character Studio");
    ImGui::SameLine();
    if (ImGui::SmallButton("+##NewCharacter")) {
        ui.showNewCatalog = !ui.showNewCatalog;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("New character from species catalog");
    }
    std::vector<std::string> characters;
    rtapi::listRigCharacters(characters);
    if (ui.showNewCatalog || characters.empty()) {
        if (UI::Authoring::beginCard("body", "Species")) {
            catalog();
            UI::Authoring::endCard();
        }
    }
    const auto current = selected();
    const bool studio = isolated();
    ImGui::BeginDisabled(!studio && current.empty());
    if (ImGui::Button(studio ? "Return to scene" : "Studio view", ImVec2(-1, 0))) {
        accept(rtapi::characterStudioView(studio ? std::string{} : current));
    }
    ImGui::EndDisabled();
    if (characters.empty()) {
        if (!ui.message.empty()) ImGui::TextWrapped("%s", ui.message.c_str());
        return;
    }
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##Character", current.empty() ? "Select character" : current.c_str())) {
        for (const auto& name : characters) {
            if (ImGui::Selectable(name.c_str(), name == current)) {
                choose(name);
            }
        }
        ImGui::EndCombo();
    }
    std::vector<RigAuthoring::BoneView> bones;
    const bool hasBones = !current.empty() && rtapi::listRigBones(current, bones) && !bones.empty();
    const bool bird = hasBones && birdRig(bones.front().template_id);
    const bool hasTemplate = hasBones && !bones.front().template_id.empty();
    if (bird && (ui.buildStep == Surface || ui.buildStep == Face)) ui.buildStep = Skeleton;
    if (!hasTemplate && ui.buildStep == Proportions) ui.buildStep = Skeleton;

    if (!current.empty()) {
        ImGui::PushID("Look");
        cinematicAnatomyDisplay(current);
        ImGui::PopID();
    }

    static constexpr const char* modeLabels[] = {"Build", "Control", "Animate"};
    ImGui::SeparatorText("Mode");
    const float modeBtnW = (std::max)(
        40.f, (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 2.f) / 3.f);
    for (int i = 0; i < 3; ++i) {
        if (i > 0) ImGui::SameLine();
        const bool active = (static_cast<int>(ui.stage) == i);
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(modeLabels[i], ImVec2(modeBtnW, 0))) {
            ui.stage = static_cast<Stage>(i);
            ui.playing = false;
            ui.message.clear();
        }
        if (active) {
            ImGui::PopStyleColor();
        }
    }

    if (ui.stage == Build) {
        static constexpr const char* stepLabels[] = {"Proportions", "Skeleton", "Skinning", "Surface", "Face"};
        ImGui::SeparatorText("Build Step");
        for (int s = 1; s < 5; ++s) { // Proportions hidden until implemented
            if (bird && (s == Surface || s == Face)) continue;
            const bool active = (static_cast<int>(ui.buildStep) == s);
            if (ImGui::Selectable(stepLabels[s], active, ImGuiSelectableFlags_SpanAllColumns)) {
                ui.buildStep = static_cast<BuildStep>(s);
                ui.message.clear();
            }
        }
    } else if (ui.stage == Control && !current.empty()) {
        drawControlPicker(current);
    }

    std::string mode, active;
    if (rtapi::getRigMode(mode, active) && mode == "pose" &&
        ImGui::Button("Exit pose mode", ImVec2(-1, 0))) {
        ui.playing = false;
        accept(rtapi::setRigMode("scene"));
    }
    if (ImGui::Button("Undo")) {
        accept(rtapi::undo());
    }
    ImGui::SameLine();
    if (ImGui::Button("Redo")) {
        accept(rtapi::redo());
    }
    if (!ui.message.empty()) {
        ImGui::TextWrapped("%s", ui.message.c_str());
    }
    if (narrow() && ui.stage != Animate) {
        ImGui::Separator();
        inspector(ctx, selected());
    }
}

void drawDocks(UIContext& ctx, unsigned right, unsigned bottom) {
    const bool timeline = ui.stage == Animate;
    if (narrow() && !timeline) {
        return;
    }
    const unsigned dock = timeline ? bottom : right;
    if (dock) {
        ImGui::SetNextWindowDockID(dock, ImGuiCond_FirstUseEver);
    } else {
        const auto* viewport = ImGui::GetMainViewport();
        const auto size = viewport->WorkSize;
        float bottomReserve = 0.f;
        if (!timeline) {
            if (ImGuiWindow* tl = ImGui::FindWindowByName("Timeline")) {
                if (tl->Active && !tl->Hidden) {
                    bottomReserve = (std::max)(bottomReserve, tl->Size.y);
                }
            }
            if (ImGuiWindow* cm = ImGui::FindWindowByName("Character Motion")) {
                if (cm->Active && !cm->Hidden) {
                    bottomReserve = (std::max)(bottomReserve, cm->Size.y);
                }
            }
        }
        const ImVec2 extent = timeline
            ? ImVec2(size.x * .64f, 240.f)
            : ImVec2(320.f, (std::max)(260.f, size.y - bottomReserve));
        const ImVec2 pos = timeline
            ? ImVec2(viewport->WorkPos.x + size.x - extent.x,
                     viewport->WorkPos.y + size.y - extent.y)
            : ImVec2(viewport->WorkPos.x + size.x - extent.x, viewport->WorkPos.y);
        ImGui::SetNextWindowSize(extent, ImGuiCond_Appearing);
        ImGui::SetNextWindowPos(pos, ImGuiCond_Appearing);
    }
    if (ImGui::Begin(timeline ? "Character Motion" : "Character Inspector")) {
        inspector(ctx, selected());
    }
    ImGui::End();
}

bool setStage(const std::string& stage, const std::string& step) {
    if (stage == "build") ui.stage = Build;
    else if (stage == "control") ui.stage = Control;
    else if (stage == "animate" || stage == "motion") ui.stage = Animate;
    else if (stage == "test") ui.stage = Test;
    else return false;

    if (!step.empty()) {
        if (step == "proportions") ui.buildStep = Proportions;
        else if (step == "skeleton") ui.buildStep = Skeleton;
        else if (step == "skinning") ui.buildStep = Skinning;
        else if (step == "surface") ui.buildStep = Surface;
        else if (step == "face") ui.buildStep = Face;
        else return false;
    }
    ui.playing = false;
    return true;
}

nlohmann::json panelStateJson() {
    static constexpr const char* stageNames[] = {"build", "control", "animate", "test"};
    static constexpr const char* stepNames[] = {"proportions", "skeleton", "skinning", "surface", "face"};
    bool bonesVisible = false;
    bool weightsVisible = false;
    rtapi::getRigOverlayVisible(bonesVisible);
    rtapi::getRigWeightMapVisible(weightsVisible);
    RigAuthoring::BoneView bone;
    bool hasBone = false;
    rtapi::getSelectedRigBone(bone, hasBone);
    const auto character = selected();
    Json anatomy = nullptr;
    if (!character.empty()) rtapi::getCinematicAnatomy(character, anatomy);
    return {
        {"cinematic_anatomy", anatomy},
        {"stage", stageNames[static_cast<int>(ui.stage)]},
        {"step", stepNames[static_cast<int>(ui.buildStep)]},
        {"selected_species", ui.body},
        {"character", character},
        {"isolated", isolated()},
        {"shading", currentShadingMode()},
        {"bones_visible", bonesVisible},
        {"weights_visible", weightsVisible},
        {"selected_bone", hasBone ? bone.name : std::string{}},
        {"selected_control", ui.selectedControl},
        {"motion", ui.motion},
        {"playing", ui.playing},
        {"height", ui.height},
        {"name", std::string(ui.name)},
        {"message", ui.message},
    };
}
}

#include "CharacterStudioView.inl"
