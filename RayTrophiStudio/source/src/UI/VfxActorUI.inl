// Included in GameToolsUI.cpp. Transient gestures never enter the saved document.
namespace VfxActorUI {
namespace {
namespace Actors = Game::VfxActors;
using Json = nlohmann::json;
using Point = std::array<float, 3>;
std::string message;
std::string inspected;
bool requestInspector = false;
bool snap = false;
float grid = .25f;
bool alignNormal = false;
bool dragging = false;
bool cancelled = false;
int iconFrame = -1;
int ghostFrame = -1;
Json ghost;
std::vector<std::pair<std::string, ImVec2>> icons;

struct Gesture {
    std::string id;
    Json before;
    Json pose;
    bool gizmo = false;
    int frame = -1;
};
Gesture gesture;

Vec3 vectorOf(const Json& value) {
    const auto p = value.get<Point>();
    return Vec3(p[0], p[1], p[2]);
}

bool run(const char* op, const Json& config) {
    Json result;
    const auto status = rtapi::gameEffectsCommand(op, config, result);
    message = status.ok ? "" : status.error;
    return status.ok;
}

void finish(bool commit) {
    if (gesture.id.empty()) {
        return;
    }
    const auto& actors = Actors::document().at("actors");
    Game::TransientVfx::previewActorTransform(gesture.id, Json::object());
    if (commit && gesture.id == Actors::selection() && actors.contains(gesture.id) &&
        actors.at(gesture.id) == gesture.before && gesture.pose != gesture.before) {
        auto patch = gesture.pose;
        patch["id"] = gesture.id;
        run("actor.update", patch);
    }
    gesture = {};
}

void preview(const std::string& id, const Json& pose, bool gizmo) {
    if (gesture.id.empty()) {
        gesture.id = id;
        gesture.before = Actors::document().at("actors").at(id);
        gesture.gizmo = gizmo;
    }
    gesture.pose = pose;
    gesture.frame = ImGui::GetFrameCount();
    Game::TransientVfx::previewActorTransform(id, pose);
}

const Json& current(const std::string& id) {
    return !id.empty() && id == gesture.id ? gesture.pose : Actors::document().at("actors").at(id);
}

bool escapeConsumed = false;

void sync(UIContext& context) {
    escapeConsumed = ImGui::IsKeyPressed(ImGuiKey_Escape) &&
                     (!gesture.id.empty() || dragging || ImGui::GetIO().WantTextInput ||
                      ImGui::GetCurrentContext()->ActiveIdPreviousFrame != 0);
    if (context.selection.hasSelection() && !Actors::selection().empty()) {
        std::string ignored;
        Actors::select("", ignored);
    }
    const auto& id = Actors::selection();
    if (inspected != id) {
        inspected = id;
        requestInspector = !id.empty();
    }
    if (!gesture.id.empty() && (gesture.id != id || Game::playtestActive() ||
        ImGui::IsKeyPressed(ImGuiKey_Escape) ||
        Actors::document().at("actors").at(id) != gesture.before)) {
        cancelled = true;
        finish(false);
    }
    if (!escapeConsumed && !ImGui::IsMouseDown(0) && !ImGui::IsMouseReleased(0)) {
        cancelled = false;
        dragging = false;
    }
    if (!gesture.id.empty() && gesture.frame + 1 < ImGui::GetFrameCount()) {
        finish(false);
    }
}

void controls() {
    ImGui::Checkbox("Grid snap", &snap);
    if (snap) {
        VfxLibraryUI::beside("0.250 m");
        ImGui::SetNextItemWidth((std::min)(ImGui::GetContentRegionAvail().x,
                                         7.f * ImGui::GetFontSize()));
        ImGui::DragFloat("##grid", &grid, .01f, .01f, 100.f, "%.3f m",
                         ImGuiSliderFlags_AlwaysClamp);
    }
    ImGui::Checkbox("Align up to surface", &alignNormal);
    ImGui::SetItemTooltip("Orient the local Y axis along the surface normal on drop.");
}

#include "VfxActorControls.inl"

void inspector();

void drawQuickPanel(ImGuiID dockspace, ImGuiID rightDock) {
    const auto* node = dockspace ? ImGui::DockBuilderGetCentralNode(dockspace) : nullptr;
    const auto* viewport = ImGui::GetMainViewport();
    const ImVec2 pos = node ? node->Pos : viewport->WorkPos;
    const ImVec2 size = node ? node->Size : viewport->WorkSize;
    const auto id = Actors::selection();
    const float em = ImGui::GetFontSize();
    const bool busy = escapeConsumed || dragging || !gesture.id.empty() || ImGui::IsDragDropActive() ||
                      ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
    if (requestInspector) {
        requestInspector = false;
        panel.open = true;
        panel.focus = panel.pinned;
    }
    if (id.empty() && !panel.pinned) {
        panel.open = false;
    }
    if (Game::playtestActive()) {
        return;
    }
    const float height = ImGui::GetFrameHeightWithSpacing();
    const float rows = size.x < 12 * em ? 5.f : size.x < 18 * em ? 3.f :
                       size.x < 33 * em ? 2.f : 1.f;
    const float timeRows = VfxTimeline::available(id) ? (size.x < 16 * em ? 2.f : 1.f) : 0.f;
    const float barHeight = height * (rows + timeRows) + ImGui::GetStyle().WindowPadding.y * 2;
    if (!id.empty() && size.x > 8 * em && size.y > barHeight) {
        const float width = (std::min)(size.x, 34 * em);
        ImGui::SetNextWindowPos({pos.x + size.x * .5f, pos.y + size.y}, ImGuiCond_Always,
                                {.5f, 1.f});
        ImGui::SetNextWindowSize({width, barHeight});
        const auto flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoDocking |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing;
        if (ImGui::Begin("##ActorTransport", nullptr, flags)) {
            ImGui::PushID(id.c_str());
            auto pose = current(id);
            ImGui::BeginDisabled(gesture.gizmo);
            transport(id, pose, true);
            VfxTimeline::draw(id);
            ImGui::EndDisabled();
            ImGui::PopID();
        }
        ImGui::End();
    }
    panel.draw("FX Actor", rightDock, pos, {size.x, size.y - barHeight}, busy, inspector);
}

void inspector() {
    requestInspector = false;
    const auto id = Actors::selection();
    if (!message.empty()) {
        ImGui::TextWrapped("%s", message.c_str());
    }

    if (id.empty() || Actors::selection() != id) {
        ImGui::TextWrapped("Drag a card to the viewport or select an FX marker.");
        if (ImGui::Button("Browse VFX Library")) {
            VfxLibraryUI::browse();
        }
        outliner("");
        controls();
        return;
    }
    auto* ctx = rtapi::boundContext();
    if (!ctx) {
        return;
    }
    ImGui::PushID(id.c_str());
    auto pose = current(id);
    ImGui::SeparatorText(id.c_str());
    ImGui::TextWrapped("%s / %s", pose.at("source").get_ref<const std::string&>().c_str(),
                      pose.at("preset").get_ref<const std::string&>().c_str());
    ImGui::BeginDisabled(Game::playtestActive());
    bool enabled = pose.at("enabled").get<bool>();
    if (ImGui::Checkbox("Enabled", &enabled)) {
        run("actor.update", {{"id", id}, {"enabled", enabled}});
    }
    VfxLibraryUI::beside("Focus");
    if (ImGui::Button("Focus")) {
        run("actor.focus", {{"id", id}});
    }
    ImGui::BeginDisabled(gesture.gizmo);
    transport(id, pose, false);
    ImGui::EndDisabled();
    if (ImGui::CollapsingHeader("Transform")) {
        auto& mode = ctx->selection.transform_mode;
        if (ImGui::RadioButton("Move", mode == TransformMode::Translate)) {
            mode = TransformMode::Translate;
        }
        VfxLibraryUI::beside("Rotate    ");
        if (ImGui::RadioButton("Rotate", mode == TransformMode::Rotate)) {
            mode = TransformMode::Rotate;
        }
        VfxLibraryUI::beside("Scale    ");
        if (ImGui::RadioButton("Scale", mode == TransformMode::Scale)) {
            mode = TransformMode::Scale;
        }
        ImGui::BeginDisabled(gesture.gizmo);
        for (const auto key : {"position", "rotation"}) {
            ImGui::PushID(key);
            ImGui::TextUnformatted(key);
            ImGui::SetNextItemWidth(-1.f);
            auto point = pose.at(key).get<Point>();
            const bool degrees = std::string_view(key) == "rotation";
            const float limit = degrees ? 36000.f : 1.e6f;
            const bool changed = ImGui::DragFloat3("##value", point.data(), degrees ? .5f : .01f,
                                        -limit, limit, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            if (changed) {
                pose[key] = point;
            }
            trackEdit(id, pose, changed);
            ImGui::SetItemTooltip("Ctrl-click for exact values. Rotation uses XYZ degrees.");
            ImGui::PopID();
        }
        ImGui::EndDisabled();
    }
    if (ImGui::CollapsingHeader("Advanced")) {
        controls();
        if (ImGui::Button("Duplicate")) {
            run("actor.duplicate", {{"id", id}});
        }
        VfxLibraryUI::beside("Delete actor");
        if (ImGui::Button("Delete actor")) {
            run("actor.delete", {{"id", id}});
        }
        if (ImGui::Button("Browse VFX Library")) {
            VfxLibraryUI::browse();
        }
        ImGui::TextWrapped("G Move   R Rotate   S Scale   F Focus   Ctrl+D Duplicate");
    }
    ImGui::EndDisabled();
    ImGui::PopID();
}
} // namespace

bool active() {
    return !Actors::selection().empty() && !Game::playtestActive();
}

void shortcuts(UIContext& ctx) {
    if (!active() || ctx.selection.hasSelection() || ImGui::IsAnyItemActive() ||
        dragging || ImGui::IsDragDropActive() || ImGui::GetIO().WantTextInput ||
        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) {
        return;
    }
    const auto& io = ImGui::GetIO();
    const auto id = Actors::selection();
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_D, false)) {
        run("actor.duplicate", {{"id", id}});
    } else if (!io.KeyCtrl && !io.KeyAlt && !io.KeyShift) {
        if (ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
            run("actor.delete", {{"id", id}});
        } else if (ImGui::IsKeyPressed(ImGuiKey_F, false)) {
            run("actor.focus", {{"id", id}});
        } else if (ImGui::IsKeyPressed(ImGuiKey_G, false)) {
            ctx.selection.transform_mode = TransformMode::Translate;
        } else if (ImGui::IsKeyPressed(ImGuiKey_R, false)) {
            ctx.selection.transform_mode = TransformMode::Rotate;
        } else if (ImGui::IsKeyPressed(ImGuiKey_S, false)) {
            ctx.selection.transform_mode = TransformMode::Scale;
        }
    }
}

void outliner(const std::string& filter) {
    const auto& actors = Actors::document().at("actors");
    if (actors.empty()) {
        return;
    }
    if (ImGui::TreeNodeEx("VFX Actors", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::BeginDisabled(Game::playtestActive());
        for (const auto& entry : actors.items()) {
            const auto& actor = entry.value();
            const auto label = entry.key() + "  " + actor.at("preset").get<std::string>() +
                               (actor.at("enabled").get<bool>() ? "" : " (off)");
            if (!filter.empty() && VfxLibraryUI::lower(label).find(VfxLibraryUI::lower(filter)) ==
                std::string::npos) {
                continue;
            }
            if (ImGui::Selectable(label.c_str(), Actors::selection() == entry.key())) {
                if (Actors::selection() == entry.key()) {
                    panel.toggle();
                } else {
                    run("actor.select", {{"id", entry.key()}});
                    requestInspector = true;
                }
            }
            ImGui::SetItemTooltip("%s", label.c_str());
        }
        ImGui::EndDisabled();
        ImGui::TreePop();
    }
}

void drawIcons(UIContext& ctx, Project project, bool ortho, float aspect) {
    icons.clear();
    iconFrame = ImGui::GetFrameCount();
    if (!ctx.scene.camera || Game::playtestActive()) {
        return;
    }
    auto* draw = ImGui::GetBackgroundDrawList();
    const auto size = ImGui::GetIO().DisplaySize;
    const float radius = .73f * ImGui::GetFontSize();
    const auto screen = [&](const Vec3& p, ImVec2& out) {
        return project(*ctx.scene.camera, ortho, aspect, size.x, size.y, p, out);
    };
    const auto box = [&](const Json& a, ImU32 color) {
        const auto center = vectorOf(a.at("position"));
        const float s = Actors::extent(a);
        const auto basis = Matrix4x4::composeTRS(center, vectorOf(a.at("rotation")),
                                                 Vec3(s, s, s));
        ImVec2 corners[8];
        bool valid[8]{};
        for (int k = 0; k < 8; ++k) {
            const Vec3 local(k & 1 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, k & 4 ? 1.f : -1.f);
            valid[k] = screen(basis.transform_point(local), corners[k]);
            for (int bit : {1, 2, 4}) {
                if ((k & bit) && valid[k] && valid[k ^ bit]) {
                    draw->AddLine(corners[k], corners[k ^ bit], color);
                }
            }
        }
    };
    if (ghostFrame == iconFrame) {
        box(ghost, IM_COL32(87, 228, 217, 190));
    }
    for (const auto& entry : Actors::document().at("actors").items()) {
        const auto& a = current(entry.key());
        const auto center = vectorOf(a.at("position"));
        ImVec2 pos;
        if (!screen(center, pos)) {
            continue;
        }
        const bool selected = entry.key() == Actors::selection();
        const auto color = selected ? IM_COL32(255, 189, 64, 255) :
            a.at("enabled").get<bool>() ? IM_COL32(102, 220, 255, 255) :
                                          IM_COL32(155, 158, 166, 255);
        if (selected) {
            box(a, IM_COL32(255, 185, 68, 115));
        }
        pos.y -= 2.f * radius;
        icons.emplace_back(entry.key(), pos);
        draw->AddCircleFilled(pos, radius, IM_COL32(16, 24, 37, 220));
        draw->AddCircle(pos, radius, color, 24, 1.6f);
        const auto text = ImGui::CalcTextSize("FX");
        draw->AddText({pos.x - text.x * .5f, pos.y - text.y * .5f}, color, "FX");
    }
}

bool pick(UIContext& ctx, bool visible) {
    if (Game::playtestActive() || ImGui::GetIO().WantCaptureMouse ||
        !ImGui::IsMouseClicked(0) || ImGui::IsDragDropActive()) {
        return false;
    }
    if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) {
        return false;
    }
    if (active() && (ImGuizmo::IsUsing() || ImGuizmo::IsOver() || dragging)) {
        return true;
    }
    if (visible && iconFrame == ImGui::GetFrameCount()) {
        const auto mouse = ImGui::GetMousePos();
        for (auto it = icons.rbegin(); it != icons.rend(); ++it) {
            if (std::hypot(mouse.x - it->second.x, mouse.y - it->second.y) <
                .85f * ImGui::GetFontSize()) {
                if (Actors::selection() == it->first) {
                    panel.toggle();
                } else {
                    run("actor.select", {{"id", it->first}});
                    requestInspector = true;
                }
                return true;
            }
        }
    }
    if (active() && !ctx.selection.hasSelection()) {
        run("actor.select", {{"id", ""}});
    }
    return false;
}

bool manipulate(UIContext& ctx, float* view, float* projection, bool blocked) {
    if (!active() || ctx.selection.hasSelection()) {
        return false;
    }
    if (blocked) {
        finish(false);
        return true;
    }
    const auto id = Actors::selection();
    auto pose = current(id);
    const float scale = pose.at("scale").get<float>();
    auto matrix = Matrix4x4::composeTRS(vectorOf(pose.at("position")),
        vectorOf(pose.at("rotation")), Vec3(scale, scale, scale));
    float model[16];
    for (int i = 0; i < 16; ++i) {
        model[i] = matrix.m[i % 4][i / 4];
    }
    const auto mode = ctx.selection.transform_mode;
    const auto op = mode == TransformMode::Scale ? ImGuizmo::SCALE :
                    mode == TransformMode::Rotate ? ImGuizmo::ROTATE : ImGuizmo::TRANSLATE;
    const bool local = op == ImGuizmo::SCALE ||
                       ctx.selection.transform_space == TransformSpace::Local;
    float increments[3] = {grid, grid, grid};
    ImGuizmo::PushID(824713);
    const bool changed = ImGuizmo::Manipulate(view, projection, op,
        local ? ImGuizmo::LOCAL : ImGuizmo::WORLD, model, nullptr,
        snap && op == ImGuizmo::TRANSLATE ? increments : nullptr);
    dragging = ImGuizmo::IsUsing();
    ImGuizmo::PopID();
    if (changed && !cancelled && !ImGui::IsKeyPressed(ImGuiKey_Escape) &&
        (gesture.id.empty() || gesture.gizmo)) {
        for (int i = 0; i < 16; ++i) {
            matrix.m[i % 4][i / 4] = model[i];
        }
        Vec3 p, r, s;
        matrix.decompose(p, r, s);
        if (op == ImGuizmo::TRANSLATE) {
            pose["position"] = {p.x, p.y, p.z};
        } else if (op == ImGuizmo::ROTATE) {
            pose["rotation"] = {r.x, r.y, r.z};
        } else {
            float value = s.x;
            for (float candidate : {s.y, s.z}) {
                if (std::abs(candidate - scale) > std::abs(value - scale)) {
                    value = candidate;
                }
            }
            pose["scale"] = std::clamp(value, .01f, 100.f);
        }
        preview(id, pose, true);
    }
    if (gesture.gizmo) {
        gesture.frame = ImGui::GetFrameCount();
        if (!dragging) {
            finish(true);
        }
    }
    return true;
}

void drop(UIContext& ctx, unsigned dock, float left, float top, float right, float bottom,
          void* owner, Raycast cast) {
    const auto* payload = ImGui::GetDragDropPayload();
    if (!payload || !payload->IsDataType("RT_VFX_PRESET") || Game::playtestActive() ||
        !ctx.scene.camera || !ctx.scene.initialized) {
        return;
    }
    ImVec2 start(left, top);
    auto end = ImGui::GetIO().DisplaySize;
    end.x -= right;
    end.y -= bottom;
    if (auto* central = dock ? ImGui::DockBuilderGetCentralNode(dock) : nullptr) {
        start = central->Pos;
        end = {start.x + central->Size.x, start.y + central->Size.y};
    }
    if (end.x <= start.x || end.y <= start.y) {
        return;
    }
    ImGui::SetNextWindowPos(start);
    ImGui::SetNextWindowSize({end.x - start.x, end.y - start.y});
    ImGui::SetNextWindowBgAlpha(0.f);
    const auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.f, 0.f));
    if (ImGui::Begin("##VfxPlacement", nullptr, flags)) {
        ImGui::InvisibleButton("##surface", {end.x - start.x, end.y - start.y});
        if (ImGui::BeginDragDropTarget()) {
            const auto* data = ImGui::AcceptDragDropPayload("RT_VFX_PRESET",
                ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (data && data->DataSize > 0) {
                const auto mouse = ImGui::GetMousePos();
                Vec3 hit, normal;
                const bool found = cast(owner, ctx, mouse, hit, normal);
                auto* draw = ImGui::GetForegroundDrawList();
                const auto color = found ? IM_COL32(87, 228, 217, 245) : IM_COL32(255, 132, 70, 255);
                draw->AddCircleFilled(mouse, 21.f, IM_COL32(52, 180, 205, 55));
                draw->AddCircle(mouse, 21.f, color, 32, 2.f);
                Point rotation{};
                char hint[128] = "Point at a surface or the ground";
                if (found) {
                    if (snap) {
                        hit.x = std::round(hit.x / grid) * grid;
                        hit.z = std::round(hit.z / grid) * grid;
                    }
                    if (alignNormal && normal.length_squared() > 1.e-8f) {
                        const auto n = normal.normalize();
                        rotation[0] = std::asin(std::clamp(n.z, -1.f, 1.f)) * 57.29578f;
                        rotation[2] = std::atan2(-n.x, n.y) * 57.29578f;
                    }
                    std::snprintf(hint, sizeof(hint), "FX   %.2f   %.2f   %.2f", hit.x, hit.y, hit.z);
                }
                draw->AddText({mouse.x + 26.f, mouse.y - 30.f}, color, hint);
                if (found) {
                    auto config = Json::parse(static_cast<const char*>(data->Data), nullptr, false);
                    if (config.is_object()) {
                        config["position"] = {hit.x, hit.y, hit.z};
                        config["rotation"] = rotation;
                        if (data->IsDelivery()) {
                            run("actor.create", config);
                            requestInspector = true;
                        } else {
                            ghost = std::move(config);
                            ghostFrame = ImGui::GetFrameCount();
                        }
                    }
                }
            }
            ImGui::EndDragDropTarget();
        }
    }
    ImGui::End();
    ImGui::PopStyleVar();
}
} // namespace VfxActorUI
