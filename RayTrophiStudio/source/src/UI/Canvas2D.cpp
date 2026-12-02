// SPDX-License-Identifier: MIT
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "UI/Canvas2D.h"
#include "ui_modern.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace UI::Canvas2D {
namespace {

struct ActiveCanvas {
    State* state = nullptr;
    View view;
    Options options;
    float rounding = 3.0f;
};

std::vector<ActiveCanvas> g_canvasStack;

ImVec4 lerpColor(const ImVec4& a, const ImVec4& b, float t) {
    return ImVec4(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t);
}

ImVec4 withAlpha(const ImVec4& c, float alpha) {
    return ImVec4(c.x, c.y, c.z, std::clamp(alpha, 0.0f, 1.0f));
}

ImU32 toU32(const ImVec4& c) {
    return ImGui::GetColorU32(c);
}

void applyZoomKeepingCenter(State& state, float targetZoom) {
    const float minZoom = (std::max)(0.001f, state.min_zoom);
    const float maxZoom = (std::max)(minZoom, state.max_zoom);
    const float oldZoom = (std::max)(1e-6f, state.zoom);
    const float newZoom = std::clamp(targetZoom, minZoom, maxZoom);
    const ImVec2 worldAtCenter(-state.pan.x / oldZoom, -state.pan.y / oldZoom);
    state.zoom = newZoom;
    state.pan = ImVec2(-worldAtCenter.x * newZoom, -worldAtCenter.y * newZoom);
}

void resetPanAndZoom(State& state) {
    const float minZoom = (std::max)(0.001f, state.min_zoom);
    const float maxZoom = (std::max)(minZoom, state.max_zoom);
    state.pan = ImVec2(0.0f, 0.0f);
    state.zoom = std::clamp(1.0f, minZoom, maxZoom);
}

void drawGrid(ImDrawList* drawList, const View& view, const State& state,
              const Options& options, const Theme& theme) {
    if (!drawList || !state.show_grid || options.grid_step <= 0.0f || view.zoom <= 1e-6f) {
        return;
    }

    const float fontScale = (std::max)(0.75f, ImGui::GetFontSize() / 14.0f);
    const float minScreenStep = 16.0f * fontScale;
    const float maxScreenStep = 96.0f * fontScale;

    float worldStep = (std::max)(1.0f, options.grid_step);
    for (int i = 0; i < 16 && worldStep * state.zoom < minScreenStep; ++i) {
        worldStep *= 4.0f;
    }
    for (int i = 0; i < 16 && worldStep * state.zoom > maxScreenStep; ++i) {
        worldStep *= 0.25f;
    }

    const ImVec2 worldMin = view.screenToWorld(view.rect_min);
    const ImVec2 worldMax = view.screenToWorld(view.rect_max);

    const ImU32 minorCol = toU32(withAlpha(theme.colors.textMuted, 0.10f));
    const ImU32 majorCol = toU32(withAlpha(theme.colors.textMuted, 0.22f));
    const ImU32 axisCol = toU32(withAlpha(theme.colors.accent, 0.32f));

    const long long startIx = static_cast<long long>(std::floor(worldMin.x / worldStep));
    const long long endIx = static_cast<long long>(std::ceil(worldMax.x / worldStep));
    const long long startIy = static_cast<long long>(std::floor(worldMin.y / worldStep));
    const long long endIy = static_cast<long long>(std::ceil(worldMax.y / worldStep));

    // Guard against extreme ranges on degenerate views.
    if (endIx - startIx <= 512) {
        for (long long ix = startIx; ix <= endIx; ++ix) {
            const float wx = static_cast<float>(ix) * worldStep;
            const float sx = std::floor(view.worldToScreen(ImVec2(wx, 0.0f)).x) + 0.5f;
            if (ix == 0) {
                continue;
            }
            const bool isMajor = (ix % 4) == 0;
            drawList->AddLine(
                ImVec2(sx, view.rect_min.y),
                ImVec2(sx, view.rect_max.y),
                isMajor ? majorCol : minorCol,
                1.0f);
        }
    }

    if (endIy - startIy <= 512) {
        for (long long iy = startIy; iy <= endIy; ++iy) {
            const float wy = static_cast<float>(iy) * worldStep;
            const float sy = std::floor(view.worldToScreen(ImVec2(0.0f, wy)).y) + 0.5f;
            if (iy == 0) {
                continue;
            }
            const bool isMajor = (iy % 4) == 0;
            drawList->AddLine(
                ImVec2(view.rect_min.x, sy),
                ImVec2(view.rect_max.x, sy),
                isMajor ? majorCol : minorCol,
                1.0f);
        }
    }

    // Origin crosshair
    const ImVec2 originPx = view.worldToScreen(ImVec2(0.0f, 0.0f));
    const float ox = std::floor(originPx.x) + 0.5f;
    const float oy = std::floor(originPx.y) + 0.5f;
    if (ox >= view.rect_min.x && ox <= view.rect_max.x) {
        drawList->AddLine(
            ImVec2(ox, view.rect_min.y),
            ImVec2(ox, view.rect_max.y),
            axisCol,
            1.0f);
    }
    if (oy >= view.rect_min.y && oy <= view.rect_max.y) {
        drawList->AddLine(
            ImVec2(view.rect_min.x, oy),
            ImVec2(view.rect_max.x, oy),
            axisCol,
            1.0f);
    }
}

bool drawToolbarButton(const char* label, const ImVec2& size, bool highlighted,
                       const Theme& theme) {
    const ImVec4 baseBg = highlighted
        ? lerpColor(theme.colors.surface, theme.colors.accent, 0.35f)
        : lerpColor(theme.colors.surface, theme.colors.primary, 0.45f);
    const ImVec4 hoverBg = highlighted
        ? lerpColor(theme.colors.surface, theme.colors.accent, 0.55f)
        : lerpColor(theme.colors.surface, theme.colors.primary, 0.75f);
    const ImVec4 activeBg = lerpColor(theme.colors.surface, theme.colors.accent, 0.70f);
    const ImVec4 textCol = highlighted ? theme.colors.text : withAlpha(theme.colors.text, 0.90f);

    ImGui::PushStyleColor(ImGuiCol_Button, baseBg);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hoverBg);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, activeBg);
    ImGui::PushStyleColor(ImGuiCol_Text, textCol);
    const bool clicked = ImGui::Button(label, size);
    ImGui::PopStyleColor(4);
    return clicked;
}

void drawOverlayToolbar(const ActiveCanvas& entry, const Theme& theme) {
    if (!entry.state || !entry.state->show_toolbar) {
        return;
    }

    const View& view = entry.view;
    State& state = *entry.state;
    const float fontSize = ImGui::GetFontSize();
    const float margin = fontSize * 0.45f;
    const float padX = fontSize * 0.45f;
    const float padY = fontSize * 0.18f;
    const float btnH = fontSize + padY * 2.0f;
    const float gap = fontSize * 0.22f;
    const float innerPadX = fontSize * 0.30f;
    const float innerPadY = fontSize * 0.22f;

    char zoomText[32];
    const float zoomPct = state.zoom * 100.0f;
    if (zoomPct >= 10.0f) {
        std::snprintf(zoomText, sizeof(zoomText), "%.0f%%", zoomPct);
    } else {
        std::snprintf(zoomText, sizeof(zoomText), "%.1f%%", zoomPct);
    }

    const float fitW = ImGui::CalcTextSize("Fit").x + padX * 2.0f;
    const float oneW = ImGui::CalcTextSize("1:1").x + padX * 2.0f;
    const float zoomW = ImGui::CalcTextSize("1000%").x + padX * 1.4f;
    const float gridW = ImGui::CalcTextSize("Grid").x + padX * 2.0f;

    const float tbWidth = innerPadX * 2.0f + fitW + oneW + zoomW + gridW + gap * 3.0f;
    const float tbHeight = innerPadY * 2.0f + btnH;

    if (view.size.x < tbWidth + margin * 2.0f || view.size.y < tbHeight + margin * 2.0f) {
        return;
    }

    const ImVec2 tbMax(view.rect_max.x - margin, view.rect_min.y + margin + tbHeight);
    const ImVec2 tbMin(tbMax.x - tbWidth, view.rect_min.y + margin);

    view.draw_list->AddRectFilled(
        tbMin, tbMax,
        toU32(withAlpha(theme.colors.background, 0.86f)),
        theme.style.frameRounding);
    view.draw_list->AddRect(
        tbMin, tbMax,
        toU32(theme.colors.border),
        theme.style.frameRounding);

    ImGui::PushID("##canvas_toolbar");
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, theme.style.frameRounding);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(padX, padY));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(gap, 0.0f));

    float cursorX = tbMin.x + innerPadX;
    const float cursorY = tbMin.y + innerPadY;

    ImGui::SetCursorScreenPos(ImVec2(cursorX, cursorY));
    if (drawToolbarButton("Fit", ImVec2(fitW, btnH), false, theme)) {
        if (entry.options.has_content_bounds) {
            fitRect(state, view, entry.options.content_min, entry.options.content_max,
                    entry.options.fit_padding);
        } else {
            resetPanAndZoom(state);
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Fit view (F)");
    }
    cursorX += fitW + gap;

    ImGui::SetCursorScreenPos(ImVec2(cursorX, cursorY));
    const bool isOneToOne = std::abs(state.zoom - 1.0f) < 0.005f;
    if (drawToolbarButton("1:1", ImVec2(oneW, btnH), isOneToOne, theme)) {
        applyZoomKeepingCenter(state, 1.0f);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Actual size 100%% (1)");
    }
    cursorX += oneW + gap;

    // Centered read-only zoom % label inside reserved width
    const ImVec2 textSz = ImGui::CalcTextSize(zoomText);
    const ImVec2 textPos(
        cursorX + (zoomW - textSz.x) * 0.5f,
        cursorY + (btnH - textSz.y) * 0.5f);
    view.draw_list->AddText(textPos, toU32(theme.colors.textMuted), zoomText);
    cursorX += zoomW + gap;

    ImGui::SetCursorScreenPos(ImVec2(cursorX, cursorY));
    if (drawToolbarButton("Grid", ImVec2(gridW, btnH), state.show_grid, theme)) {
        state.show_grid = !state.show_grid;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Toggle background grid");
    }

    ImGui::PopStyleVar(3);
    ImGui::PopID();
}

} // namespace

ImVec2 View::worldToScreen(ImVec2 world) const {
    return ImVec2(origin.x + world.x * zoom, origin.y + world.y * zoom);
}

ImVec2 View::screenToWorld(ImVec2 screen) const {
    const float invZoom = zoom > 1e-6f ? (1.0f / zoom) : 1.0f;
    return ImVec2((screen.x - origin.x) * invZoom, (screen.y - origin.y) * invZoom);
}

void fitRect(State& state, const View& view, ImVec2 contentMin, ImVec2 contentMax,
             float paddingPx) {
    const float contentW = (std::max)(1.0f, std::abs(contentMax.x - contentMin.x));
    const float contentH = (std::max)(1.0f, std::abs(contentMax.y - contentMin.y));
    const float minZoom = (std::max)(0.001f, state.min_zoom);
    const float maxZoom = (std::max)(minZoom, state.max_zoom);

    const float pad = (std::max)(0.0f, paddingPx);
    const float availW = (std::max)(1.0f, view.size.x - pad * 2.0f);
    const float availH = (std::max)(1.0f, view.size.y - pad * 2.0f);

    state.zoom = std::clamp((std::min)(availW / contentW, availH / contentH), minZoom, maxZoom);

    const ImVec2 contentCenter(
        (contentMin.x + contentMax.x) * 0.5f,
        (contentMin.y + contentMax.y) * 0.5f);
    state.pan = ImVec2(-contentCenter.x * state.zoom, -contentCenter.y * state.zoom);
}

bool begin(const char* id, State& state, View& outView, const Options& options) {
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float width = (std::max)(1.0f, avail.x);
    const float height = options.height > 0.0f ? (std::max)(1.0f, options.height)
                                               : (std::max)(1.0f, avail.y);

    const ImVec2 rectMin = ImGui::GetCursorScreenPos();
    const ImVec2 rectMax(rectMin.x + width, rectMin.y + height);

    if (!ImGui::IsRectVisible(rectMin, rectMax)) {
        ImGui::Dummy(ImVec2(width, height));
        return false;
    }

    const Theme& theme = ThemeManager::instance().current();
    const float rounding = theme.style.frameRounding;
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    outView = View{};
    outView.size = ImVec2(width, height);
    outView.rect_min = rectMin;
    outView.rect_max = rectMax;
    outView.draw_list = drawList;

    const float minZoom = (std::max)(0.001f, state.min_zoom);
    const float maxZoom = (std::max)(minZoom, state.max_zoom);
    state.zoom = std::clamp(state.zoom, minZoom, maxZoom);

    if (!state.initialized) {
        if (options.has_content_bounds) {
            fitRect(state, outView, options.content_min, options.content_max,
                    options.fit_padding);
        }
        state.initialized = true;
    }

    ImGui::PushID(id);
    drawList->AddRectFilled(rectMin, rectMax, toU32(theme.colors.surface), rounding);

    ImGui::SetNextItemAllowOverlap();
    ImGui::InvisibleButton(
        "##canvas_area",
        outView.size,
        ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);

    outView.hovered = ImGui::IsItemHovered();
    outView.active = ImGui::IsItemActive();

    ImGuiIO& io = ImGui::GetIO();
    const bool gestureBlocked =
        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) || io.WantTextInput;

    // Pan: Middle-mouse drag OR Space + Left-mouse drag
    if (options.allow_pan && !gestureBlocked) {
        if (outView.hovered && ImGui::IsKeyDown(ImGuiKey_Space)) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }
        const bool middleDrag = ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f);
        const bool spaceLeftDrag =
            ImGui::IsKeyDown(ImGuiKey_Space) &&
            ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f);
        if (outView.active && (middleDrag || spaceLeftDrag)) {
            state.pan.x += io.MouseDelta.x;
            state.pan.y += io.MouseDelta.y;
            outView.panning = true;
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        }
    }

    // Cursor-anchored smooth wheel zoom
    if (options.allow_wheel_zoom && !gestureBlocked && outView.hovered) {
        ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
        if (io.MouseWheel != 0.0f) {
            const ImVec2 canvasCenter(
                rectMin.x + outView.size.x * 0.5f,
                rectMin.y + outView.size.y * 0.5f);
            const ImVec2 anchor = ImGui::IsMousePosValid(&io.MousePos)
                ? io.MousePos
                : canvasCenter;
            const float oldZoom = state.zoom;
            const ImVec2 worldUnderMouse(
                (anchor.x - (canvasCenter.x + state.pan.x)) / oldZoom,
                (anchor.y - (canvasCenter.y + state.pan.y)) / oldZoom);
            const float factor = std::pow(1.15f, io.MouseWheel);
            const float newZoom = std::clamp(oldZoom * factor, minZoom, maxZoom);
            state.zoom = newZoom;
            state.pan.x = (anchor.x - canvasCenter.x) - worldUnderMouse.x * newZoom;
            state.pan.y = (anchor.y - canvasCenter.y) - worldUnderMouse.y * newZoom;
        }
    }

    // Keyboard shortcuts while hovered (without modifier keys)
    if (options.allow_keyboard_shortcuts && !gestureBlocked && outView.hovered &&
        !io.KeyCtrl && !io.KeyAlt && !io.KeySuper) {
        if (ImGui::IsKeyPressed(ImGuiKey_F, false)) {
            if (options.has_content_bounds) {
                fitRect(state, outView, options.content_min, options.content_max,
                        options.fit_padding);
            } else {
                outView.fit_requested = true;
                resetPanAndZoom(state);
            }
        } else if (ImGui::IsKeyPressed(ImGuiKey_1, false)) {
            applyZoomKeepingCenter(state, 1.0f);
        } else if (ImGui::IsKeyPressed(ImGuiKey_0, false)) {
            resetPanAndZoom(state);
        }
    }

    outView.zoom = state.zoom;
    outView.origin = ImVec2(
        rectMin.x + outView.size.x * 0.5f + state.pan.x,
        rectMin.y + outView.size.y * 0.5f + state.pan.y);

    drawList->PushClipRect(rectMin, rectMax, true);
    drawGrid(drawList, outView, state, options, theme);

    ActiveCanvas active;
    active.state = &state;
    active.view = outView;
    active.options = options;
    active.rounding = rounding;
    g_canvasStack.push_back(active);
    return true;
}

void end() {
    if (g_canvasStack.empty()) {
        return;
    }

    ActiveCanvas entry = g_canvasStack.back();
    g_canvasStack.pop_back();

    const Theme& theme = ThemeManager::instance().current();
    drawOverlayToolbar(entry, theme);

    entry.view.draw_list->PopClipRect();

    if (entry.options.draw_border) {
        entry.view.draw_list->AddRect(
            entry.view.rect_min,
            entry.view.rect_max,
            toU32(theme.colors.border),
            entry.rounding);
    }

    // Restore cursor below the canvas and submit a zero-size item so ImGui 1.92+
    // does not flag SetCursorScreenPos without an item.
    ImGui::SetCursorScreenPos(ImVec2(entry.view.rect_min.x, entry.view.rect_max.y));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
    ImGui::PopID();
}

void drawCheckerboard(ImDrawList* drawList, ImVec2 minPos, ImVec2 maxPos, float cellSize) {
    if (!drawList) {
        return;
    }
    const ImVec2 rectMin((std::min)(minPos.x, maxPos.x), (std::min)(minPos.y, maxPos.y));
    const ImVec2 rectMax((std::max)(minPos.x, maxPos.x), (std::max)(minPos.y, maxPos.y));
    if (rectMax.x <= rectMin.x || rectMax.y <= rectMin.y) {
        return;
    }

    const ImVec2 clipMin = drawList->GetClipRectMin();
    const ImVec2 clipMax = drawList->GetClipRectMax();
    const ImVec2 visMin((std::max)(rectMin.x, clipMin.x), (std::max)(rectMin.y, clipMin.y));
    const ImVec2 visMax((std::min)(rectMax.x, clipMax.x), (std::min)(rectMax.y, clipMax.y));
    if (visMax.x <= visMin.x || visMax.y <= visMin.y) {
        return;
    }

    const float step = (std::max)(4.0f, cellSize);
    const Theme& theme = ThemeManager::instance().current();
    const ImVec4 toneA = lerpColor(theme.colors.surface, theme.colors.background, 0.25f);
    const ImVec4 toneB = lerpColor(theme.colors.surface, theme.colors.textMuted, 0.14f);
    const ImU32 colA = toU32(withAlpha(toneA, 1.0f));
    const ImU32 colB = toU32(withAlpha(toneB, 1.0f));

    drawList->AddRectFilled(visMin, visMax, colA);

    const long long colStart = static_cast<long long>(std::floor((visMin.x - rectMin.x) / step));
    const long long colEnd = static_cast<long long>(std::ceil((visMax.x - rectMin.x) / step));
    const long long rowStart = static_cast<long long>(std::floor((visMin.y - rectMin.y) / step));
    const long long rowEnd = static_cast<long long>(std::ceil((visMax.y - rectMin.y) / step));

    for (long long row = rowStart; row < rowEnd; ++row) {
        const float y0 = (std::max)(visMin.y, rectMin.y + static_cast<float>(row) * step);
        const float y1 = (std::min)(visMax.y, rectMin.y + static_cast<float>(row + 1) * step);
        if (y1 <= y0) {
            continue;
        }
        for (long long col = colStart; col < colEnd; ++col) {
            if (((row + col) & 1LL) == 0) {
                continue;
            }
            const float x0 = (std::max)(visMin.x, rectMin.x + static_cast<float>(col) * step);
            const float x1 = (std::min)(visMax.x, rectMin.x + static_cast<float>(col + 1) * step);
            if (x1 <= x0) {
                continue;
            }
            drawList->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), colB);
        }
    }
}

} // namespace UI::Canvas2D
