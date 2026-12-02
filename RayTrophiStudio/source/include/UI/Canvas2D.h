// SPDX-License-Identifier: MIT
#pragma once

#include "imgui.h"

namespace UI::Canvas2D {

struct State {
    ImVec2 pan = ImVec2(0.0f, 0.0f);
    float zoom = 1.0f;
    float min_zoom = 0.1f;
    float max_zoom = 16.0f;
    bool show_grid = true;
    bool show_toolbar = true;
    bool initialized = false;
};

struct Options {
    float height = 0.0f;
    float grid_step = 32.0f;
    bool allow_wheel_zoom = true;
    bool allow_pan = true;
    bool allow_keyboard_shortcuts = true;
    bool draw_border = true;
    bool has_content_bounds = false;
    ImVec2 content_min = ImVec2(0.0f, 0.0f);
    ImVec2 content_max = ImVec2(0.0f, 0.0f);
    float fit_padding = 24.0f;
};

struct View {
    ImVec2 origin = ImVec2(0.0f, 0.0f);
    ImVec2 size = ImVec2(0.0f, 0.0f);
    ImVec2 rect_min = ImVec2(0.0f, 0.0f);
    ImVec2 rect_max = ImVec2(0.0f, 0.0f);
    ImDrawList* draw_list = nullptr;
    bool hovered = false;
    bool active = false;
    bool panning = false;
    float zoom = 1.0f;
    bool fit_requested = false;

    ImVec2 worldToScreen(ImVec2 world) const;
    ImVec2 screenToWorld(ImVec2 screen) const;
};

bool begin(const char* id, State& state, View& outView, const Options& options = {});
void fitRect(State& state, const View& view, ImVec2 contentMin, ImVec2 contentMax,
             float paddingPx = 24.0f);
void end();
void drawCheckerboard(ImDrawList* drawList, ImVec2 minPos, ImVec2 maxPos,
                      float cellSize = 10.0f);

} // namespace UI::Canvas2D
