#pragma once

#include "imgui.h"
#include "ui_modern.h"

#include <functional>
#include <string>
#include <vector>

namespace UI::Authoring {

// Resolved theme tokens derived exclusively from ThemeManager::instance().current(),
// ThemeManager::instance().getSectionSettings(), and active ImGui font/style metrics.
// Callers may use either the ImVec4 fields or the pre-converted ImU32 counterparts.
struct ThemeTokens {
    ImVec4 card_bg;
    ImVec4 card_header_bg;
    ImVec4 card_border;
    ImVec4 input_bg;
    ImVec4 accent;
    ImVec4 text;
    ImVec4 text_muted;
    ImVec4 success;
    ImVec4 warning;
    ImVec4 error;
    ImVec4 axis_x;
    ImVec4 axis_y;
    ImVec4 axis_z;

    ImU32 card_bg_u32 = 0;
    ImU32 card_header_bg_u32 = 0;
    ImU32 card_border_u32 = 0;
    ImU32 input_bg_u32 = 0;
    ImU32 accent_u32 = 0;
    ImU32 text_u32 = 0;
    ImU32 text_muted_u32 = 0;
    ImU32 success_u32 = 0;
    ImU32 warning_u32 = 0;
    ImU32 error_u32 = 0;
    ImU32 axis_x_u32 = 0;
    ImU32 axis_y_u32 = 0;
    ImU32 axis_z_u32 = 0;

    float rounding = 4.0f;
    float font_size = 14.0f;
    float row_height = 22.0f;
};

// Resolves theme tokens for the current frame.
ThemeTokens tokens();

// Computes the aligned left-column label width (~38% of availableWidth, capped at font * 10.5f).
float labelColumnWidth(float availableWidth);

// Returns true when availableWidth is too narrow for side-by-side label + control layout.
bool isStackedLayout(float availableWidth, float trailingWidth = 0.0f);

struct CardOptions {
    const char* badge = nullptr;
    ImVec4 badge_color = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
    bool default_open = true;
    bool* enabled_toggle = nullptr;
    const char* tooltip = nullptr;
};

// Begins a collapsible, theme-rounded card container with optional inline enable toggle
// and right-aligned badge pill. Call endCard() if and only if beginCard() returns true.
bool beginCard(const char* id, const char* title, const CardOptions& options = {});
void endCard();

struct FieldMeta {
    const char* tooltip = nullptr;
    const char* unit = nullptr;
    bool modified = false;
    std::function<void()> on_reset = {};
};

bool floatRow(const char* id,
              const char* label,
              float* value,
              float speed,
              float minVal,
              float maxVal,
              const char* format = "%.2f",
              const FieldMeta& meta = {});

bool sliderFloatRow(const char* id,
                    const char* label,
                    float* value,
                    float minVal,
                    float maxVal,
                    const char* format = "%.2f",
                    const FieldMeta& meta = {});

bool intRow(const char* id,
            const char* label,
            int* value,
            int minVal,
            int maxVal,
            const FieldMeta& meta = {});

bool checkboxRow(const char* id,
                 const char* label,
                 bool* value,
                 const FieldMeta& meta = {});

bool textRow(const char* id,
             const char* label,
             std::string& value,
             const char* placeholder = nullptr,
             const FieldMeta& meta = {});

bool comboRow(const char* id,
              const char* label,
              int* currentIndex,
              const char* const* items,
              int itemCount,
              const FieldMeta& meta = {});

// Pill-style equal-width segmented selector (designed for 2..4 compact options).
bool segmentedRow(const char* id,
                  const char* label,
                  int* currentIndex,
                  const char* const* items,
                  int itemCount,
                  const FieldMeta& meta = {});

// Three-axis float editor with RGB X/Y/Z axis strips and an optional scene-pick button.
bool vec3Row(const char* id,
             const char* label,
             float values[3],
             float speed = 0.05f,
             const char* format = "%.2f",
             const FieldMeta& meta = {},
             const char* pickButtonLabel = nullptr,
             bool* pickClicked = nullptr);

// Searchable dropdown reference picker with live text filter and clear button.
bool referencePickerRow(const char* id,
                        const char* label,
                        std::string& value,
                        const std::vector<std::string>& candidates,
                        const char* emptyLabel = "None",
                        const FieldMeta& meta = {});

// Subtle collapsible disclosure group for secondary/advanced settings.
// Call endAdvanced() if and only if beginAdvanced() returns true.
bool beginAdvanced(const char* id, const char* label = "Advanced");
void endAdvanced();

enum class Severity {
    Info,
    Success,
    Warning,
    Error
};

// Actionable validation banner. Returns true if the optional quick-fix action button was clicked.
bool validationBanner(Severity severity,
                      const char* message,
                      const char* actionLabel = nullptr);

struct QuickRecipe {
    const char* label = nullptr;
    const char* tooltip = nullptr;
};

// Guided empty-state card with quick-start recipe actions.
// Returns the clicked recipe index or -1 if none was clicked.
int emptyStateRecipes(const char* title,
                      const char* subtitle,
                      const std::vector<QuickRecipe>& recipes);

// Compact rounded status/tag pill tinted relative to the active theme.
void chip(const char* text, const ImVec4& tint);

} // namespace UI::Authoring
