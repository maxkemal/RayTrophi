#include "UI/AuthoringKit.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <unordered_map>

namespace UI::Authoring {

namespace {

ImVec4 lerpColor(const ImVec4& a, const ImVec4& b, float t) {
    const float k = std::clamp(t, 0.0f, 1.0f);
    return ImVec4(
        a.x + (b.x - a.x) * k,
        a.y + (b.y - a.y) * k,
        a.z + (b.z - a.z) * k,
        a.w + (b.w - a.w) * k
    );
}

ImVec4 withAlpha(const ImVec4& c, float alpha) {
    return ImVec4(c.x, c.y, c.z, std::clamp(alpha, 0.0f, 1.0f));
}

float luminance(const ImVec4& c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

ImU32 toU32(const ImVec4& c) {
    return ImGui::ColorConvertFloat4ToU32(c);
}

bool containsCaseInsensitive(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) {
        return true;
    }
    auto it = std::search(
        haystack.begin(),
        haystack.end(),
        needle.begin(),
        needle.end(),
        [](unsigned char a, unsigned char b) {
            return std::tolower(a) == std::tolower(b);
        }
    );
    return it != haystack.end();
}

int resizeStringCallback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        str->resize(static_cast<size_t>(data->BufTextLen));
        data->Buf = str->data();
    }
    return 0;
}

void showTooltipText(const char* text, float fontSize) {
    if (!text || text[0] == '\0') {
        return;
    }
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(fontSize * 26.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

void showHoveredTooltip(const char* text, float fontSize) {
    if (text && text[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        showTooltipText(text, fontSize);
    }
}

void drawEmbeddedUnit(const char* unit, const ThemeTokens& t) {
    if (!unit || unit[0] == '\0' || ImGui::IsItemActive()) {
        return;
    }
    const ImVec2 rectMin = ImGui::GetItemRectMin();
    const ImVec2 rectMax = ImGui::GetItemRectMax();
    const ImVec2 unitSize = ImGui::CalcTextSize(unit);
    const float padX = ImGui::GetStyle().FramePadding.x;
    const float rectW = rectMax.x - rectMin.x;
    if (rectW <= unitSize.x + t.font_size * 2.4f) {
        return;
    }
    const ImVec2 textPos(
        rectMax.x - padX - unitSize.x,
        rectMin.y + ((rectMax.y - rectMin.y) - unitSize.y) * 0.5f
    );
    ImGui::GetWindowDrawList()->AddText(textPos, t.text_muted_u32, unit);
}

void drawModifiedIndicator(const ImVec2& center,
                           const ThemeTokens& t,
                           bool hovered,
                           bool interactive) {
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const float radius = (std::max)(2.4f, t.font_size * 0.17f);
    const ImVec4 dotColor = hovered ? lerpColor(t.accent, t.text, 0.25f) : t.accent;
    drawList->AddCircleFilled(center, radius, toU32(dotColor), 12);
    if (interactive && hovered) {
        drawList->AddCircle(
            center,
            radius + (std::max)(1.5f, t.font_size * 0.10f),
            toU32(withAlpha(t.accent, 0.70f)),
            12,
            1.2f
        );
    }
}

class RowScope {
public:
    RowScope(const char* id,
             const char* label,
             const FieldMeta& meta,
             const ThemeTokens& t,
             float trailingWidth = 0.0f) {
        ImGui::PushID(id ? id : (label ? label : "##row"));

        const ImGuiStyle& style = ImGui::GetStyle();
        const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        const float gap = style.ItemSpacing.x;
        const bool stacked = isStackedLayout(avail, trailingWidth);
        const float dotSlot = meta.modified ? (t.font_size * 0.85f) : 0.0f;
        const float startLocalX = ImGui::GetCursorPosX();
        const ImVec2 rowScreen = ImGui::GetCursorScreenPos();
        const char* safeLabel = label ? label : "";

        if (stacked) {
            const float wrapLimit = (std::max)(1.0f, avail - dotSlot);
            ImGui::PushTextWrapPos(startLocalX + wrapLimit);
            ImGui::TextColored(t.text, "%s", safeLabel);
            ImGui::PopTextWrapPos();
            showHoveredTooltip(meta.tooltip, t.font_size);

            if (meta.modified) {
                ImGui::SameLine(0.0f, t.font_size * 0.35f);
                const float hitSide = t.font_size;
                const ImVec2 dotMin = ImGui::GetCursorScreenPos();
                if (ImGui::InvisibleButton("##reset_dot", ImVec2(hitSide, hitSide))
                    && meta.on_reset) {
                    meta.on_reset();
                }
                const bool dotHovered = ImGui::IsItemHovered();
                const ImVec2 center(dotMin.x + hitSide * 0.5f, dotMin.y + hitSide * 0.5f);
                drawModifiedIndicator(center, t, dotHovered, static_cast<bool>(meta.on_reset));
                if (dotHovered) {
                    showTooltipText(
                        meta.on_reset ? "Modified (click to reset)" : "Modified",
                        t.font_size
                    );
                }
            }

            ImGui::SetNextItemWidth((std::max)(1.0f, avail - trailingWidth));
            controlWidth_ = (std::max)(1.0f, avail - trailingWidth);
        } else {
            const float labelW = labelColumnWidth(avail);
            const float wrapLimit = (std::max)(1.0f, labelW - dotSlot);

            ImGui::AlignTextToFramePadding();
            ImGui::PushTextWrapPos(startLocalX + wrapLimit);
            ImGui::TextColored(t.text, "%s", safeLabel);
            ImGui::PopTextWrapPos();
            showHoveredTooltip(meta.tooltip, t.font_size);

            if (meta.modified) {
                const float hitSide = t.row_height;
                const float dotLocalX = startLocalX + (std::max)(0.0f, labelW - t.font_size * 0.75f);
                ImGui::SameLine(dotLocalX);
                if (ImGui::InvisibleButton("##reset_dot", ImVec2(t.font_size * 0.75f, hitSide))
                    && meta.on_reset) {
                    meta.on_reset();
                }
                const bool dotHovered = ImGui::IsItemHovered();
                const ImVec2 dotMin = ImGui::GetItemRectMin();
                const ImVec2 dotMax = ImGui::GetItemRectMax();
                const ImVec2 center(
                    (dotMin.x + dotMax.x) * 0.5f,
                    rowScreen.y + t.row_height * 0.5f
                );
                drawModifiedIndicator(center, t, dotHovered, static_cast<bool>(meta.on_reset));
                if (dotHovered) {
                    showTooltipText(
                        meta.on_reset ? "Modified (click to reset)" : "Modified",
                        t.font_size
                    );
                }
            }

            ImGui::SameLine(startLocalX + labelW + gap);
            const float remaining = ImGui::GetContentRegionAvail().x;
            controlWidth_ = (std::max)(1.0f, remaining - trailingWidth);
            ImGui::SetNextItemWidth(controlWidth_);
        }
    }

    ~RowScope() {
        ImGui::PopID();
    }

    RowScope(const RowScope&) = delete;
    RowScope& operator=(const RowScope&) = delete;

    float controlWidth() const { return controlWidth_; }

private:
    float controlWidth_ = 1.0f;
};

struct CardState {
    ImVec2 startPos;
    float headerBottomY = 0.0f;
    float width = 0.0f;
    float rounding = 4.0f;
    float indent = 6.0f;
    ImU32 cardBgColor = 0;
    ImU32 borderColor = 0;
    ImU32 leftBarColor = 0;
    bool drawLeftBar = true;
    ImDrawList* drawList = nullptr;
    ImDrawListSplitter* splitter = nullptr;
};

struct AdvancedState {
    ImVec2 startPos;
    float indent = 8.0f;
    ImU32 guideColor = 0;
};

std::vector<CardState>& cardStack() {
    static std::vector<CardState> stack;
    return stack;
}

std::deque<ImDrawListSplitter>& splitterPool() {
    static std::deque<ImDrawListSplitter> pool;
    return pool;
}

std::vector<AdvancedState>& advancedStack() {
    static std::vector<AdvancedState> stack;
    return stack;
}

std::unordered_map<ImGuiID, std::string>& pickerFilters() {
    static std::unordered_map<ImGuiID, std::string> filters;
    return filters;
}

void drawSeverityIcon(ImDrawList* drawList,
                      const ImVec2& center,
                      float radius,
                      Severity severity,
                      ImU32 color) {
    const float stroke = (std::max)(1.4f, radius * 0.22f);
    switch (severity) {
    case Severity::Info: {
        drawList->AddCircle(center, radius, color, 16, stroke);
        drawList->AddCircleFilled(
            ImVec2(center.x, center.y - radius * 0.38f),
            stroke * 0.65f,
            color,
            8
        );
        drawList->AddLine(
            ImVec2(center.x, center.y - radius * 0.08f),
            ImVec2(center.x, center.y + radius * 0.48f),
            color,
            stroke
        );
        break;
    }
    case Severity::Success: {
        drawList->AddCircle(center, radius, color, 16, stroke);
        const ImVec2 p0(center.x - radius * 0.42f, center.y + radius * 0.04f);
        const ImVec2 p1(center.x - radius * 0.10f, center.y + radius * 0.36f);
        const ImVec2 p2(center.x + radius * 0.45f, center.y - radius * 0.32f);
        drawList->AddLine(p0, p1, color, stroke);
        drawList->AddLine(p1, p2, color, stroke);
        break;
    }
    case Severity::Warning: {
        const ImVec2 top(center.x, center.y - radius * 0.92f);
        const ImVec2 left(center.x - radius * 0.90f, center.y + radius * 0.78f);
        const ImVec2 right(center.x + radius * 0.90f, center.y + radius * 0.78f);
        drawList->AddTriangle(top, right, left, color, stroke);
        drawList->AddLine(
            ImVec2(center.x, center.y - radius * 0.32f),
            ImVec2(center.x, center.y + radius * 0.22f),
            color,
            stroke
        );
        drawList->AddCircleFilled(
            ImVec2(center.x, center.y + radius * 0.48f),
            stroke * 0.65f,
            color,
            8
        );
        break;
    }
    case Severity::Error: {
        drawList->AddCircle(center, radius, color, 16, stroke);
        const float d = radius * 0.38f;
        drawList->AddLine(
            ImVec2(center.x - d, center.y - d),
            ImVec2(center.x + d, center.y + d),
            color,
            stroke
        );
        drawList->AddLine(
            ImVec2(center.x + d, center.y - d),
            ImVec2(center.x - d, center.y + d),
            color,
            stroke
        );
        break;
    }
    }
}

void drawBadgePill(ImDrawList* drawList,
                   const ImVec2& minPos,
                   const ImVec2& maxPos,
                   const char* text,
                   const ImVec4& tint,
                   const ThemeTokens& t,
                   float rounding) {
    const ImVec4 fill = withAlpha(tint, 0.20f);
    const ImVec4 border = withAlpha(tint, 0.48f);
    const ImVec4 textColor = lerpColor(tint, t.text, 0.55f);

    drawList->AddRectFilled(minPos, maxPos, toU32(fill), rounding);
    drawList->AddRect(minPos, maxPos, toU32(border), rounding, ImDrawFlags_RoundCornersAll, 1.0f);

    const ImVec2 textSize = ImGui::CalcTextSize(text);
    const ImVec2 textPos(
        minPos.x + ((maxPos.x - minPos.x) - textSize.x) * 0.5f,
        minPos.y + ((maxPos.y - minPos.y) - textSize.y) * 0.5f
    );
    drawList->AddText(textPos, toU32(textColor), text);
}

} // namespace

ThemeTokens tokens() {
    const Theme& theme = ThemeManager::instance().current();
    const SectionSettings& sec = ThemeManager::instance().getSectionSettings();
    const ImGuiStyle& style = ImGui::GetStyle();

    ThemeTokens out;
    out.font_size = ImGui::GetFontSize();
    out.row_height = ImGui::GetFrameHeight();
    out.rounding = (std::max)(2.0f, theme.style.frameRounding);

    out.accent = theme.colors.accent;
    out.text = theme.colors.text;
    out.text_muted = theme.colors.textMuted;
    out.success = theme.colors.success;
    out.warning = theme.colors.warning;
    out.error = theme.colors.error;
    out.input_bg = theme.colors.surface;

    const float panelAlpha = std::clamp(style.Colors[ImGuiCol_WindowBg].w, 0.65f, 0.96f);
    out.card_bg = withAlpha(
        lerpColor(theme.colors.surface, theme.colors.background, 0.35f),
        panelAlpha
    );

    if (sec.style == SectionHeaderStyle::ThemeAccent) {
        out.card_header_bg = withAlpha(
            lerpColor(theme.colors.secondary, theme.colors.accent, 0.16f),
            0.92f
        );
    } else if (sec.style == SectionHeaderStyle::LegacyRainbow) {
        out.card_header_bg = withAlpha(
            lerpColor(theme.colors.secondary, theme.colors.accent, 0.22f),
            0.94f
        );
    } else {
        out.card_header_bg = withAlpha(
            lerpColor(theme.colors.secondary, theme.colors.border, 0.18f),
            0.90f
        );
    }

    const float borderAlpha = std::clamp(
        (std::max)(theme.colors.border.w, sec.borderAlpha * 1.4f),
        0.22f,
        0.70f
    );
    out.card_border = withAlpha(
        lerpColor(theme.colors.border, theme.colors.textMuted, 0.22f),
        borderAlpha
    );

    // Keep axis hues semantic RGB while adapting luminance toward theme text for crisp contrast.
    const float bgLuma = luminance(out.input_bg);
    const float contrastBlend = (bgLuma < 0.5f) ? 0.16f : 0.24f;
    out.axis_x = lerpColor(ImVec4(0.92f, 0.28f, 0.28f, 1.0f), out.text, contrastBlend);
    out.axis_y = lerpColor(ImVec4(0.28f, 0.78f, 0.36f, 1.0f), out.text, contrastBlend);
    out.axis_z = lerpColor(ImVec4(0.28f, 0.56f, 0.94f, 1.0f), out.text, contrastBlend);

    out.card_bg_u32 = toU32(out.card_bg);
    out.card_header_bg_u32 = toU32(out.card_header_bg);
    out.card_border_u32 = toU32(out.card_border);
    out.input_bg_u32 = toU32(out.input_bg);
    out.accent_u32 = toU32(out.accent);
    out.text_u32 = toU32(out.text);
    out.text_muted_u32 = toU32(out.text_muted);
    out.success_u32 = toU32(out.success);
    out.warning_u32 = toU32(out.warning);
    out.error_u32 = toU32(out.error);
    out.axis_x_u32 = toU32(out.axis_x);
    out.axis_y_u32 = toU32(out.axis_y);
    out.axis_z_u32 = toU32(out.axis_z);

    return out;
}

float labelColumnWidth(float availableWidth) {
    const float font = ImGui::GetFontSize();
    return (std::max)(0.0f, (std::min)(availableWidth * 0.38f, font * 10.5f));
}

bool isStackedLayout(float availableWidth, float trailingWidth) {
    const float font = ImGui::GetFontSize();
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float labelW = labelColumnWidth(availableWidth);
    const float controlSpace = availableWidth - labelW - trailingWidth - gap * 2.0f;
    return controlSpace < font * 7.0f;
}

bool beginCard(const char* id, const char* title, const CardOptions& options) {
    const ThemeTokens t = tokens();
    const SectionSettings& sec = ThemeManager::instance().getSectionSettings();
    const ImGuiStyle& style = ImGui::GetStyle();

    ImGui::PushID(id ? id : (title ? title : "##card"));

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const float availWidth = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float startLocalX = ImGui::GetCursorPosX();
    const float headerLocalY = ImGui::GetCursorPosY();
    const ImVec2 headerMin = ImGui::GetCursorScreenPos();

    const float padY = (sec.style == SectionHeaderStyle::LegacyRainbow)
        ? (std::max)(4.0f, t.font_size * 0.30f)
        : (std::max)(sec.headerPaddingY, t.font_size * 0.22f);

    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(t.font_size * 0.45f, padY));
    const float headerHeight = ImGui::GetFrameHeight();
    const ImVec2 headerMax(headerMin.x + availWidth, headerMin.y + headerHeight);

    ImVec4 headerAccent = t.accent;
    if (options.badge_color.w > 0.0f
        && (!sec.overrideSectionAccentsWithTheme
            || sec.style == SectionHeaderStyle::LegacyRainbow)) {
        headerAccent = options.badge_color;
    }

    const ImGuiID headerId = ImGui::GetID("##card_hdr");
    const bool wasOpen = ImGui::GetStateStorage()->GetInt(
        headerId, options.default_open ? 1 : 0) != 0;

    drawList->AddRectFilled(
        headerMin,
        headerMax,
        t.card_header_bg_u32,
        t.rounding,
        wasOpen ? ImDrawFlags_RoundCornersTop : ImDrawFlags_RoundCornersAll
    );

    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, withAlpha(headerAccent, 0.12f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, withAlpha(headerAccent, 0.20f));
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth
        | ImGuiTreeNodeFlags_AllowOverlap
        | ImGuiTreeNodeFlags_FramePadding
        | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    if (options.default_open) {
        flags |= ImGuiTreeNodeFlags_DefaultOpen;
    }

    const bool opened = ImGui::TreeNodeEx("##card_hdr", flags);

    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar();

    showHoveredTooltip(options.tooltip, t.font_size);

    float contentX = headerMin.x + ImGui::GetTreeNodeToLabelSpacing();
    if (options.enabled_toggle != nullptr) {
        const float checkPad = (std::max)(1.0f, t.font_size * 0.10f);
        const float checkSide = t.font_size + checkPad * 2.0f;
        const float offsetY = (std::max)(0.0f, (headerHeight - checkSide) * 0.5f);

        ImGui::SameLine(startLocalX + ImGui::GetTreeNodeToLabelSpacing());
        ImGui::SetCursorPosY(headerLocalY + offsetY);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(checkPad, checkPad));
        ImGui::Checkbox("##card_enabled", options.enabled_toggle);
        ImGui::PopStyleVar();

        contentX += checkSide + style.ItemSpacing.x * 0.75f;
    }

    float titleRightLimit = headerMax.x - t.font_size * 0.45f;
    if (options.badge && options.badge[0] != '\0') {
        const ImVec2 badgeTextSize = ImGui::CalcTextSize(options.badge);
        const float badgePadX = t.font_size * 0.45f;
        const float badgePadY = t.font_size * 0.14f;
        const float badgeW = badgeTextSize.x + badgePadX * 2.0f;
        const float badgeH = (std::min)(headerHeight - 4.0f, badgeTextSize.y + badgePadY * 2.0f);
        const ImVec2 badgeMin(
            headerMax.x - t.font_size * 0.45f - badgeW,
            headerMin.y + (headerHeight - badgeH) * 0.5f
        );
        const ImVec2 badgeMax(badgeMin.x + badgeW, badgeMin.y + badgeH);
        const ImVec4 badgeTint = (options.badge_color.w > 0.0f) ? options.badge_color : t.accent;
        drawBadgePill(
            drawList,
            badgeMin,
            badgeMax,
            options.badge,
            badgeTint,
            t,
            badgeH * 0.5f
        );
        titleRightLimit = badgeMin.x - t.font_size * 0.45f;
    }

    const bool isEnabled = (options.enabled_toggle == nullptr) || *options.enabled_toggle;
    const ImVec4 titleColor = isEnabled ? t.text : t.text_muted;
    const float textY = headerMin.y + (headerHeight - t.font_size) * 0.5f;

    drawList->PushClipRect(
        ImVec2(contentX, headerMin.y),
        ImVec2((std::max)(contentX, titleRightLimit), headerMax.y),
        true
    );
    drawList->AddText(ImVec2(contentX, textY), toU32(titleColor), title ? title : "");
    drawList->PopClipRect();

    const ImU32 leftBarColor = toU32(
        (sec.style == SectionHeaderStyle::FlatMonochrome) ? t.accent : headerAccent
    );

    if (opened) {
        const size_t depth = cardStack().size();
        auto& pool = splitterPool();
        if (depth >= pool.size()) {
            pool.emplace_back();
        }

        CardState state;
        state.startPos = headerMin;
        state.headerBottomY = headerMax.y;
        state.width = availWidth;
        state.rounding = t.rounding;
        state.indent = t.font_size * 0.50f;
        state.cardBgColor = t.card_bg_u32;
        state.borderColor = t.card_border_u32;
        state.leftBarColor = leftBarColor;
        state.drawLeftBar = sec.showLeftBar;
        state.drawList = drawList;
        state.splitter = &pool[depth];

        state.splitter->Split(drawList, 2);
        state.splitter->SetCurrentChannel(drawList, 1);

        cardStack().push_back(state);
        ImGui::Indent(state.indent);
        ImGui::Spacing();
        return true;
    }

    drawList->AddRect(
        headerMin,
        headerMax,
        t.card_border_u32,
        t.rounding,
        ImDrawFlags_RoundCornersAll,
        1.0f
    );
    if (sec.showLeftBar) {
        const float barW = (std::max)(2.5f, t.font_size * 0.18f);
        drawList->AddRectFilled(
            ImVec2(headerMin.x, headerMin.y + 1.0f),
            ImVec2(headerMin.x + barW, headerMax.y - 1.0f),
            leftBarColor,
            1.0f
        );
    }
    ImGui::Dummy(ImVec2(0.0f, t.font_size * 0.12f));
    ImGui::PopID();
    return false;
}

void endCard() {
    if (cardStack().empty()) {
        return;
    }

    const CardState state = cardStack().back();
    cardStack().pop_back();
    const float fontSize = ImGui::GetFontSize();

    ImGui::Dummy(ImVec2(0.0f, fontSize * 0.18f));
    ImGui::Unindent(state.indent);

    const float bottomY = (std::max)(state.headerBottomY, ImGui::GetCursorScreenPos().y);

    state.splitter->SetCurrentChannel(state.drawList, 0);
    state.drawList->AddRectFilled(
        ImVec2(state.startPos.x, state.headerBottomY),
        ImVec2(state.startPos.x + state.width, bottomY),
        state.cardBgColor,
        state.rounding,
        ImDrawFlags_RoundCornersBottom
    );
    state.splitter->Merge(state.drawList);

    state.drawList->AddRect(
        state.startPos,
        ImVec2(state.startPos.x + state.width, bottomY),
        state.borderColor,
        state.rounding,
        ImDrawFlags_RoundCornersAll,
        1.0f
    );
    if (state.drawLeftBar) {
        const float barW = (std::max)(2.5f, fontSize * 0.18f);
        state.drawList->AddRectFilled(
            ImVec2(state.startPos.x, state.startPos.y + 1.0f),
            ImVec2(state.startPos.x + barW, state.headerBottomY - 1.0f),
            state.leftBarColor,
            1.0f
        );
    }

    ImGui::Dummy(ImVec2(0.0f, fontSize * 0.16f));
    ImGui::PopID();
}

bool floatRow(const char* id,
              const char* label,
              float* value,
              float speed,
              float minVal,
              float maxVal,
              const char* format,
              const FieldMeta& meta) {
    if (!value) {
        return false;
    }
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);
    const char* fmt = (format && format[0] != '\0') ? format : "%.2f";
    const bool changed = ImGui::DragFloat("##val", value, speed, minVal, maxVal, fmt);
    drawEmbeddedUnit(meta.unit, t);
    showHoveredTooltip(meta.tooltip, t.font_size);
    return changed;
}

bool sliderFloatRow(const char* id,
                    const char* label,
                    float* value,
                    float minVal,
                    float maxVal,
                    const char* format,
                    const FieldMeta& meta) {
    if (!value) {
        return false;
    }
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);
    const char* fmt = (format && format[0] != '\0') ? format : "%.2f";
    const bool changed = ImGui::SliderFloat("##val", value, minVal, maxVal, fmt);
    drawEmbeddedUnit(meta.unit, t);
    showHoveredTooltip(meta.tooltip, t.font_size);
    return changed;
}

bool intRow(const char* id,
            const char* label,
            int* value,
            int minVal,
            int maxVal,
            const FieldMeta& meta) {
    if (!value) {
        return false;
    }
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);
    const float speed = (minVal < maxVal && (maxVal - minVal) <= 20) ? 0.25f : 1.0f;
    const bool changed = ImGui::DragInt("##val", value, speed, minVal, maxVal);
    drawEmbeddedUnit(meta.unit, t);
    showHoveredTooltip(meta.tooltip, t.font_size);
    return changed;
}

bool checkboxRow(const char* id,
                 const char* label,
                 bool* value,
                 const FieldMeta& meta) {
    if (!value) {
        return false;
    }
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);
    const bool changed = ImGui::Checkbox("##val", value);
    showHoveredTooltip(meta.tooltip, t.font_size);
    if (meta.unit && meta.unit[0] != '\0') {
        ImGui::SameLine(0.0f, ImGui::GetStyle().ItemSpacing.x * 0.6f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_muted, "%s", meta.unit);
    }
    return changed;
}

bool textRow(const char* id,
             const char* label,
             std::string& value,
             const char* placeholder,
             const FieldMeta& meta) {
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);
    const char* hint = placeholder ? placeholder : "";
    const bool changed = ImGui::InputTextWithHint(
        "##val",
        hint,
        value.data(),
        value.capacity() + 1,
        ImGuiInputTextFlags_CallbackResize,
        resizeStringCallback,
        &value
    );
    drawEmbeddedUnit(meta.unit, t);
    showHoveredTooltip(meta.tooltip, t.font_size);
    return changed;
}

bool comboRow(const char* id,
              const char* label,
              int* currentIndex,
              const char* const* items,
              int itemCount,
              const FieldMeta& meta) {
    if (!currentIndex || !items || itemCount <= 0) {
        return false;
    }
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);

    const char* preview = "";
    if (*currentIndex >= 0 && *currentIndex < itemCount && items[*currentIndex]) {
        preview = items[*currentIndex];
    }

    bool changed = false;
    if (ImGui::BeginCombo("##val", preview)) {
        for (int i = 0; i < itemCount; ++i) {
            const char* itemText = items[i] ? items[i] : "";
            const bool isSelected = (*currentIndex == i);
            if (ImGui::Selectable(itemText, isSelected)) {
                *currentIndex = i;
                changed = true;
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    showHoveredTooltip(meta.tooltip, t.font_size);
    return changed;
}

bool segmentedRow(const char* id,
                  const char* label,
                  int* currentIndex,
                  const char* const* items,
                  int itemCount,
                  const FieldMeta& meta) {
    if (!currentIndex || !items || itemCount <= 0) {
        return false;
    }
    const ThemeTokens t = tokens();
    RowScope row(id, label, meta, t);

    const float totalW = row.controlWidth();
    const float height = t.row_height;
    const float segW = totalW / static_cast<float>(itemCount);
    const ImVec2 basePos = ImGui::GetCursorScreenPos();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    drawList->AddRectFilled(
        basePos,
        ImVec2(basePos.x + totalW, basePos.y + height),
        t.input_bg_u32,
        t.rounding
    );

    bool changed = false;
    for (int i = 0; i < itemCount; ++i) {
        ImGui::PushID(i);
        const ImVec2 segMin(basePos.x + segW * static_cast<float>(i), basePos.y);
        const ImVec2 segMax(
            (i == itemCount - 1) ? (basePos.x + totalW) : (segMin.x + segW),
            basePos.y + height
        );

        if (i > 0) {
            ImGui::SameLine(0.0f, 0.0f);
        }
        if (ImGui::InvisibleButton("##seg", ImVec2((std::max)(1.0f, segMax.x - segMin.x), height))) {
            if (*currentIndex != i) {
                *currentIndex = i;
                changed = true;
            }
        }
        const bool hovered = ImGui::IsItemHovered();
        const bool selected = (*currentIndex == i);

        ImDrawFlags cornerFlags = ImDrawFlags_RoundCornersNone;
        if (itemCount == 1) {
            cornerFlags = ImDrawFlags_RoundCornersAll;
        } else if (i == 0) {
            cornerFlags = ImDrawFlags_RoundCornersLeft;
        } else if (i == itemCount - 1) {
            cornerFlags = ImDrawFlags_RoundCornersRight;
        }

        if (selected) {
            const ImVec4 activeBg = lerpColor(t.input_bg, t.accent, 0.28f);
            drawList->AddRectFilled(segMin, segMax, toU32(activeBg), t.rounding, cornerFlags);
            drawList->AddRect(
                segMin,
                segMax,
                toU32(withAlpha(t.accent, 0.85f)),
                t.rounding,
                cornerFlags,
                1.0f
            );
        } else if (hovered) {
            const ImVec4 hoverBg = ImGui::GetStyleColorVec4(ImGuiCol_FrameBgHovered);
            drawList->AddRectFilled(segMin, segMax, toU32(hoverBg), t.rounding, cornerFlags);
        }

        if (i > 0 && !selected && (*currentIndex != i - 1)) {
            drawList->AddLine(
                ImVec2(segMin.x, segMin.y + 3.0f),
                ImVec2(segMin.x, segMax.y - 3.0f),
                t.card_border_u32,
                1.0f
            );
        }

        const char* segLabel = items[i] ? items[i] : "";
        const ImVec2 textSize = ImGui::CalcTextSize(segLabel);
        const ImVec2 textPos(
            segMin.x + ((segMax.x - segMin.x) - textSize.x) * 0.5f,
            segMin.y + (height - textSize.y) * 0.5f
        );
        drawList->PushClipRect(segMin, segMax, true);
        drawList->AddText(textPos, selected ? t.text_u32 : t.text_muted_u32, segLabel);
        drawList->PopClipRect();

        if (hovered && meta.tooltip && meta.tooltip[0] != '\0') {
            showHoveredTooltip(meta.tooltip, t.font_size);
        }
        ImGui::PopID();
    }

    drawList->AddRect(
        basePos,
        ImVec2(basePos.x + totalW, basePos.y + height),
        t.card_border_u32,
        t.rounding,
        ImDrawFlags_RoundCornersAll,
        1.0f
    );
    return changed;
}

bool vec3Row(const char* id,
             const char* label,
             float values[3],
             float speed,
             const char* format,
             const FieldMeta& meta,
             const char* pickButtonLabel,
             bool* pickClicked) {
    if (pickClicked) {
        *pickClicked = false;
    }
    if (!values) {
        return false;
    }

    const ThemeTokens t = tokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float subGap = (std::max)(2.0f, style.ItemSpacing.x * 0.45f);
    const bool hasUnit = (meta.unit && meta.unit[0] != '\0');
    const bool hasPick = (pickButtonLabel && pickButtonLabel[0] != '\0');

    const float unitW = hasUnit
        ? (ImGui::CalcTextSize(meta.unit).x + subGap)
        : 0.0f;
    const float pickBtnW = hasPick
        ? (ImGui::CalcTextSize(pickButtonLabel).x + style.FramePadding.x * 2.0f)
        : 0.0f;
    const float trailingW = unitW + (hasPick ? (pickBtnW + subGap) : 0.0f);

    RowScope row(id, label, meta, t, trailingW);
    const float vecW = (std::max)(t.font_size * 4.5f, row.controlWidth());
    const float compW = (std::max)(1.0f, (vecW - subGap * 2.0f) / 3.0f);
    const char* fmt = (format && format[0] != '\0') ? format : "%.2f";

    const char* axisIds[3] = {"##x", "##y", "##z"};
    const char* axisNames[3] = {"X", "Y", "Z"};
    const ImU32 axisColors[3] = {t.axis_x_u32, t.axis_y_u32, t.axis_z_u32};
    const float stripW = (std::max)(3.0f, t.font_size * 0.25f);

    bool changed = false;
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    for (int i = 0; i < 3; ++i) {
        if (i > 0) {
            ImGui::SameLine(0.0f, subGap);
        }
        ImGui::SetNextItemWidth(compW);
        if (ImGui::DragFloat(axisIds[i], &values[i], speed, 0.0f, 0.0f, fmt)) {
            changed = true;
        }
        const ImVec2 rMin = ImGui::GetItemRectMin();
        const ImVec2 rMax = ImGui::GetItemRectMax();
        drawList->AddRectFilled(
            rMin,
            ImVec2(rMin.x + stripW, rMax.y),
            axisColors[i],
            t.rounding,
            ImDrawFlags_RoundCornersLeft
        );

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            if (meta.tooltip && meta.tooltip[0] != '\0') {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(t.font_size * 26.0f);
                ImGui::Text("%s: %s", axisNames[i], meta.tooltip);
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            } else {
                showTooltipText(axisNames[i], t.font_size);
            }
        }
    }

    if (hasUnit) {
        ImGui::SameLine(0.0f, subGap);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_muted, "%s", meta.unit);
    }

    if (hasPick) {
        ImGui::SameLine(0.0f, subGap);
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_FrameBg));
        ImGui::PushStyleColor(
            ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_FrameBgHovered));
        ImGui::PushStyleColor(
            ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_FrameBgActive));
        if (ImGui::Button(pickButtonLabel, ImVec2(pickBtnW, t.row_height)) && pickClicked) {
            *pickClicked = true;
        }
        ImGui::PopStyleColor(3);
    }

    return changed;
}

bool referencePickerRow(const char* id,
                        const char* label,
                        std::string& value,
                        const std::vector<std::string>& candidates,
                        const char* emptyLabel,
                        const FieldMeta& meta) {
    const ThemeTokens t = tokens();
    const float gap = ImGui::GetStyle().ItemSpacing.x * 0.5f;
    const bool hasValue = !value.empty();
    const float clearW = hasValue ? t.row_height : 0.0f;
    const float trailingW = hasValue ? (clearW + gap) : 0.0f;

    RowScope row(id, label, meta, t, trailingW);

    const char* noneText = (emptyLabel && emptyLabel[0] != '\0') ? emptyLabel : "None";
    const char* preview = hasValue ? value.c_str() : noneText;
    const ImGuiID widgetId = ImGui::GetID("##picker");

    bool changed = false;
    if (!hasValue) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
    }
    const bool comboOpen = ImGui::BeginCombo("##picker", preview, ImGuiComboFlags_HeightLarge);
    if (!hasValue) {
        ImGui::PopStyleColor();
    }
    showHoveredTooltip(meta.tooltip, t.font_size);

    if (comboOpen) {
        std::string& filter = pickerFilters()[widgetId];
        if (ImGui::IsWindowAppearing()) {
            filter.clear();
            ImGui::SetKeyboardFocusHere();
        }

        ImGui::SetNextItemWidth(-1.0f);
        ImGui::InputTextWithHint(
            "##ref_filter",
            "Filter...",
            filter.data(),
            filter.capacity() + 1,
            ImGuiInputTextFlags_CallbackResize,
            resizeStringCallback,
            &filter
        );
        ImGui::Separator();

        if (containsCaseInsensitive(noneText, filter)) {
            if (ImGui::Selectable(noneText, !hasValue)) {
                if (hasValue) {
                    value.clear();
                    changed = true;
                }
                ImGui::CloseCurrentPopup();
            }
        }

        int matchCount = 0;
        for (const std::string& cand : candidates) {
            if (!containsCaseInsensitive(cand, filter)) {
                continue;
            }
            ++matchCount;
            const bool isSelected = (value == cand);
            if (ImGui::Selectable(cand.c_str(), isSelected)) {
                if (value != cand) {
                    value = cand;
                    changed = true;
                }
                ImGui::CloseCurrentPopup();
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }

        if (matchCount == 0 && !filter.empty()) {
            ImGui::TextColored(t.text_muted, "No matching items");
        }
        ImGui::EndCombo();
    }

    if (hasValue) {
        ImGui::SameLine(0.0f, gap);
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_FrameBg));
        ImGui::PushStyleColor(
            ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_FrameBgHovered));
        ImGui::PushStyleColor(
            ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_FrameBgActive));
        if (ImGui::Button("x##clear", ImVec2(clearW, t.row_height))) {
            value.clear();
            changed = true;
        }
        ImGui::PopStyleColor(3);
        showHoveredTooltip("Clear reference", t.font_size);
    }

    return changed;
}

bool beginAdvanced(const char* id, const char* label) {
    const ThemeTokens t = tokens();
    ImGui::PushID(id ? id : (label ? label : "##advanced"));

    const float padY = (std::max)(2.0f, t.font_size * 0.18f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(t.font_size * 0.35f, padY));
    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, withAlpha(t.accent, 0.10f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, withAlpha(t.accent, 0.16f));
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);

    const ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth
        | ImGuiTreeNodeFlags_FramePadding
        | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    const bool opened = ImGui::TreeNodeEx(label ? label : "Advanced", flags);

    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar();

    if (opened) {
        AdvancedState state;
        state.startPos = ImGui::GetCursorScreenPos();
        state.indent = t.font_size * 0.75f;
        state.guideColor = t.card_border_u32;
        advancedStack().push_back(state);

        ImGui::Indent(state.indent);
        ImGui::Spacing();
        return true;
    }

    ImGui::PopID();
    return false;
}

void endAdvanced() {
    if (advancedStack().empty()) {
        return;
    }
    const AdvancedState state = advancedStack().back();
    advancedStack().pop_back();

    ImGui::Spacing();
    ImGui::Unindent(state.indent);

    const float endY = ImGui::GetCursorScreenPos().y;
    if (endY > state.startPos.y) {
        const float lineX = state.startPos.x + state.indent * 0.35f;
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(lineX, state.startPos.y),
            ImVec2(lineX, endY - ImGui::GetStyle().ItemSpacing.y * 0.5f),
            state.guideColor,
            1.0f
        );
    }

    ImGui::PopID();
}

bool validationBanner(Severity severity,
                      const char* message,
                      const char* actionLabel) {
    const ThemeTokens t = tokens();
    const ImGuiStyle& style = ImGui::GetStyle();

    ImVec4 tint = t.accent;
    switch (severity) {
    case Severity::Info:
        tint = t.accent;
        break;
    case Severity::Success:
        tint = t.success;
        break;
    case Severity::Warning:
        tint = t.warning;
        break;
    case Severity::Error:
        tint = t.error;
        break;
    }

    const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float padX = t.font_size * 0.65f;
    const float padY = t.font_size * 0.45f;
    const float iconR = t.font_size * 0.45f;
    const float iconSlot = iconR * 2.0f + t.font_size * 0.55f;
    const bool hasAction = (actionLabel && actionLabel[0] != '\0');
    const float btnW = hasAction
        ? (ImGui::CalcTextSize(actionLabel).x + style.FramePadding.x * 2.2f)
        : 0.0f;
    const float btnH = t.row_height;
    const bool inlineAction = hasAction && (avail - padX * 2.0f - iconSlot - btnW > t.font_size * 10.0f);

    const char* safeMsg = message ? message : "";
    const float textWrapW = (std::max)(
        t.font_size * 4.0f,
        avail - padX * 2.0f - iconSlot - (inlineAction ? (btnW + style.ItemSpacing.x) : 0.0f)
    );
    const ImVec2 msgSize = ImGui::CalcTextSize(safeMsg, nullptr, false, textWrapW);
    const float bodyH = (std::max)(iconR * 2.0f, msgSize.y);
    const float stackedActionH = (hasAction && !inlineAction)
        ? (btnH + t.font_size * 0.40f)
        : 0.0f;
    const float totalH = padY * 2.0f + (std::max)(bodyH, inlineAction ? btnH : 0.0f) + stackedActionH;

    const ImVec2 boxMin = ImGui::GetCursorScreenPos();
    const ImVec2 boxMax(boxMin.x + avail, boxMin.y + totalH);

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec4 bg = lerpColor(t.card_bg, tint, 0.15f);
    const ImVec4 border = withAlpha(tint, 0.50f);
    const float barW = (std::max)(3.0f, t.font_size * 0.20f);

    drawList->AddRectFilled(boxMin, boxMax, toU32(bg), t.rounding);
    drawList->AddRect(boxMin, boxMax, toU32(border), t.rounding, ImDrawFlags_RoundCornersAll, 1.0f);
    drawList->AddRectFilled(
        boxMin,
        ImVec2(boxMin.x + barW, boxMax.y),
        toU32(tint),
        t.rounding,
        ImDrawFlags_RoundCornersLeft
    );

    const ImVec2 iconCenter(
        boxMin.x + padX + iconR,
        boxMin.y + padY + bodyH * 0.5f
    );
    drawSeverityIcon(drawList, iconCenter, iconR, severity, toU32(tint));

    const ImVec2 textPos(
        boxMin.x + padX + iconSlot,
        boxMin.y + padY + (bodyH - msgSize.y) * 0.5f
    );
    drawList->AddText(
        ImGui::GetFont(),
        t.font_size,
        textPos,
        t.text_u32,
        safeMsg,
        nullptr,
        textWrapW
    );

    bool actionClicked = false;
    if (hasAction) {
        ImGui::PushID(safeMsg);
        const ImVec2 btnPos = inlineAction
            ? ImVec2(boxMax.x - padX - btnW, boxMin.y + (totalH - btnH) * 0.5f)
            : ImVec2(boxMin.x + padX + iconSlot, boxMax.y - padY - btnH);

        ImGui::SetCursorScreenPos(btnPos);
        ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(tint, 0.22f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(tint, 0.36f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(tint, 0.48f));
        ImGui::PushStyleColor(ImGuiCol_Text, t.text);
        if (ImGui::Button(actionLabel, ImVec2(btnW, btnH))) {
            actionClicked = true;
        }
        ImGui::PopStyleColor(4);
        ImGui::SetCursorScreenPos(boxMin);
        ImGui::PopID();
    }

    ImGui::Dummy(ImVec2(avail, totalH));
    return actionClicked;
}

int emptyStateRecipes(const char* title,
                      const char* subtitle,
                      const std::vector<QuickRecipe>& recipes) {
    const ThemeTokens t = tokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float pad = t.font_size * 0.85f;
    const ImVec2 startPos = ImGui::GetCursorScreenPos();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const size_t depth = cardStack().size();
    auto& pool = splitterPool();
    if (depth >= pool.size()) {
        pool.emplace_back();
    }
    ImDrawListSplitter& splitter = pool[depth];
    splitter.Split(drawList, 2);
    splitter.SetCurrentChannel(drawList, 1);

    ImGui::PushID(title ? title : "##empty_recipes");
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, pad * 0.65f));
    ImGui::Indent(pad);

    const float innerW = (std::max)(1.0f, avail - pad * 2.0f);
    if (title && title[0] != '\0') {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + innerW);
        ImGui::TextColored(t.text, "%s", title);
        ImGui::PopTextWrapPos();
    }
    if (subtitle && subtitle[0] != '\0') {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + innerW);
        ImGui::TextColored(t.text_muted, "%s", subtitle);
        ImGui::PopTextWrapPos();
    }

    int clickedIndex = -1;
    if (!recipes.empty()) {
        ImGui::Spacing();
        const float btnH = t.row_height * 1.10f;
        float rowUsedW = 0.0f;
        for (size_t i = 0; i < recipes.size(); ++i) {
            const QuickRecipe& r = recipes[i];
            const char* btnLabel = (r.label && r.label[0] != '\0') ? r.label : "Recipe";
            const float desiredW = (std::min)(
                innerW,
                ImGui::CalcTextSize(btnLabel).x + style.FramePadding.x * 2.6f
            );

            if (i > 0 && (rowUsedW + style.ItemSpacing.x + desiredW) <= innerW) {
                ImGui::SameLine();
                rowUsedW += style.ItemSpacing.x + desiredW;
            } else {
                rowUsedW = desiredW;
            }

            ImGui::PushID(static_cast<int>(i));
            ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(t.accent, 0.16f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(t.accent, 0.28f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(t.accent, 0.40f));
            ImGui::PushStyleColor(ImGuiCol_Text, t.text);
            if (ImGui::Button(btnLabel, ImVec2(desiredW, btnH))) {
                clickedIndex = static_cast<int>(i);
            }
            ImGui::PopStyleColor(4);
            showHoveredTooltip(r.tooltip, t.font_size);
            ImGui::PopID();
        }
    }

    ImGui::Unindent(pad);
    ImGui::Dummy(ImVec2(0.0f, pad * 0.65f));
    ImGui::EndGroup();
    ImGui::PopID();

    const float bottomY = (std::max)(startPos.y + pad * 2.0f, ImGui::GetItemRectMax().y);
    const ImVec2 boxMax(startPos.x + avail, bottomY);

    splitter.SetCurrentChannel(drawList, 0);
    drawList->AddRectFilled(startPos, boxMax, t.card_bg_u32, t.rounding);
    splitter.Merge(drawList);
    drawList->AddRect(startPos, boxMax, t.card_border_u32, t.rounding, ImDrawFlags_RoundCornersAll, 1.0f);

    return clickedIndex;
}

void chip(const char* text, const ImVec4& tint) {
    const ThemeTokens t = tokens();
    const char* safeText = text ? text : "";
    const ImVec4 resolvedTint = (tint.w > 0.0f) ? tint : t.accent;
    const ImVec2 textSize = ImGui::CalcTextSize(safeText);
    const float padX = t.font_size * 0.48f;
    const float padY = t.font_size * 0.16f;
    const ImVec2 chipSize(textSize.x + padX * 2.0f, textSize.y + padY * 2.0f);
    const ImVec2 minPos = ImGui::GetCursorScreenPos();
    const ImVec2 maxPos(minPos.x + chipSize.x, minPos.y + chipSize.y);

    drawBadgePill(
        ImGui::GetWindowDrawList(),
        minPos,
        maxPos,
        safeText,
        resolvedTint,
        t,
        chipSize.y * 0.5f
    );
    ImGui::Dummy(chipSize);
}

} // namespace UI::Authoring
