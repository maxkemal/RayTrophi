// HUD editor: icon / icon_counter rows and the Animation section. Script-writable means
// panel-editable: every field the HUD parser accepts for these has a row here.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "UI/HudCanvasEditorIconAnim.h"

#include "Game/HudImages.h"
#include "ProjectManager.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "scene_ui.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>

namespace HudCanvasEditorUI {
namespace {

using json = nlohmann::json;

std::string toUtf8(const std::filesystem::path &path) {
    const auto text = path.generic_u8string();
    return std::string(text.begin(), text.end());
}

// Converts a picked absolute file into a project-relative path ("" + error when it lies
// outside the project folder, because the HUD only loads project-relative images).
std::string projectRelative(const std::string &chosen, std::string &error) {
    const std::string project = ProjectManager::getInstance().getCurrentFilePath();
    if (project.empty()) {
        error = "Save the project first: HUD images are project-relative.";
        return {};
    }
    const std::filesystem::path root =
        std::filesystem::path(std::u8string(project.begin(), project.end())).parent_path();
    const std::filesystem::path file(std::u8string(chosen.begin(), chosen.end()));
    std::error_code ec;
    const auto relative = std::filesystem::relative(file, root, ec);
    const std::string text = ec ? std::string() : toUtf8(relative);
    if (text.empty() || text.rfind("..", 0) == 0) {
        error = "Choose an image inside the project folder.";
        return {};
    }
    return text;
}

std::string &pickError() {
    static std::string value;
    return value;
}

bool imagePathRow(json &d, const char *id, const char *label, const char *key) {
    bool changed = false;
    std::string value = d.value(key, std::string());
    UI::Authoring::FieldMeta meta;
    meta.tooltip = "Project-relative image (.png .jpg .tga .bmp). A missing file draws nothing "
                   "and is listed under missing_images in hud.status.";
    ImGui::PushID(id);
    if (UI::Authoring::textRow(id, label, value, "assets/ui/icons.png", meta)) {
        d[key] = value;
        changed = true;
    }
    if (ImGui::Button("Browse...")) {
        const std::string chosen = SceneUI::openFileDialogW(
            L"Images (PNG, JPG, TGA, BMP)\0*.png;*.jpg;*.jpeg;*.tga;*.bmp\0All Files\0*.*\0");
        if (!chosen.empty()) {
            std::string error;
            const std::string relative = projectRelative(chosen, error);
            pickError() = error;
            if (!relative.empty()) {
                d[key] = relative;
                value = relative;
                changed = true;
            }
        }
    }
    if (!pickError().empty()) {
        ImGui::SameLine();
        ImGui::TextColored(UI::Authoring::tokens().error, "%s", pickError().c_str());
    }
    if (!value.empty()) {
        if (const std::string problem = Game::hudImageProblem(value); !problem.empty()) {
            ImGui::TextColored(UI::Authoring::tokens().warning, "Image problem: %s", problem.c_str());
        }
    }
    ImGui::PopID();
    return changed;
}

bool floatField(json &obj, const char *id, const char *label, const char *key, float fallback,
                float minimum, float maximum, float speed, const char *unit = nullptr,
                const char *tooltip = nullptr) {
    float value = obj.value(key, fallback);
    UI::Authoring::FieldMeta meta;
    meta.unit = unit;
    meta.tooltip = tooltip;
    if (UI::Authoring::floatRow(id, label, &value, speed, minimum, maximum, "%.2f", meta)) {
        obj[key] = std::clamp(value, minimum, maximum);
        return true;
    }
    return false;
}

bool intPairField(json &obj, const char *id_a, const char *id_b, const char *label_a,
                  const char *label_b, const char *key, int fallback_a, int fallback_b, int minimum,
                  int maximum) {
    std::array<int, 2> value{fallback_a, fallback_b};
    if (obj.contains(key) && obj[key].is_array() && obj[key].size() == 2) {
        value = {obj[key][0].get<int>(), obj[key][1].get<int>()};
    }
    bool changed = UI::Authoring::intRow(id_a, label_a, &value[0], minimum, maximum);
    changed |= UI::Authoring::intRow(id_b, label_b, &value[1], minimum, maximum);
    if (changed) {
        obj[key] = {value[0], value[1]};
    }
    return changed;
}

// Optional tint colour on an anim block: the presence of "color" is the toggle.
bool optionalColor(json &block, const IconAnimRows &rows, const char *id,
                   const json &default_color) {
    bool changed = false;
    bool has = block.contains("color");
    if (UI::Authoring::checkboxRow(id, "Tint colour", &has,
                                   UI::Authoring::FieldMeta{"Off: the widget's own opacity is used"})) {
        if (has) {
            block["color"] = default_color;
        } else {
            block.erase("color");
        }
        changed = true;
    }
    if (has) {
        changed |= rows.color(block, (std::string(id) + "_c").c_str(), "Colour", "color");
    }
    return changed;
}

bool transitionBlock(json &anim, const IconAnimRows &rows, const char *key, const char *label) {
    (void)rows;
    bool changed = false;
    bool enabled = anim.contains(key);
    const std::string id = std::string("anim_") + key;
    if (UI::Authoring::checkboxRow(id.c_str(), label, &enabled)) {
        if (enabled) {
            anim[key] = {{"kind", "fade"}, {"from", {0.0, 0.0}}, {"duration_s", 0.25}};
        } else {
            anim.erase(key);
        }
        changed = true;
    }
    if (!enabled) {
        return changed;
    }
    json &block = anim[key];
    constexpr const char *kinds[] = {"fade", "slide"};
    const std::string current = block.value("kind", std::string("fade"));
    int kind = current == "slide" ? 1 : 0;
    if (UI::Authoring::comboRow((id + "_kind").c_str(), "Style", &kind, kinds, 2)) {
        block["kind"] = kinds[kind];
        changed = true;
    }
    if (block.value("kind", std::string("fade")) == "slide") {
        float from[2] = {0.0f, 0.0f};
        if (block.contains("from") && block["from"].is_array() && block["from"].size() == 2) {
            from[0] = block["from"][0].get<float>();
            from[1] = block["from"][1].get<float>();
        }
        bool moved = UI::Authoring::floatRow((id + "_dx").c_str(), "From X", &from[0], 1.0f,
                                             -4096.0f, 4096.0f, "%.0f",
                                             UI::Authoring::FieldMeta{nullptr, "px"});
        moved |= UI::Authoring::floatRow((id + "_dy").c_str(), "From Y", &from[1], 1.0f, -4096.0f,
                                         4096.0f, "%.0f", UI::Authoring::FieldMeta{nullptr, "px"});
        if (moved) {
            block["from"] = {from[0], from[1]};
            changed = true;
        }
    }
    changed |= floatField(block, (id + "_dur").c_str(), "Duration", "duration_s", 0.25f, 0.05f,
                          10.0f, 0.01f, "s");
    return changed;
}

} // namespace

bool drawIconCard(json &d, const std::string &type, const IconAnimRows &rows) {
    bool changed = false;
    if (!UI::Authoring::beginCard("hud_icon", "Icon",
                                  {.badge = type.c_str(), .default_open = true})) {
        return false;
    }
    changed |= imagePathRow(d, "icon_path", "Image", "icon");

    constexpr const char *modes[] = {"Whole image", "Atlas cell", "UV rect"};
    int mode = d.contains("cell") ? 1 : (d.contains("uv") ? 2 : 0);
    if (UI::Authoring::comboRow("icon_region", "Region", &mode, modes, 3,
                                UI::Authoring::FieldMeta{"Whole image, one cell of a col x row "
                                                         "atlas, or a normalised sub-rect"})) {
        d.erase("cell");
        d.erase("empty_cell");
        d.erase("grid");
        d.erase("uv");
        if (mode == 1) {
            d["grid"] = {4, 4};
            d["cell"] = {0, 0};
        } else if (mode == 2) {
            d["uv"] = {0.0, 0.0, 1.0, 1.0};
        }
        changed = true;
    }
    if (mode == 1) {
        changed |= intPairField(d, "grid_cols", "grid_rows", "Atlas columns", "Atlas rows",
                                "grid", 4, 4, 1, 256);
        changed |= intPairField(d, "cell_col", "cell_row", "Cell column", "Cell row", "cell", 0,
                                0, 0, 255);
    } else if (mode == 2) {
        std::array<float, 4> uv{0.0f, 0.0f, 1.0f, 1.0f};
        if (d.contains("uv") && d["uv"].is_array() && d["uv"].size() == 4) {
            for (int i = 0; i < 4; ++i) {
                uv[i] = d["uv"][i].get<float>();
            }
        }
        const char *labels[4] = {"U min", "V min", "U max", "V max"};
        const char *ids[4] = {"uv_u0", "uv_v0", "uv_u1", "uv_v1"};
        bool moved = false;
        for (int i = 0; i < 4; ++i) {
            moved |= UI::Authoring::floatRow(ids[i], labels[i], &uv[i], 0.005f, 0.0f, 1.0f, "%.4f");
        }
        if (moved) {
            d["uv"] = {uv[0], uv[1], uv[2], uv[3]};
            changed = true;
        }
    }
    changed |= rows.color(d, "icon_tint", "Tint", "tint");
    bool keep = d.value("keep_aspect", true);
    if (UI::Authoring::checkboxRow("icon_keep_aspect", "Keep aspect", &keep)) {
        d["keep_aspect"] = keep;
        changed = true;
    }
    UI::Authoring::endCard();
    return changed;
}

bool drawCounterCard(json &d, const IconAnimRows &rows) {
    bool changed = false;
    if (!UI::Authoring::beginCard("hud_counter", "Icon Counter", {.default_open = true})) {
        return false;
    }
    rows.binding("counter_value", "Value", "value_var");
    rows.binding("counter_max", "Maximum", "max_var");
    changed |= floatField(d, "counter_max_value", "Max value", "max_value", 100.0f, 1.0f, 64.0f,
                          1.0f, nullptr, "Slot count when no maximum variable resolves (1..64)");

    constexpr const char *directions[] = {"right", "left", "up", "down"};
    const std::string current = d.value("direction", std::string("right"));
    int direction = 0;
    for (int i = 0; i < 4; ++i) {
        if (current == directions[i]) {
            direction = i;
        }
    }
    if (UI::Authoring::comboRow("counter_direction", "Direction", &direction, directions, 4)) {
        d["direction"] = directions[direction];
        changed = true;
    }
    int wrap = d.value("wrap", 0);
    if (UI::Authoring::intRow("counter_wrap", "Wrap after", &wrap, 0, 64,
                              UI::Authoring::FieldMeta{"Slots per row/column (0 = never)"})) {
        d["wrap"] = wrap;
        changed = true;
    }
    changed |= floatField(d, "counter_spacing", "Spacing", "spacing", 4.0f, 0.0f, 256.0f, 0.5f,
                          "px");
    bool custom = d.contains("slot_size");
    if (UI::Authoring::checkboxRow("counter_custom_slot", "Custom slot size", &custom,
                                   UI::Authoring::FieldMeta{"Off: slots are the widget's shorter side"})) {
        if (custom) {
            float side = 24.0f;
            if (d.contains("size") && d["size"].is_array() && d["size"].size() == 2) {
                side = (std::min)(d["size"][0].get<float>(), d["size"][1].get<float>());
            }
            d["slot_size"] = {side, side};
        } else {
            d.erase("slot_size");
        }
        changed = true;
    }
    if (custom && d["slot_size"].is_array() && d["slot_size"].size() == 2) {
        float slot[2] = {d["slot_size"][0].get<float>(), d["slot_size"][1].get<float>()};
        bool moved = UI::Authoring::floatRow("counter_slot_w", "Slot width", &slot[0], 0.5f, 1.0f,
                                             1024.0f, "%.1f", UI::Authoring::FieldMeta{nullptr, "px"});
        moved |= UI::Authoring::floatRow("counter_slot_h", "Slot height", &slot[1], 0.5f, 1.0f,
                                         1024.0f, "%.1f", UI::Authoring::FieldMeta{nullptr, "px"});
        if (moved) {
            d["slot_size"] = {slot[0], slot[1]};
            changed = true;
        }
    }
    changed |= rows.color(d, "counter_empty_tint", "Empty tint", "empty_tint");
    changed |= imagePathRow(d, "empty_icon_path", "Empty image", "empty_icon");
    if (d.contains("cell")) {
        bool own = d.contains("empty_cell");
        if (UI::Authoring::checkboxRow("counter_own_empty_cell", "Separate empty cell", &own)) {
            if (own) {
                d["empty_cell"] = d["cell"];
            } else {
                d.erase("empty_cell");
            }
            changed = true;
        }
        if (own) {
            changed |= intPairField(d, "empty_cell_col", "empty_cell_row", "Empty cell column",
                                    "Empty cell row", "empty_cell", 0, 0, 0, 255);
        }
    }
    UI::Authoring::endCard();
    return changed;
}

bool drawAnimationCard(json &d, const std::string &type, const IconAnimRows &rows,
                       std::string &preview_kind) {
    bool changed = false;
    if (!UI::Authoring::beginCard("hud_anim", "Animation", {.default_open = false})) {
        return false;
    }
    json anim = d.value("anim", json::object());
    if (!anim.is_object()) {
        anim = json::object();
    }
    if (type != "progress_bar" && type != "icon_counter") {
        rows.binding("anim_value", "Animated value", "value_var");
    }

    // on_change
    {
        bool enabled = anim.contains("on_change");
        if (UI::Authoring::checkboxRow("anim_on_change", "On value change", &enabled,
                                       UI::Authoring::FieldMeta{"Pulse or flash whenever the bound value changes"})) {
            if (enabled) {
                anim["on_change"] = {{"kind", "pulse"}, {"scale", 1.25}, {"duration_s", 0.3}};
            } else {
                anim.erase("on_change");
            }
            changed = true;
        }
        if (enabled) {
            json &block = anim["on_change"];
            constexpr const char *kinds[] = {"pulse", "flash"};
            int kind = block.value("kind", std::string("pulse")) == "flash" ? 1 : 0;
            if (UI::Authoring::comboRow("anim_change_kind", "Style", &kind, kinds, 2)) {
                block["kind"] = kinds[kind];
                block["scale"] = kind == 1 ? 1.0 : 1.25;
                changed = true;
            }
            changed |= floatField(block, "anim_change_scale", "Peak scale", "scale", 1.25f, 0.1f,
                                  4.0f, 0.01f, "x");
            changed |= optionalColor(block, rows, "anim_change_tint", {255, 255, 255, 255});
            changed |= floatField(block, "anim_change_dur", "Duration", "duration_s", 0.3f, 0.05f,
                                  10.0f, 0.01f, "s");
        }
    }
    // below
    {
        bool enabled = anim.contains("below");
        if (UI::Authoring::checkboxRow("anim_below", "Blink below threshold", &enabled,
                                       UI::Authoring::FieldMeta{"Blinks while the bound value is under the threshold"})) {
            if (enabled) {
                anim["below"] = {{"kind", "blink"}, {"threshold", 3.0}, {"rate_hz", 2.0},
                                 {"color", {255, 64, 64, 255}}};
            } else {
                anim.erase("below");
            }
            changed = true;
        }
        if (enabled) {
            json &block = anim["below"];
            constexpr const char *modes[] = {"Absolute value", "Ratio of max"};
            const bool ratio = block.contains("threshold_ratio");
            int mode = ratio ? 1 : 0;
            if (UI::Authoring::comboRow("anim_below_mode", "Threshold", &mode, modes, 2)) {
                const double current = block.value(ratio ? "threshold_ratio" : "threshold", 0.0);
                block.erase("threshold");
                block.erase("threshold_ratio");
                block[mode == 1 ? "threshold_ratio" : "threshold"] =
                    mode == 1 ? std::clamp(current, 0.0, 1.0) : current;
                changed = true;
            }
            if (mode == 1) {
                changed |= floatField(block, "anim_below_ratio", "Ratio", "threshold_ratio", 0.25f,
                                      0.0f, 1.0f, 0.01f);
            } else {
                changed |= floatField(block, "anim_below_abs", "Value", "threshold", 3.0f, -1e9f,
                                      1e9f, 0.1f);
            }
            changed |= floatField(block, "anim_below_rate", "Rate", "rate_hz", 2.0f, 0.1f, 20.0f,
                                  0.1f, "Hz");
            changed |= optionalColor(block, rows, "anim_below_tint", {255, 64, 64, 255});
        }
    }
    changed |= transitionBlock(anim, rows, "enter", "Enter animation");
    changed |= transitionBlock(anim, rows, "exit", "Exit animation");

    if (changed) {
        if (anim.empty()) {
            d.erase("anim");
        } else {
            d["anim"] = anim;
        }
    }

    ImGui::TextDisabled("Preview animation (selected widget, editor only)");
    constexpr const char *kinds[] = {"pulse", "flash", "blink", "enter", "exit"};
    for (int i = 0; i < 5; ++i) {
        if (i > 0) {
            ImGui::SameLine();
        }
        if (ImGui::Button(kinds[i])) {
            preview_kind = kinds[i];
        }
    }
    UI::Authoring::endCard();
    return changed;
}

} // namespace HudCanvasEditorUI
