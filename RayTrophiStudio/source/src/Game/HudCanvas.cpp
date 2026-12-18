#include "Game/HudCanvas.h"
#include "Game/HudMenuDefaults.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameDesign.h"
#include "Game/GameEvents.h"
#include "Game/GameFlow.h"
#include "Game/GameRuntime.h"
#include "Game/HudDeviceInsets.h"
#include "Game/HudImages.h"
#include "HudWidgetParsing.h"
#include "imgui.h"
#include <SDL.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace Game {
namespace {

constexpr size_t kMaxHudWidgets = 128;
constexpr size_t kMaxActiveToasts = 8;

bool isMenuPage(std::string_view page) {
  return page == "main" || page == "pause" || page == "settings" ||
         page == "lost";
}

bool isMenuAction(std::string_view action) {
  return action == "start" || action == "resume" || action == "pause" ||
         action == "continue" || action == "settings" || action == "back" ||
         action == "toggle_hud" || action == "restart" || action == "stop" ||
         action == "respawn_checkpoint" || action == "select_game" ||
         action == "open_display" || action == "open_atmosphere" ||
         action == "quit";
}

bool isValidWidgetType(std::string_view t) {
  return t == "text" || t == "panel" || t == "progress_bar" ||
         t == "interaction_prompt" || t == "crosshair" || t == "toast" ||
         t == "button" || t == "icon" || t == "icon_counter";
}

bool isIconType(std::string_view t) {
  return t == "icon" || t == "icon_counter";
}

bool isValidAnchor(std::string_view a) {
  return a == "top_left" || a == "top_center" || a == "top_right" ||
         a == "middle_left" || a == "center" || a == "middle_center" ||
         a == "middle_right" || a == "bottom_left" || a == "bottom_center" ||
         a == "bottom_right";
}

} // namespace

void hudAnchorNormalized(std::string_view anchor, float &ax, float &ay) {
  ax = 0.0f;
  ay = 0.0f;
  if (anchor == "top_center" || anchor == "center" ||
      anchor == "middle_center" || anchor == "bottom_center") {
    ax = 0.5f;
  } else if (anchor == "top_right" || anchor == "middle_right" ||
             anchor == "bottom_right") {
    ax = 1.0f;
  }
  if (anchor == "middle_left" || anchor == "center" ||
      anchor == "middle_center" || anchor == "middle_right") {
    ay = 0.5f;
  } else if (anchor == "bottom_left" || anchor == "bottom_center" ||
             anchor == "bottom_right") {
    ay = 1.0f;
  }
}

namespace {

bool parseColor(const nlohmann::json &j, HudColor &out) {
  if (!j.is_array() || (j.size() != 3 && j.size() != 4)) {
    return false;
  }
  double vals[4] = {255.0, 255.0, 255.0, 255.0};
  bool normalized = true;
  for (size_t i = 0; i < j.size(); ++i) {
    if (!j[i].is_number()) {
      return false;
    }
    vals[i] = j[i].get<double>();
    if (!std::isfinite(vals[i]) || vals[i] < 0.0) {
      return false;
    }
    if (vals[i] > 1.0) {
      normalized = false;
    }
  }
  const double scale = normalized ? 255.0 : 1.0;
  out.r = static_cast<std::uint8_t>(
      std::clamp(std::lround(vals[0] * scale), 0L, 255L));
  out.g = static_cast<std::uint8_t>(
      std::clamp(std::lround(vals[1] * scale), 0L, 255L));
  out.b = static_cast<std::uint8_t>(
      std::clamp(std::lround(vals[2] * scale), 0L, 255L));
  out.a = j.size() == 4 ? static_cast<std::uint8_t>(std::clamp(
                              std::lround(vals[3] * scale), 0L, 255L))
                        : 255;
  return true;
}

nlohmann::json colorToJson(const HudColor &c) {
  nlohmann::json arr = nlohmann::json::array();
  arr.push_back(c.r);
  arr.push_back(c.g);
  arr.push_back(c.b);
  arr.push_back(c.a);
  return arr;
}

ImU32 toImU32(const HudColor &c, float alpha_mul = 1.0f) {
  const int a =
      std::clamp(static_cast<int>(std::lround(c.a * alpha_mul)), 0, 255);
  return IM_COL32(c.r, c.g, c.b, a);
}

// Scales emitted draw-list vertices around a pivot so scaled HUD text stays
// atlas-cache-friendly (avoids ImGui 1.92 dynamic font atlas rebuilds and
// synchronous vkQueueWaitIdle stalls).
void scaleDrawListVertices(ImDrawList *dl, int vtx_begin, ImVec2 pivot,
                           float scale) {
  if (!dl || std::fabs(scale - 1.0f) <= 0.001f) {
    return;
  }
  const int vtx_end = dl->VtxBuffer.Size;
  for (int i = vtx_begin; i < vtx_end; ++i) {
    ImVec2 &p = dl->VtxBuffer[i].pos;
    p.x = pivot.x + (p.x - pivot.x) * scale;
    p.y = pivot.y + (p.y - pivot.y) * scale;
  }
}

void drawScaledText(ImDrawList *dl, ImFont *font, ImVec2 pos, ImU32 color,
                    const std::string &text, float scale,
                    float wrap_width = 0.0f) {
  if (!dl || text.empty()) {
    return;
  }
  const float base_size = ImGui::GetFontSize();
  const int vtx_begin = dl->VtxBuffer.Size;
  dl->AddText(font, base_size, pos, color, text.c_str(),
              text.c_str() + text.size(), wrap_width);
  scaleDrawListVertices(dl, vtx_begin, pos, scale);
}

// Bindings: "entity:<id>.<field>" reads the entity component registry
// (resources, health); "scope:name" reads the blackboard; a bare name tries
// scene then persistent. The HUD knows no game's vocabulary: an ammo counter is
// entity:player.ammo because the design said so.
std::optional<BlackboardValue> lookupVar(std::string_view ref) {
  if (ref.rfind("entity:", 0) == 0) {
    const std::string_view path = ref.substr(7);
    const std::size_t dot = path.find('.');
    if (dot == std::string_view::npos) {
      return std::nullopt;
    }
    if (const auto value =
            components().readValue(path.substr(0, dot), path.substr(dot + 1))) {
      return BlackboardValue(*value);
    }
    return std::nullopt;
  }
  const size_t split = ref.rfind(':');
  if (split != std::string_view::npos) {
    return blackboard().get(ref.substr(0, split), ref.substr(split + 1));
  }
  auto val = blackboard().get("scene", ref);
  if (!val) {
    val = blackboard().get("persistent", ref);
  }
  return val;
}

// False when the widget has no binding or the binding does not resolve to a
// number: callers must not treat that as a measured zero (animations would fire
// on a missing variable).
bool readBoundValue(const HudWidget &w, double &value) {
  if (w.value_var.empty()) {
    return false;
  }
  const auto found = lookupVar(w.value_var);
  return found && Blackboard::asDouble(*found, value);
}

double resolveMaxValue(const HudWidget &w) {
  double maximum = w.max_value;
  if (!w.max_var.empty()) {
    if (const auto value = lookupVar(w.max_var)) {
      double parsed = 0.0;
      if (Blackboard::asDouble(*value, parsed) && parsed > 1e-6) {
        maximum = parsed;
      }
    }
  }
  return maximum;
}

float progressFraction(const HudWidget &w) {
  double current = 0.0;
  (void)readBoundValue(w, current);
  return static_cast<float>(
      std::clamp(current / (std::max)(resolveMaxValue(w), 1e-6), 0.0, 1.0));
}

int counterSlots(const HudWidget &w) {
  return std::clamp(static_cast<int>(std::ceil(resolveMaxValue(w) - 1e-6)), 0,
                    kHudMaxCounterSlots);
}

int counterFilled(const HudWidget &w, int slots) {
  double current = 0.0;
  (void)readBoundValue(w, current);
  return std::clamp(static_cast<int>(std::floor(current + 1e-4)), 0, slots);
}

void resolveText(const HudWidget &w, std::string &output) {
  if (w.type == "interaction_prompt" && w.text.empty()) {
    output = "[E] Interact";
  } else {
    output.clear();
    output.reserve(w.text.size() + 16);
    size_t pos = 0;
    while (pos < w.text.size()) {
      const size_t open = w.text.find('{', pos);
      if (open == std::string::npos) {
        output.append(w.text, pos, std::string::npos);
        break;
      }
      output.append(w.text, pos, open - pos);
      const size_t close = w.text.find('}', open + 1);
      if (close == std::string::npos) {
        output.append(w.text, open, std::string::npos);
        break;
      }
      const std::string_view token(w.text.data() + open + 1, close - open - 1);
      if (const auto value = lookupVar(token)) {
        output += Blackboard::asString(*value);
      } else {
        output.push_back('{');
        output.append(token);
        output.push_back('}');
      }
      pos = close + 1;
    }
  }
}

struct MessagePose {
  float opacity;
  float slide;
  float scale;
};

MessagePose messagePose(const HudWidget &widget, double elapsed,
                        double duration) {
  const double transition =
      static_cast<double>(widget.fade_in_s) + widget.fade_out_s;
  const double fit = widget.fade_in_s > 0.0f && transition > duration
                         ? duration / transition
                         : 1.0;
  const double enter = widget.fade_in_s * fit;
  const double exit = widget.fade_out_s * fit;
  const float in =
      enter > 0.0 ? static_cast<float>(std::clamp(elapsed / enter, 0.0, 1.0))
                  : 1.0f;
  const float out = exit > 0.0 ? static_cast<float>(std::clamp(
                                     (duration - elapsed) / exit, 0.0, 1.0))
                               : 1.0f;
  const float lead = (1.0f - in) * (1.0f - in);
  return {in * out, widget.slide_y * (lead - (1.0f - out)),
          1.0f + (widget.entry_scale - 1.0f) * lead};
}

} // namespace

bool parseHudColor(const nlohmann::json &j, HudColor &out) {
  return parseColor(j, out);
}
nlohmann::json hudColorToJson(const HudColor &c) { return colorToJson(c); }

void drawHudText(ImDrawList &draw, const ImVec2 &origin, const ImVec2 &bounds,
                 std::uint32_t color, const std::string &text, float font_scale,
                 std::string_view alignment, bool wrap) {
  ImFont *font = ImGui::GetFont();
  const float available = (std::max)(0.0f, bounds.x - origin.x);
  if (available <= 0.0f || text.empty() || font_scale <= 0.0f) {
    return;
  }
  const float wrap_width = wrap ? available / font_scale : 0.0f;
  ImVec2 pos = origin;
  if (alignment != "left") {
    const float width = font->CalcTextSizeA(ImGui::GetFontSize(), FLT_MAX,
                                            wrap_width, text.c_str())
                            .x *
                        font_scale;
    const float space = (std::max)(0.0f, available - width);
    pos.x += alignment == "center" ? space * 0.5f : space;
  }
  drawScaledText(&draw, font, pos, color, text, font_scale, wrap_width);
}

void drawHudCrosshair(ImDrawList &draw, const ImVec2 &center, float width,
                      float height, std::uint32_t color, std::string_view style,
                      float scale) {
  const float arm = (std::min)(width, height) * 0.4f;
  const float thickness = 2.0f * scale;
  const ImU32 col = static_cast<ImU32>(color);
  if (style == "gap") {
    const float gap = (std::min)(width, height) * 0.13f;
    const ImU32 outline =
        IM_COL32(0, 0, 0, static_cast<int>((col >> IM_COL32_A_SHIFT) * 0.75f));
    const auto line = [&](ImVec2 a, ImVec2 b) {
      draw.AddLine(a, b, outline, thickness + 2.0f * scale);
      draw.AddLine(a, b, col, thickness);
    };
    line({center.x - arm, center.y}, {center.x - gap, center.y});
    line({center.x + gap, center.y}, {center.x + arm, center.y});
    line({center.x, center.y - arm}, {center.x, center.y - gap});
    line({center.x, center.y + gap}, {center.x, center.y + arm});
  } else if (style == "hit") {
    const float diagonal = arm * 0.72f;
    draw.AddLine({center.x - diagonal, center.y - diagonal},
                 {center.x - diagonal * 0.18f, center.y - diagonal * 0.18f},
                 col, thickness);
    draw.AddLine({center.x + diagonal * 0.18f, center.y + diagonal * 0.18f},
                 {center.x + diagonal, center.y + diagonal}, col, thickness);
    draw.AddLine({center.x + diagonal, center.y - diagonal},
                 {center.x + diagonal * 0.18f, center.y - diagonal * 0.18f},
                 col, thickness);
    draw.AddLine({center.x - diagonal * 0.18f, center.y + diagonal * 0.18f},
                 {center.x - diagonal, center.y + diagonal}, col, thickness);
  } else {
    draw.AddLine({center.x - arm, center.y}, {center.x + arm, center.y}, col,
                 thickness);
    draw.AddLine({center.x, center.y - arm}, {center.x, center.y + arm}, col,
                 thickness);
  }
}

namespace {

// Places text inside [p0,p1] minus padding, honoring horizontal and vertical
// alignment.
void drawBoxText(ImDrawList &draw, const ImVec2 &p0, const ImVec2 &p1,
                 float pad_x, float pad_y, ImU32 color, const std::string &text,
                 float font_scale, std::string_view align,
                 std::string_view valign, bool wrap) {
  if (text.empty() || font_scale <= 0.0f) {
    return;
  }
  const float left = p0.x + pad_x;
  const float right = p1.x - pad_x;
  if (right <= left) {
    return;
  }
  float top = p0.y + pad_y;
  if (valign != "top") {
    ImFont *font = ImGui::GetFont();
    const float wrap_width = wrap ? (right - left) / font_scale : 0.0f;
    const float text_h = font->CalcTextSizeA(ImGui::GetFontSize(), FLT_MAX,
                                             wrap_width, text.c_str())
                             .y *
                         font_scale;
    const float space = (p1.y - pad_y) - top - text_h;
    top += valign == "bottom" ? space : space * 0.5f;
  }
  drawHudText(draw, {left, top}, {right, p1.y}, color, text, font_scale, align,
              wrap);
}

// Draws one image (or atlas cell / uv sub-rect) into [a,b]. A missing file
// draws nothing; hud.status reports it under missing_images.
void drawIconImage(ImDrawList &draw, const std::string &path,
                   const HudWidget &w, bool empty_slot, const ImVec2 &a,
                   const ImVec2 &b, ImU32 color) {
  if (path.empty()) {
    return;
  }
  ImTextureRef ref;
  int image_w = 0;
  int image_h = 0;
  if (!hudImageAcquire(path, ref, image_w, image_h)) {
    return;
  }
  float u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;
  const bool own_cell = empty_slot && w.has_empty_cell;
  if (own_cell || w.has_cell) {
    const auto &c = own_cell ? w.empty_cell : w.cell;
    u0 = static_cast<float>(c[0]) / static_cast<float>(w.grid[0]);
    v0 = static_cast<float>(c[1]) / static_cast<float>(w.grid[1]);
    u1 = static_cast<float>(c[0] + 1) / static_cast<float>(w.grid[0]);
    v1 = static_cast<float>(c[1] + 1) / static_cast<float>(w.grid[1]);
  } else if (w.has_uv) {
    u0 = w.uv[0];
    v0 = w.uv[1];
    u1 = w.uv[2];
    v1 = w.uv[3];
  }
  ImVec2 lo = a;
  ImVec2 hi = b;
  if (w.keep_aspect) {
    const float src_w = (u1 - u0) * static_cast<float>(image_w);
    const float src_h = (v1 - v0) * static_cast<float>(image_h);
    const float box_w = b.x - a.x;
    const float box_h = b.y - a.y;
    if (src_w > 0.0f && src_h > 0.0f && box_w > 0.0f && box_h > 0.0f) {
      const float fit = (std::min)(box_w / src_w, box_h / src_h);
      const float draw_w = src_w * fit;
      const float draw_h = src_h * fit;
      lo = {a.x + (box_w - draw_w) * 0.5f, a.y + (box_h - draw_h) * 0.5f};
      hi = {lo.x + draw_w, lo.y + draw_h};
    }
  }
  draw.AddImage(ref, lo, hi, ImVec2(u0, v0), ImVec2(u1, v1), color);
}

// icon_counter: `slots` icons laid out along `direction`, the first `filled`
// drawn with the tint and the rest with the empty tint / empty icon.
void drawIconCounter(ImDrawList &draw, const HudWidget &w, const ImVec2 &p0,
                     const ImVec2 &p1, const HudWidgetDraw &o, ImU32 filled_col,
                     ImU32 empty_col) {
  const float base = (std::min)(p1.x - p0.x, p1.y - p0.y);
  const float slot_w = w.slot_w > 0.0f ? w.slot_w * o.scale : base;
  const float slot_h = w.slot_h > 0.0f ? w.slot_h * o.scale : base;
  const float gap = w.spacing * o.scale;
  const std::string &empty_path = w.empty_icon.empty() ? w.icon : w.empty_icon;
  for (int i = 0; i < o.slots; ++i) {
    const int along = w.wrap > 0 ? i % w.wrap : i;
    const int across = w.wrap > 0 ? i / w.wrap : 0;
    float x = 0.0f;
    float y = 0.0f;
    if (w.direction == "right") {
      x = p0.x + along * (slot_w + gap);
      y = p0.y + across * (slot_h + gap);
    } else if (w.direction == "left") {
      x = p1.x - slot_w - along * (slot_w + gap);
      y = p0.y + across * (slot_h + gap);
    } else if (w.direction == "down") {
      x = p0.x + across * (slot_w + gap);
      y = p0.y + along * (slot_h + gap);
    } else {
      x = p0.x + across * (slot_w + gap);
      y = p1.y - slot_h - along * (slot_h + gap);
    }
    const bool is_filled = i < o.filled;
    drawIconImage(draw, is_filled ? w.icon : empty_path, w, !is_filled, {x, y},
                  {x + slot_w, y + slot_h}, is_filled ? filled_col : empty_col);
  }
}

} // namespace

void drawHudWidget(ImDrawList &draw, const HudWidget &w, const ImVec2 &p0,
                   const ImVec2 &p1, const HudWidgetDraw &o) {
  const float scale = o.scale;
  const float radius = w.radius * scale;
  const float border = w.border_width * scale;
  const auto col = [&](const HudColor &c) {
    HudColor mixed = c;
    if (o.flash_mix > 0.0f) {
      const float k = std::clamp(o.flash_mix, 0.0f, 1.0f);
      mixed.r = static_cast<std::uint8_t>(c.r + (o.flash.r - c.r) * k);
      mixed.g = static_cast<std::uint8_t>(c.g + (o.flash.g - c.g) * k);
      mixed.b = static_cast<std::uint8_t>(c.b + (o.flash.b - c.b) * k);
    }
    return toImU32(mixed, o.opacity);
  };
  if (w.type == "crosshair") {
    const ImVec2 c((p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f);
    drawHudCrosshair(draw, c, p1.x - p0.x, p1.y - p0.y, col(w.color),
                     w.crosshair_style, scale);
    return;
  }
  const HudColor &fill =
      (w.type == "button" && o.highlighted) ? w.fill_color : w.bg_color;
  if (w.fill != "solid" && (fill.a > 0 || w.fill_end.a > 0)) {
    // Gradients are square-cornered (ImGui has no rounded multi-colour rect).
    const ImU32 a = col(fill);
    const ImU32 b = col(w.fill_end);
    if (w.fill == "fade_right") {
      draw.AddRectFilledMultiColor(p0, p1, a, b, b, a);
    } else if (w.fill == "fade_left") {
      draw.AddRectFilledMultiColor(p0, p1, b, a, a, b);
    } else if (w.fill == "fade_down") {
      draw.AddRectFilledMultiColor(p0, p1, a, a, b, b);
    } else if (w.fill == "vignette") {
      drawHudVignette(draw, p0, p1, a, b);
    } else {
      draw.AddRectFilledMultiColor(p0, p1, b, b, a, a);
    }
  } else if (fill.a > 0) {
    draw.AddRectFilled(p0, p1, col(fill), radius);
  }
  if (!w.accent_side.empty() && w.accent_color.a > 0) {
    const float t = (std::max)(1.0f, w.accent_width * scale);
    ImVec2 a0 = p0;
    ImVec2 a1 = p1;
    if (w.accent_side == "left") {
      a1.x = p0.x + t;
    } else if (w.accent_side == "right") {
      a0.x = p1.x - t;
    } else if (w.accent_side == "top") {
      a1.y = p0.y + t;
    } else {
      a0.y = p1.y - t;
    }
    draw.AddRectFilled(a0, a1, col(w.accent_color));
  }
  if (w.type == "progress_bar" && o.fraction > 0.001f && w.fill_color.a > 0) {
    draw.AddRectFilled(p0, ImVec2(p0.x + (p1.x - p0.x) * o.fraction, p1.y),
                       col(resolveProgressBarFill(w, o.fraction)), radius);
  }
  if (w.type == "icon") {
    drawIconImage(draw, w.icon, w, false, p0, p1, col(w.tint));
  } else if (w.type == "icon_counter") {
    drawIconCounter(draw, w, p0, p1, o, col(w.tint), col(w.empty_tint));
  }
  if (w.border_color.a > 0 && border > 0.0f) {
    draw.AddRect(p0, p1, col(w.border_color), radius, 0,
                 (w.type == "button" && o.highlighted) ? border * 2.0f
                                                       : border);
  }
  if (w.type != "panel" && o.text) {
    const float pad_x = w.padding_x * scale;
    const float pad_y = w.padding_y * scale;
    const float font = w.font_scale * scale;
    if (w.text_effect != "none" && w.text_effect_color.a > 0) {
      // The text's own alpha also fades its shadow (message fade-out stays
      // clean).
      HudColor shade = w.text_effect_color;
      shade.a = static_cast<std::uint8_t>(shade.a * (w.color.a / 255.0f));
      const ImU32 shade_col = col(shade);
      const float d = (std::max)(0.5f, w.text_effect_offset * scale);
      const auto copy = [&](float dx, float dy) {
        drawBoxText(draw, {p0.x + dx, p0.y + dy}, {p1.x + dx, p1.y + dy}, pad_x,
                    pad_y, shade_col, *o.text, font, w.text_align,
                    w.text_valign, w.text_wrap);
      };
      if (w.text_effect == "outline") {
        copy(-d, 0.0f);
        copy(d, 0.0f);
        copy(0.0f, -d);
        copy(0.0f, d);
      } else {
        copy(d, d);
      }
    }
    drawBoxText(draw, p0, p1, pad_x, pad_y, col(w.color), *o.text, font,
                w.text_align, w.text_valign, w.text_wrap);
  }
}

namespace {

bool parseIntPair(const nlohmann::json &j, int lo, int hi,
                  std::array<int, 2> &out) {
  if (!j.is_array() || j.size() != 2) {
    return false;
  }
  for (int i = 0; i < 2; ++i) {
    if (!j[i].is_number_integer()) {
      return false;
    }
    const long long v = j[i].get<long long>();
    if (v < lo || v > hi) {
      return false;
    }
    out[i] = static_cast<int>(v);
  }
  return true;
}

// icon / icon_counter fields. They are accepted on any type (a text widget
// ignores them), so a type switch in the editor never loses authored values.
bool parseIconFields(const nlohmann::json &j, HudWidget &w,
                     std::string &error) {
  constexpr const char *kPathHelp =
      " (project-relative .png/.jpg/.jpeg/.tga/.bmp, no '..')";
  for (const char *key : {"icon", "empty_icon"}) {
    const auto field = j.find(key);
    if (field == j.end()) {
      continue;
    }
    const std::string path =
        field->is_string() ? field->get<std::string>() : "x";
    if (!field->is_string() || (!path.empty() && !hudImagePathValid(path))) {
      error = std::string("invalid_hud_") + key + kPathHelp + ": " + w.id;
      return false;
    }
    (key[0] == 'i' ? w.icon : w.empty_icon) = path;
  }
  if (const auto uv = j.find("uv"); uv != j.end()) {
    bool ok = uv->is_array() && uv->size() == 4;
    for (std::size_t i = 0; ok && i < 4; ++i) {
      ok = (*uv)[i].is_number() && std::isfinite((*uv)[i].get<float>()) &&
           (*uv)[i].get<float>() >= 0.0f && (*uv)[i].get<float>() <= 1.0f;
      if (ok) {
        w.uv[i] = (*uv)[i].get<float>();
      }
    }
    if (!ok || w.uv[0] >= w.uv[2] || w.uv[1] >= w.uv[3]) {
      error =
          "invalid_hud_uv ([u0, v0, u1, v1] in 0..1, u0<u1, v0<v1): " + w.id;
      return false;
    }
    w.has_uv = true;
  }
  if (const auto grid = j.find("grid");
      grid != j.end() && !parseIntPair(*grid, 1, 256, w.grid)) {
    error = "invalid_hud_grid ([cols, rows] integers 1..256): " + w.id;
    return false;
  }
  for (const char *key : {"cell", "empty_cell"}) {
    const auto field = j.find(key);
    if (field == j.end()) {
      continue;
    }
    std::array<int, 2> value{};
    if (!j.contains("grid")) {
      error = std::string("hud_") + key + "_requires_grid: " + w.id;
      return false;
    }
    if (!parseIntPair(*field, 0, 255, value) || value[0] >= w.grid[0] ||
        value[1] >= w.grid[1]) {
      error = std::string("invalid_hud_") + key +
              " ([col, row] inside grid): " + w.id;
      return false;
    }
    if (key[0] == 'c') {
      w.cell = value;
      w.has_cell = true;
    } else {
      w.empty_cell = value;
      w.has_empty_cell = true;
    }
  }
  if (w.has_uv && w.has_cell) {
    error = "hud_uv_and_cell_are_exclusive: " + w.id;
    return false;
  }
  if (j.contains("tint") && !parseColor(j["tint"], w.tint)) {
    error = "invalid_hud_tint: " + w.id;
    return false;
  }
  if (j.contains("empty_tint")) {
    if (!parseColor(j["empty_tint"], w.empty_tint)) {
      error = "invalid_hud_empty_tint: " + w.id;
      return false;
    }
    w.has_empty_tint = true;
  } else if (!w.empty_icon.empty()) {
    w.empty_tint =
        w.tint; // a dedicated empty image is shown as-is unless dimmed
  }
  if (j.contains("keep_aspect")) {
    if (!j["keep_aspect"].is_boolean()) {
      error = "invalid_hud_keep_aspect: " + w.id;
      return false;
    }
    w.keep_aspect = j["keep_aspect"].get<bool>();
  }
  if (j.contains("spacing")) {
    if (!j["spacing"].is_number() ||
        !std::isfinite(j["spacing"].get<float>()) ||
        j["spacing"].get<float>() < 0.0f ||
        j["spacing"].get<float>() > 256.0f) {
      error = "invalid_hud_spacing (0..256): " + w.id;
      return false;
    }
    w.spacing = j["spacing"].get<float>();
  }
  if (const auto dir = j.find("direction"); dir != j.end()) {
    const std::string &d = dir->get_ref<const std::string &>();
    if (d != "right" && d != "left" && d != "up" && d != "down") {
      error = "invalid_hud_direction (right|left|up|down): " + w.id;
      return false;
    }
    w.direction = d;
  }
  if (j.contains("wrap")) {
    if (!j["wrap"].is_number_integer() || j["wrap"].get<long long>() < 0 ||
        j["wrap"].get<long long>() > kHudMaxCounterSlots) {
      error = "invalid_hud_wrap (0.." + std::to_string(kHudMaxCounterSlots) +
              "): " + w.id;
      return false;
    }
    w.wrap = j["wrap"].get<int>();
  }
  if (const auto slot = j.find("slot_size"); slot != j.end()) {
    if (!slot->is_array() || slot->size() != 2 || !(*slot)[0].is_number() ||
        !(*slot)[1].is_number()) {
      error = "invalid_hud_slot_size ([w, h] px, 1..1024): " + w.id;
      return false;
    }
    const float sw = (*slot)[0].get<float>();
    const float sh = (*slot)[1].get<float>();
    if (!std::isfinite(sw) || !std::isfinite(sh) || sw < 1.0f || sh < 1.0f ||
        sw > 1024.0f || sh > 1024.0f) {
      error = "invalid_hud_slot_size ([w, h] px, 1..1024): " + w.id;
      return false;
    }
    w.slot_w = sw;
    w.slot_h = sh;
  }
  return true;
}

} // namespace

bool HudCanvas::parseWidget(const nlohmann::json &j, HudWidget &out,
                            std::string &error) {
  if (!j.is_object()) {
    error = "hud_widget_must_be_object";
    return false;
  }
  if (!j.contains("id") || !j["id"].is_string() ||
      j["id"].get<std::string>().empty()) {
    error = "hud_widget_requires_id";
    return false;
  }
  HudWidget w;
  w.id = j["id"].get<std::string>();
  for (const char *key :
       {"type", "anchor", "visible_expr", "menu_page", "crosshair_style",
        "parent", "text_valign", "icon", "empty_icon", "direction"}) {
    const auto field = j.find(key);
    if (field != j.end() && !field->is_string()) {
      error = std::string("invalid_hud_") + key + ": " + w.id;
      return false;
    }
  }
  if (j.contains("visible") && !j["visible"].is_boolean()) {
    error = "invalid_hud_visible: " + w.id;
    return false;
  }
  w.type = j.value("type", std::string("text"));
  if (!isValidWidgetType(w.type)) {
    error = "invalid_hud_widget_type: " + w.type;
    return false;
  }
  w.visible = j.value("visible", true);
  w.crosshair_style = j.value("crosshair_style", std::string("classic"));
  if (w.crosshair_style != "classic" && w.crosshair_style != "gap" &&
      w.crosshair_style != "hit") {
    error = "invalid_hud_crosshair_style: " + w.id;
    return false;
  }
  w.visible_expr = j.value("visible_expr", std::string());
  w.parent = j.value("parent", std::string());
  if (w.parent == w.id) {
    error = "hud_parent_cycle_or_too_deep: " + w.id;
    return false;
  }
  // A text label is transparent unless it asks for a box: backdrops are panels
  // (or an explicit bg_color), so stacked labels never paint dark boxes over
  // their panel.
  if (w.type == "text" || isIconType(w.type)) {
    w.bg_color.a = 0;
    w.border_color.a = 0;
  }
  if (w.type == "text") {
    w.text_effect = "shadow"; // floating text stays readable on any background
  }
  bool fill_end_set = false;
  if (const auto style = j.find("style"); style != j.end()) {
    if (!style->is_object()) {
      error = "invalid_hud_style: " + w.id;
      return false;
    }
    for (auto field = style->begin(); field != style->end(); ++field) {
      const std::string &key = field.key();
      float *target = key == "radius"         ? &w.radius
                      : key == "border_width" ? &w.border_width
                                              : nullptr;
      if (key == "fill") {
        const std::string mode =
            field->is_string() ? field->get<std::string>() : "";
        if (mode != "solid" && mode != "fade_right" && mode != "fade_left" &&
            mode != "fade_up" && mode != "fade_down" && mode != "vignette") {
          error = "invalid_hud_style_fill: " + w.id;
          return false;
        }
        w.fill = mode;
      } else if (key == "fill_end") {
        if (!parseColor(field.value(), w.fill_end)) {
          error = "invalid_hud_style_fill_end: " + w.id;
          return false;
        }
        fill_end_set = true;
      } else if (key == "accent") {
        const auto &accent = field.value();
        const std::string side = accent.is_object() &&
                                         accent.contains("side") &&
                                         accent["side"].is_string()
                                     ? accent["side"].get<std::string>()
                                     : "";
        if (side != "left" && side != "right" && side != "top" &&
            side != "bottom") {
          error = "invalid_hud_style_accent_side: " + w.id;
          return false;
        }
        for (auto k = accent.begin(); k != accent.end(); ++k) {
          if (k.key() != "side" && k.key() != "width" && k.key() != "color") {
            error = "unknown_hud_style_accent_field: " + w.id + "." + k.key();
            return false;
          }
        }
        w.accent_side = side;
        if (const auto width = accent.find("width"); width != accent.end()) {
          if (!width->is_number() || !std::isfinite(width->get<float>()) ||
              width->get<float>() <= 0.0f || width->get<float>() > 64.0f) {
            error = "invalid_hud_style_accent_width: " + w.id;
            return false;
          }
          w.accent_width = width->get<float>();
        }
        if (accent.contains("color") &&
            !parseColor(accent["color"], w.accent_color)) {
          error = "invalid_hud_style_accent_color: " + w.id;
          return false;
        }
      } else if (key == "text_effect") {
        const auto &effect = field.value();
        const std::string mode = effect.is_object() &&
                                         effect.contains("mode") &&
                                         effect["mode"].is_string()
                                     ? effect["mode"].get<std::string>()
                                     : "";
        if (mode != "none" && mode != "shadow" && mode != "outline") {
          error = "invalid_hud_style_text_effect_mode: " + w.id;
          return false;
        }
        for (auto k = effect.begin(); k != effect.end(); ++k) {
          if (k.key() != "mode" && k.key() != "color" && k.key() != "offset") {
            error =
                "unknown_hud_style_text_effect_field: " + w.id + "." + k.key();
            return false;
          }
        }
        w.text_effect = mode;
        if (effect.contains("color") &&
            !parseColor(effect["color"], w.text_effect_color)) {
          error = "invalid_hud_style_text_effect_color: " + w.id;
          return false;
        }
        if (const auto offset = effect.find("offset"); offset != effect.end()) {
          if (!offset->is_number() || !std::isfinite(offset->get<float>()) ||
              offset->get<float>() <= 0.0f || offset->get<float>() > 16.0f) {
            error = "invalid_hud_style_text_effect_offset: " + w.id;
            return false;
          }
          w.text_effect_offset = offset->get<float>();
        }
      } else if (key == "padding") {
        const auto &pad = field.value();
        if (!pad.is_array() || pad.size() != 2 || !pad[0].is_number() ||
            !pad[1].is_number() || pad[0].get<float>() < 0.0f ||
            pad[1].get<float>() < 0.0f || pad[0].get<float>() > 256.0f ||
            pad[1].get<float>() > 256.0f) {
          error = "invalid_hud_style_padding: " + w.id;
          return false;
        }
        w.padding_x = pad[0].get<float>();
        w.padding_y = pad[1].get<float>();
      } else if (target) {
        if (!field->is_number() || !std::isfinite(field->get<float>()) ||
            field->get<float>() < 0.0f || field->get<float>() > 128.0f) {
          error = "invalid_hud_style_" + key + ": " + w.id;
          return false;
        }
        *target = field->get<float>();
      } else {
        error = "unknown_hud_style_field: " + w.id + "." + key;
        return false;
      }
    }
  }
  if (!fill_end_set) { // a fade ends in the backdrop's own colour, fully
                       // transparent
    w.fill_end = w.bg_color;
    w.fill_end.a = 0;
  }
  w.text_valign = j.value("text_valign", std::string("middle"));
  if (w.text_valign != "top" && w.text_valign != "middle" &&
      w.text_valign != "bottom") {
    error = "invalid_hud_text_valign: " + w.id;
    return false;
  }
  w.menu_page = j.value("menu_page", std::string());
  if (!w.menu_page.empty() && !isMenuPage(w.menu_page)) {
    error = "invalid_hud_menu_page: " + w.id;
    return false;
  }
  if (j.contains("safe_area") && !j["safe_area"].is_boolean()) {
    error = "invalid_hud_safe_area: " + w.id;
    return false;
  }
  if (j.contains("fullscreen")) {
    if (!j["fullscreen"].is_boolean()) {
      error = "invalid_hud_fullscreen: " + w.id;
      return false;
    }
    w.fullscreen = j["fullscreen"].get<bool>();
  }
  w.safe_area = j.value("safe_area", false);
  w.anchor = j.value("anchor", std::string("top_left"));
  if (!isValidAnchor(w.anchor)) {
    error = "invalid_hud_anchor: " + w.anchor;
    return false;
  }
  applyHudAnchorOffsetDefaults(w);
  if (j.contains("offset")) {
    const auto &o = j["offset"];
    if (!o.is_array() || o.size() != 2 || !o[0].is_number() ||
        !o[1].is_number()) {
      error = "invalid_hud_offset: " + w.id;
      return false;
    }
    w.offset_x = o[0].get<float>();
    w.offset_y = o[1].get<float>();
    if (!std::isfinite(w.offset_x) || !std::isfinite(w.offset_y)) {
      error = "invalid_hud_offset: " + w.id;
      return false;
    }
  }
  if (j.contains("size")) {
    const auto &s = j["size"];
    if (!s.is_array() || s.size() != 2 || !s[0].is_number() ||
        !s[1].is_number() || s[0].get<float>() <= 0.0f ||
        s[1].get<float>() <= 0.0f) {
      error = "invalid_hud_size: " + w.id;
      return false;
    }
    w.width = s[0].get<float>();
    w.height = s[1].get<float>();
    if (!std::isfinite(w.width) || !std::isfinite(w.height)) {
      error = "invalid_hud_size: " + w.id;
      return false;
    }
  }
  if (j.contains("text")) {
    if (!j["text"].is_string()) {
      error = "invalid_hud_text: " + w.id;
      return false;
    }
    w.text = j["text"].get<std::string>();
  }
  if (j.contains("font_scale")) {
    if (!j["font_scale"].is_number() ||
        !std::isfinite(j["font_scale"].get<float>()) ||
        j["font_scale"].get<float>() < 0.25f ||
        j["font_scale"].get<float>() > 6.0f) {
      error = "invalid_hud_font_scale: " + w.id;
      return false;
    }
    w.font_scale = j["font_scale"].get<float>();
  }
  if (j.contains("text_align")) {
    const auto &alignment = j["text_align"];
    if (!alignment.is_string() ||
        (alignment != "left" && alignment != "center" &&
         alignment != "right")) {
      error = "invalid_hud_text_align: " + w.id;
      return false;
    }
    w.text_align = alignment.get<std::string>();
  }
  if (j.contains("text_wrap")) {
    if (!j["text_wrap"].is_boolean()) {
      error = "invalid_hud_text_wrap: " + w.id;
      return false;
    }
    w.text_wrap = j["text_wrap"].get<bool>();
  }
  if (j.contains("color") && !parseColor(j["color"], w.color)) {
    error = "invalid_hud_color: " + w.id;
    return false;
  }
  if (j.contains("bg_color") && !parseColor(j["bg_color"], w.bg_color)) {
    error = "invalid_hud_bg_color: " + w.id;
    return false;
  }
  if (j.contains("border_color") &&
      !parseColor(j["border_color"], w.border_color)) {
    error = "invalid_hud_border_color: " + w.id;
    return false;
  }
  if (j.contains("fill_color") && !parseColor(j["fill_color"], w.fill_color)) {
    error = "invalid_hud_fill_color: " + w.id;
    return false;
  }
  if (j.contains("low_fill_color")) {
    if (!parseColor(j["low_fill_color"], w.low_fill_color)) {
      error = "invalid_hud_low_fill_color: " + w.id;
      return false;
    }
    w.has_low_fill_color = true;
  }
  if (j.contains("mid_fill_color")) {
    if (!parseColor(j["mid_fill_color"], w.mid_fill_color)) {
      error = "invalid_hud_mid_fill_color: " + w.id;
      return false;
    }
    w.has_mid_fill_color = true;
  }
  if (!parseIconFields(j, w, error)) {
    return false;
  }
  if (const auto anim = j.find("anim");
      anim != j.end() && !parseHudAnim(*anim, w.anim, w.id, error)) {
    return false;
  }
  if (j.contains("value_var") && j["value_var"].is_string()) {
    w.value_var = j["value_var"].get<std::string>();
  }
  if (j.contains("max_var") && j["max_var"].is_string()) {
    w.max_var = j["max_var"].get<std::string>();
  }
  if (j.contains("max_value")) {
    if (!j["max_value"].is_number() ||
        !std::isfinite(j["max_value"].get<double>()) ||
        j["max_value"].get<double>() <= 0.0) {
      error = "invalid_hud_max_value: " + w.id;
      return false;
    }
    w.max_value = j["max_value"].get<double>();
  }
  if (j.contains("event_type") && j["event_type"].is_string()) {
    w.event_type = j["event_type"].get<std::string>();
  }
  if (j.contains("event_target") && j["event_target"].is_string()) {
    w.event_target = j["event_target"].get<std::string>();
  }
  if (w.type == "button" &&
      ((w.event_type == "hud.menu" && !isMenuAction(w.event_target)) ||
       (!w.menu_page.empty() && w.event_type != "hud.menu"))) {
    error = "invalid_hud_menu_button_action: " + w.id;
    return false;
  }
  if (const auto message = j.find("message"); message != j.end()) {
    if (w.type != "toast" || !message->is_object()) {
      error = "invalid_hud_message: " + w.id;
      return false;
    }
    const auto read = [&](const char *key, float minimum, float maximum,
                          float &value) {
      const auto found = message->find(key);
      if (found == message->end()) {
        return true;
      }
      if (found->is_number()) {
        const float next = found->get<float>();
        if (std::isfinite(next) && next >= minimum && next <= maximum) {
          value = next;
          return true;
        }
      }
      error = std::string("invalid_hud_message_") + key + ": " + w.id;
      return false;
    };
    if (!read("fade_in_s", 0.0f, 10.0f, w.fade_in_s) ||
        !read("fade_out_s", 0.0f, 10.0f, w.fade_out_s) ||
        !read("slide_y", -1024.0f, 1024.0f, w.slide_y) ||
        !read("entry_scale", 0.1f, 3.0f, w.entry_scale)) {
      return false;
    }
  }
  out = std::move(w);
  return true;
}

nlohmann::json HudCanvas::serializeWidget(const HudWidget &w) {
  nlohmann::json j = nlohmann::json::object();
  j["id"] = w.id;
  j["type"] = w.type;
  if (w.type == "crosshair" && w.crosshair_style != "classic") {
    j["crosshair_style"] = w.crosshair_style;
  }
  j["visible"] = w.visible;
  if (!w.visible_expr.empty()) {
    j["visible_expr"] = w.visible_expr;
  }
  if (!w.menu_page.empty()) {
    j["menu_page"] = w.menu_page;
  }
  if (!w.parent.empty()) {
    j["parent"] = w.parent;
  }
  {
    nlohmann::json style = nlohmann::json::object();
    if (w.padding_x != 10.0f || w.padding_y != 6.0f || w.radius != 6.0f ||
        w.border_width != 1.0f) {
      style = {{"padding", {w.padding_x, w.padding_y}},
               {"radius", w.radius},
               {"border_width", w.border_width}};
    }
    if (w.fill != "solid") {
      style["fill"] = w.fill;
      style["fill_end"] = colorToJson(w.fill_end);
    }
    if (!w.accent_side.empty()) {
      style["accent"] = {{"side", w.accent_side},
                         {"width", w.accent_width},
                         {"color", colorToJson(w.accent_color)}};
    }
    const char *default_effect = w.type == "text" ? "shadow" : "none";
    const HudColor default_effect_color{0, 0, 0, 170};
    if (w.text_effect != default_effect || w.text_effect_offset != 1.5f ||
        w.text_effect_color.r != default_effect_color.r ||
        w.text_effect_color.g != default_effect_color.g ||
        w.text_effect_color.b != default_effect_color.b ||
        w.text_effect_color.a != default_effect_color.a) {
      style["text_effect"] = {{"mode", w.text_effect},
                              {"color", colorToJson(w.text_effect_color)},
                              {"offset", w.text_effect_offset}};
    }
    if (!style.empty()) {
      j["style"] = std::move(style);
    }
  }
  if (w.text_valign != "middle") {
    j["text_valign"] = w.text_valign;
  }
  if (w.fullscreen) {
    j["fullscreen"] = true;
  }
  if (w.safe_area) {
    j["safe_area"] = true;
  }
  j["anchor"] = w.anchor;
  nlohmann::json off = nlohmann::json::array();
  off.push_back(w.offset_x);
  off.push_back(w.offset_y);
  j["offset"] = std::move(off);
  nlohmann::json sz = nlohmann::json::array();
  sz.push_back(w.width);
  sz.push_back(w.height);
  j["size"] = std::move(sz);
  if (!w.text.empty()) {
    j["text"] = w.text;
  }
  j["font_scale"] = w.font_scale;
  if (w.text_align != "left") {
    j["text_align"] = w.text_align;
  }
  if (w.text_wrap) {
    j["text_wrap"] = true;
  }
  j["color"] = colorToJson(w.color);
  j["bg_color"] = colorToJson(w.bg_color);
  j["border_color"] = colorToJson(w.border_color);
  j["fill_color"] = colorToJson(w.fill_color);
  if (w.has_low_fill_color) {
    j["low_fill_color"] = colorToJson(w.low_fill_color);
  }
  if (w.has_mid_fill_color) {
    j["mid_fill_color"] = colorToJson(w.mid_fill_color);
  }
  if (!w.value_var.empty()) {
    j["value_var"] = w.value_var;
  }
  if (!w.max_var.empty()) {
    j["max_var"] = w.max_var;
  }
  if (w.type == "progress_bar" || w.type == "icon_counter") {
    j["max_value"] = w.max_value;
  }
  if (isIconType(w.type)) {
    j["icon"] = w.icon;
    j["tint"] = colorToJson(w.tint);
    if (w.has_uv) {
      j["uv"] = w.uv;
    }
    if (w.has_cell) {
      j["cell"] = w.cell;
    }
    if (w.has_empty_cell) {
      j["empty_cell"] = w.empty_cell;
    }
    if (w.has_cell || w.has_empty_cell || w.grid != std::array<int, 2>{1, 1}) {
      j["grid"] = w.grid;
    }
    if (!w.keep_aspect) {
      j["keep_aspect"] = false;
    }
  }
  if (w.type == "icon_counter") {
    if (!w.empty_icon.empty()) {
      j["empty_icon"] = w.empty_icon;
    }
    if (w.has_empty_tint) {
      j["empty_tint"] = colorToJson(w.empty_tint);
    }
    j["spacing"] = w.spacing;
    j["direction"] = w.direction;
    if (w.wrap > 0) {
      j["wrap"] = w.wrap;
    }
    if (w.slot_w > 0.0f) {
      j["slot_size"] = {w.slot_w, w.slot_h};
    }
  }
  if (w.anim.any()) {
    j["anim"] = hudAnimToJson(w.anim);
  }
  if (w.type == "button") {
    j["event_type"] = w.event_type;
    j["event_target"] = w.event_target;
  }
  if (w.type == "toast" && (w.fade_in_s != 0.0f || w.fade_out_s != 0.4f ||
                            w.slide_y != 0.0f || w.entry_scale != 1.0f)) {
    j["message"] = {{"fade_in_s", w.fade_in_s},
                    {"fade_out_s", w.fade_out_s},
                    {"slide_y", w.slide_y},
                    {"entry_scale", w.entry_scale}};
  }
  return j;
}

namespace {

std::string_view trimView(std::string_view v) {
  while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) {
    v.remove_prefix(1);
  }
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) {
    v.remove_suffix(1);
  }
  return v;
}

// term := ["!"] ref [op number]. Numbers use '.' regardless of the OS locale.
bool evaluateTerm(std::string_view term) {
  term = trimView(term);
  bool negate = false;
  while (!term.empty() && term.front() == '!') {
    negate = !negate;
    term = trimView(term.substr(1));
  }
  static constexpr std::string_view ops[] = {"<=", ">=", "==", "!=", "<", ">"};
  std::size_t op_at = std::string_view::npos;
  std::string_view op;
  for (const auto candidate : ops) {
    const std::size_t at = term.find(candidate);
    if (at != std::string_view::npos && at < op_at) {
      op_at = at;
      op = candidate;
    }
  }
  bool result = false;
  if (op_at == std::string_view::npos) {
    const auto val = lookupVar(term);
    result = val ? Blackboard::asBool(*val) : false;
  } else {
    const auto ref = trimView(term.substr(0, op_at));
    const auto literal = trimView(term.substr(op_at + op.size()));
    double rhs = 0.0;
    double lhs = 0.0;
    const auto val = lookupVar(ref);
    if (parseHudComparisonNumber(literal, rhs) && val &&
        Blackboard::asDouble(*val, lhs)) {
      if (op == "==")
        result = std::fabs(lhs - rhs) <= 1e-6;
      else if (op == "!=")
        result = std::fabs(lhs - rhs) > 1e-6;
      else if (op == "<")
        result = lhs < rhs;
      else if (op == "<=")
        result = lhs <= rhs + 1e-6;
      else if (op == ">")
        result = lhs > rhs;
      else
        result = lhs + 1e-6 >= rhs;
    }
    // A missing binding or a malformed number is false; negation still applies.
  }
  return negate ? !result : result;
}

bool evaluateAnd(std::string_view expr) {
  std::size_t start = 0;
  while (true) {
    const std::size_t at = expr.find("&&", start);
    if (!evaluateTerm(expr.substr(start, at == std::string_view::npos
                                             ? std::string_view::npos
                                             : at - start))) {
      return false;
    }
    if (at == std::string_view::npos) {
      return true;
    }
    start = at + 2;
  }
}

} // namespace

bool HudCanvas::evaluateVisibleExpr(std::string_view expr) {
  expr = trimView(expr);
  if (expr.empty()) {
    return true;
  }
  std::size_t start = 0;
  while (true) {
    const std::size_t at = expr.find("||", start);
    if (evaluateAnd(expr.substr(start, at == std::string_view::npos
                                           ? std::string_view::npos
                                           : at - start))) {
      return true;
    }
    if (at == std::string_view::npos) {
      return false;
    }
    start = at + 2;
  }
}

const HudWidget *HudCanvas::findWidget(std::string_view id,
                                       const HudWidget *override) const {
  if (override && override->id == id) {
    return override;
  }
  for (const auto &widget : widgets_) {
    if (widget.id == id) {
      return &widget;
    }
  }
  return nullptr;
}

std::array<float, 4> HudCanvas::widgetRect(const HudWidget &w, float width,
                                           float height,
                                           const std::array<float, 4> &safe,
                                           const HudWidget *override,
                                           int depth) const {
  if (w.fullscreen) {
    return {0.0f, 0.0f, width, height};
  }
  float ax = 0.0f;
  float ay = 0.0f;
  hudAnchorNormalized(w.anchor, ax, ay);
  if (!w.parent.empty() && depth < 8) {
    if (const HudWidget *parent = findWidget(w.parent, override)) {
      const auto [px, py, pw, ph] =
          widgetRect(*parent, width, height, safe, override, depth + 1);
      return {px + (pw - w.width) * ax + w.offset_x,
              py + (ph - w.height) * ay + w.offset_y, w.width, w.height};
    }
  }
  if (!w.safe_area) {
    return {(width - w.width) * ax + w.offset_x,
            (height - w.height) * ay + w.offset_y, w.width, w.height};
  }
  const float w_fit = (std::min)(w.width, safe[2]);
  const float h_fit = (std::min)(w.height, safe[3]);
  return {safe[0] + std::clamp((safe[2] - w_fit) * ax + w.offset_x, 0.0f,
                               safe[2] - w_fit),
          safe[1] + std::clamp((safe[3] - h_fit) * ay + w.offset_y, 0.0f,
                               safe[3] - h_fit),
          w_fit, h_fit};
}

bool HudCanvas::validateParents(const std::vector<HudWidget> &widgets,
                                std::string &error) {
  const auto find = [&](std::string_view id) -> const HudWidget * {
    for (const auto &w : widgets) {
      if (w.id == id) {
        return &w;
      }
    }
    return nullptr;
  };
  for (const auto &w : widgets) {
    const HudWidget *at = &w;
    for (int depth = 0; !at->parent.empty(); ++depth) {
      const HudWidget *parent = find(at->parent);
      if (!parent) {
        error = "unknown_hud_parent: " + w.id + " -> " + at->parent;
        return false;
      }
      if (parent == &w || depth >= 8) {
        error = "hud_parent_cycle_or_too_deep: " + w.id;
        return false;
      }
      if (parent->menu_page != w.menu_page) {
        error = "hud_parent_on_other_menu_page: " + w.id;
        return false;
      }
      at = parent;
    }
  }
  return true;
}

bool HudCanvas::configureFromJson(const nlohmann::json &spec,
                                  std::string &error) {
  if (spec.is_null()) {
    widgets_.clear();
    updateMenuPages();
    ++revision_;
    return true;
  }
  const nlohmann::json *arr = nullptr;
  if (spec.is_array()) {
    arr = &spec;
  } else if (spec.is_object() && spec.contains("widgets") &&
             spec["widgets"].is_array()) {
    arr = &spec["widgets"];
  } else {
    error = "hud_config_requires_widgets_array";
    return false;
  }
  if (arr->size() > kMaxHudWidgets) {
    error = "hud_widget_limit_exceeded";
    return false;
  }
  std::vector<HudWidget> staged;
  staged.reserve(arr->size());
  for (const auto &item : *arr) {
    HudWidget w;
    if (!parseWidget(item, w, error)) {
      return false;
    }
    for (const auto &existing : staged) {
      if (existing.id == w.id) {
        error = "duplicate_hud_widget_id: " + w.id;
        return false;
      }
    }
    staged.push_back(std::move(w));
  }
  if (!validateParents(staged, error)) {
    return false;
  }
  widgets_ = std::move(staged);
  resetAnimations();
  updateMenuPages();
  ++revision_;
  return true;
}

bool HudCanvas::setWidget(const nlohmann::json &widget_json,
                          std::string &error) {
  HudWidget w;
  if (!parseWidget(widget_json, w, error)) {
    return false;
  }
  {
    std::vector<HudWidget> staged = widgets_;
    const auto it =
        std::find_if(staged.begin(), staged.end(),
                     [&](const HudWidget &e) { return e.id == w.id; });
    if (it != staged.end()) {
      *it = w;
    } else {
      staged.push_back(w);
    }
    if (!validateParents(staged, error)) {
      return false;
    }
  }
  for (auto &existing : widgets_) {
    if (existing.id == w.id) {
      existing = std::move(w);
      updateMenuPages();
      ++revision_;
      return true;
    }
  }
  if (widgets_.size() >= kMaxHudWidgets) {
    error = "hud_widget_limit_exceeded";
    return false;
  }
  widgets_.push_back(std::move(w));
  updateMenuPages();
  ++revision_;
  return true;
}

bool HudCanvas::removeWidget(std::string_view id) {
  const auto it = std::find_if(widgets_.begin(), widgets_.end(),
                               [id](const HudWidget &w) { return w.id == id; });
  if (it == widgets_.end()) {
    return false;
  }
  // Children are re-parented to the removed widget's parent (or the screen) in
  // place, keeping the authored document valid.
  for (auto &child : widgets_) {
    if (child.parent == id) {
      child.parent = it->parent;
    }
  }
  widgets_.erase(it);
  {
    std::lock_guard<std::mutex> lock(anim_mutex_);
    anim_states_.erase(std::string(id));
  }
  updateMenuPages();
  ++revision_;
  return true;
}

void HudCanvas::clear() {
  widgets_.clear();
  toasts_.clear();
  resetAnimations();
  updateMenuPages();
  resetMenu();
  ++revision_;
}

std::array<float, 4> HudCanvas::safeRect(float width, float height,
                                         const std::array<float, 4> &insets) {
  const auto edge = [](float size, float inset) {
    return std::clamp(inset, size * 0.05f, size * 0.45f);
  };
  const float left = edge(width, insets[0]);
  const float top = edge(height, insets[1]);
  return {left, top, width - left - edge(width, insets[2]),
          height - top - edge(height, insets[3])};
}

nlohmann::json HudCanvas::playerMenuTemplate() {
  return buildDefaultPlayerMenuTemplate();
}

void HudCanvas::updateMenuPages() {
  const bool had_main = has_main_;
  const bool had_menu = has_main_ || has_pause_ || has_settings_ || has_lost_;
  has_main_ = false;
  has_pause_ = false;
  has_settings_ = false;
  has_lost_ = false;
  for (const auto &widget : widgets_) {
    has_main_ |= widget.menu_page == "main";
    has_pause_ |= widget.menu_page == "pause";
    has_settings_ |= widget.menu_page == "settings";
    has_lost_ |= widget.menu_page == "lost";
  }
  menu_buttons_.clear();
  if ((had_menu && !has_main_ && !has_pause_ && !has_settings_ && !has_lost_) ||
      (!had_main && has_main_) || (menu_page_ == "main" && !has_main_) ||
      (menu_page_ == "pause" && !has_pause_) ||
      (menu_page_ == "settings" && !has_settings_) ||
      (menu_page_ == "lost" && !has_lost_)) {
    resetMenu();
  }
}

void HudCanvas::resetMenu() {
  menu_page_ = has_main_ ? "main" : "";
  settings_origin_.clear();
  show_gameplay_hud_ = true;
  menu_focus_ = 0;
  menu_buttons_.clear();
  ++revision_;
}

void HudCanvas::closeMenu() {
  menu_page_.clear();
  settings_origin_.clear();
  menu_focus_ = 0;
  menu_buttons_.clear();
  ++revision_;
}

bool HudCanvas::openMenuPage(std::string_view page) {
  if ((page == "main" && !has_main_) || (page == "pause" && !has_pause_) ||
      (page == "settings" && !has_settings_) ||
      (page == "lost" && !has_lost_)) {
    return false;
  }
  if (!page.empty() && !isMenuPage(page)) {
    return false;
  }
  menu_page_.assign(page.begin(), page.end());
  settings_origin_.clear();
  menu_focus_ = 0;
  menu_buttons_.clear();
  ++revision_;
  return true;
}

bool HudCanvas::widgetVisible(const HudWidget &widget, std::string_view page,
                              const HudWidget *override) const {
  if (page == "gameplay") {
    page = {};
  }
  const HudWidget *at = &widget;
  for (int depth = 0; depth < 9; ++depth) {
    if (!at->visible || at->menu_page != page ||
        !(!page.empty() || show_gameplay_hud_ ||
          (at->type == "button" && at->event_type == "hud.menu")) ||
        !evaluateVisibleExpr(at->visible_expr)) {
      return false;
    }
    if (at->parent.empty()) {
      return true;
    }
    at = findWidget(at->parent, override);
    if (!at) {
      return false; // unknown parent: never drawn (validation refuses it when
                    // authored)
    }
  }
  return false;
}

bool HudCanvas::menuAction(std::string_view action, std::string &error) {
  const bool at_main = menu_page_ == "main";
  const bool at_pause = menu_page_ == "pause";
  const bool at_settings = menu_page_ == "settings";
  const bool at_lost = menu_page_ == "lost";
  if (action == "start" && at_main) {
    closeMenu();
    Event event;
    event.type = "hud.started";
    event.target = "start";
    postEvent(std::move(event));
  } else if (action == "continue" && at_main) {
    nlohmann::json output;
    if (!loadProgress("checkpoint", output, error)) {
      pushToast(error, 3.0f);
      return false;
    }
    if (output["scene_load"].is_null()) {
      closeMenu();
    }
  } else if (action == "resume" && at_pause) {
    menu_page_.clear();
  } else if (action == "pause" && menu_page_.empty() && has_pause_) {
    menu_page_ = "pause";
  } else if (action == "settings" && has_settings_ && (at_main || at_pause)) {
    settings_origin_ = menu_page_;
    menu_page_ = "settings";
  } else if (action == "back" && at_settings) {
    if ((settings_origin_ == "main" && has_main_) ||
        (settings_origin_ == "pause" && has_pause_)) {
      menu_page_ = settings_origin_;
    } else {
      menu_page_.clear();
    }
    settings_origin_.clear();
  } else if (action == "toggle_hud" && at_settings) {
    show_gameplay_hud_ = !show_gameplay_hud_;
    ++revision_;
    return true;
  } else if (action == "restart" && (at_pause || at_main || at_lost)) {
    if (!executeHudMenuRuntimeAction(action, error)) {
      return false;
    }
    closeMenu();
  } else if (action == "respawn_checkpoint" && (at_lost || at_pause)) {
    if (!executeHudMenuRuntimeAction(action, error)) {
      return false;
    }
    closeMenu();
  } else if (action == "stop" && (at_pause || at_lost || menu_page_.empty())) {
    if (!executeHudMenuRuntimeAction(action, error)) {
      return false;
    }
    menu_page_ = has_main_ ? "main" : (has_pause_ ? "pause" : "");
    settings_origin_.clear();
  } else if ((action == "select_game" || action == "open_display" ||
              action == "open_atmosphere" || action == "quit") &&
             (at_main || at_pause || at_settings || at_lost)) {
    if (!executeHudMenuRuntimeAction(action, error)) {
      return false;
    }
  } else {
    error = "HUD menu action unavailable on the current page";
    return false;
  }
  syncHudMenuRuntimeState(menu_page_, action);
  menu_focus_ = 0;
  menu_buttons_.clear();
  ++revision_;
  return true;
}

bool HudCanvas::routeMenuInput(const SDL_Event &event, bool blocked) {
  if (blocked || (!has_main_ && !has_pause_ && !has_settings_ && !has_lost_)) {
    return false;
  }
  std::string error;
  const bool key = event.type == SDL_KEYDOWN && !event.key.repeat;
  const auto scancode = key ? event.key.keysym.scancode : SDL_SCANCODE_UNKNOWN;
  const bool pad = event.type == SDL_CONTROLLERBUTTONDOWN;
  const int button = pad ? event.cbutton.button : -1;
  if (scancode == SDL_SCANCODE_ESCAPE || scancode == SDL_SCANCODE_AC_BACK ||
      button == SDL_CONTROLLER_BUTTON_B || button == SDL_CONTROLLER_BUTTON_START) {
    if (menu_page_.empty()) {
      return menuAction("pause", error);
    }
    if (menu_page_ == "pause") {
      return menuAction("resume", error);
    }
    if (menu_page_ == "settings") {
      return menuAction("back", error);
    }
    return true;
  }
  const bool finger = event.type == SDL_FINGERDOWN;
  const bool mouse = event.type == SDL_MOUSEBUTTONDOWN &&
                     event.button.button == SDL_BUTTON_LEFT;
  if (finger || mouse) {
    const float x =
        finger ? event.tfinger.x * display_size_[0] : event.button.x;
    const float y =
        finger ? event.tfinger.y * display_size_[1] : event.button.y;
    for (auto it = menu_buttons_.rbegin(); it != menu_buttons_.rend(); ++it) {
      const auto [left, top, right, bottom] = it->bounds;
      if (x >= left && x < right && y >= top && y < bottom) {
        const auto action = it->action;
        (void)menuAction(action, error);
        return true;
      }
    }
  }
  if (menu_page_.empty()) {
    return false;
  }
  if (!menu_buttons_.empty()) {
    const std::size_t count = menu_buttons_.size();
    menu_focus_ = (std::min)(menu_focus_, count - 1);
    if (scancode == SDL_SCANCODE_UP ||
        button == SDL_CONTROLLER_BUTTON_DPAD_UP ||
        (scancode == SDL_SCANCODE_TAB && (event.key.keysym.mod & KMOD_SHIFT))) {
      menu_focus_ = (menu_focus_ + count - 1) % count;
    } else if (scancode == SDL_SCANCODE_DOWN || scancode == SDL_SCANCODE_TAB ||
               button == SDL_CONTROLLER_BUTTON_DPAD_DOWN) {
      menu_focus_ = (menu_focus_ + 1) % count;
    } else if (scancode == SDL_SCANCODE_RETURN ||
               scancode == SDL_SCANCODE_KP_ENTER ||
               scancode == SDL_SCANCODE_SPACE ||
               button == SDL_CONTROLLER_BUTTON_A) {
      const auto action = menu_buttons_[menu_focus_].action;
      (void)menuAction(action, error);
    }
  }
  switch (event.type) {
  case SDL_KEYDOWN:
  case SDL_KEYUP:
  case SDL_MOUSEBUTTONDOWN:
  case SDL_MOUSEBUTTONUP:
  case SDL_MOUSEMOTION:
  case SDL_MOUSEWHEEL:
  case SDL_CONTROLLERBUTTONDOWN:
  case SDL_CONTROLLERBUTTONUP:
  case SDL_CONTROLLERAXISMOTION:
  case SDL_FINGERDOWN:
  case SDL_FINGERUP:
  case SDL_FINGERMOTION:
    return true;
  default:
    return false;
  }
}

void HudCanvas::resetAnimations() {
  std::lock_guard<std::mutex> lock(anim_mutex_);
  anim_states_.clear();
}

bool HudCanvas::animate(std::string_view widget_id, std::string_view kind,
                        double duration_s, std::string &error) {
  if (!HudAnimState::validKind(kind)) {
    error = "invalid_hud_anim_kind (pulse|flash|blink|enter|exit): " +
            std::string(kind);
    return false;
  }
  if (duration_s != 0.0 &&
      (!std::isfinite(duration_s) || duration_s < 0.05 || duration_s > 60.0)) {
    error = "invalid_hud_anim_duration_s (0.05..60): " + std::string(widget_id);
    return false;
  }
  if (!findWidget(widget_id, nullptr)) {
    error = "unknown_hud_widget: " + std::string(widget_id);
    return false;
  }
  std::lock_guard<std::mutex> lock(anim_mutex_);
  anim_states_[std::string(widget_id)].trigger(kind, duration_s);
  return true;
}

void HudCanvas::pushToast(const std::string &text, double duration_s) {
  if (text.empty() || !std::isfinite(duration_s)) {
    return;
  }
  if (toasts_.size() >= kMaxActiveToasts) {
    toasts_.erase(toasts_.begin());
  }
  HudToast t;
  t.text = text;
  t.duration_s = std::clamp(duration_s, 0.2, 60.0);
  t.remaining_s = t.duration_s;
  toasts_.push_back(std::move(t));
}

void HudCanvas::clearToasts() { toasts_.clear(); }

void HudCanvas::tick(double dt) {
  if (toasts_.empty() || !std::isfinite(dt) || dt <= 0.0) {
    return;
  }
  const double step = (std::min)(dt, 0.25);
  for (auto it = toasts_.begin(); it != toasts_.end();) {
    it->remaining_s -= step;
    if (it->remaining_s <= 0.0) {
      it = toasts_.erase(it);
    } else {
      ++it;
    }
  }
}

void HudCanvas::draw() const {
  if (ImGui::GetCurrentContext()) {
    draw(ImVec2(0.0f, 0.0f), ImGui::GetIO().DisplaySize);
  }
}

void HudCanvas::draw(const ImVec2 &origin, const ImVec2 &display) const {
  if ((widgets_.empty() && toasts_.empty()) || !ImGui::GetCurrentContext()) {
    return;
  }
  const ImGuiIO &io = ImGui::GetIO();
  if (display.x <= 1.0f || display.y <= 1.0f) {
    return;
  }
  ImDrawList *dl = ImGui::GetForegroundDrawList();
  if (!dl) {
    return;
  }
  const auto safe =
      safeRect(display.x, display.y, hudDeviceInsets(display.x, display.y));
  menu_buttons_.clear();
  display_size_ = {io.DisplaySize.x, io.DisplaySize.y};
  bool has_toast_widget = false;
  const ImVec2 end(origin.x + display.x, origin.y + display.y);
  dl->PushClipRect(origin, end, true);
  if (menuBlocksGameplay()) {
    dl->AddRectFilled(origin, end, IM_COL32(8, 12, 20, 174));
  }

  const double anim_now = ImGui::GetTime();
  for (const auto &w : widgets_) {
    const bool visible = widgetVisible(w, menu_page_);
    // Animation (toasts keep their own message pose). Widgets without an `anim`
    // block and without a manual trigger skip the state lookup entirely.
    HudAnimPose pose;
    bool animated = false;
    if (w.type != "toast" && (w.anim.any() || !anim_states_.empty())) {
      std::lock_guard<std::mutex> lock(anim_mutex_);
      auto state = anim_states_.find(w.id);
      if (state == anim_states_.end() && w.anim.any()) {
        state = anim_states_.emplace(w.id, HudAnimState{}).first;
      }
      if (state != anim_states_.end()) {
        double value = 0.0;
        const bool has_value = readBoundValue(w, value);
        pose = state->second.evaluate(w, anim_now, visible, has_value, value,
                                      resolveMaxValue(w));
        animated = true;
      }
    }
    if (animated ? !pose.draw : !visible) {
      continue;
    }
    const auto [left, top, width, height] =
        widgetRect(w, display.x, display.y, safe);
    ImVec2 p0(origin.x + left, origin.y + top);
    ImVec2 p1(p0.x + width, p0.y + height);
    if (w.type == "crosshair") {
      const Vec3 offset = AppRuntime::characterController().reticleOffset();
      p0.x += offset.x * display.y * 0.5f;
      p0.y -= offset.y * display.y * 0.5f;
      p1 = {p0.x + width, p0.y + height};
    }
    HudWidgetDraw options;
    if (animated) {
      const ImVec2 center((p0.x + p1.x) * 0.5f + pose.dx,
                          (p0.y + p1.y) * 0.5f + pose.dy);
      const float half_w = (p1.x - p0.x) * 0.5f * pose.scale;
      const float half_h = (p1.y - p0.y) * 0.5f * pose.scale;
      p0 = {center.x - half_w, center.y - half_h};
      p1 = {center.x + half_w, center.y + half_h};
      options.scale = pose.scale;
      options.opacity = pose.opacity;
      options.flash = pose.flash;
      options.flash_mix = pose.flash_mix;
    }

    if (w.type == "toast") {
      has_toast_widget = true;
      float ty = p0.y;
      for (const auto &toast : toasts_) {
        const auto pose = messagePose(w, toast.duration_s - toast.remaining_s,
                                      toast.duration_s);
        const float tx = p0.x + width * (1.0f - pose.scale) * 0.5f;
        const float ttop =
            ty + pose.slide + height * (1.0f - pose.scale) * 0.5f;
        options.opacity = pose.opacity;
        options.scale = pose.scale;
        options.text = &toast.text;
        drawHudWidget(*dl, w, {tx, ttop},
                      {tx + width * pose.scale, ttop + height * pose.scale},
                      options);
        ty += height + 8.0f;
      }
      continue;
    }
    if (w.type == "interaction_prompt" &&
        !AppRuntime::characterController().interactionTarget()) {
      continue;
    }
    if (w.type != "panel" && w.type != "crosshair" &&
        (w.type != "progress_bar" || !w.text.empty()) &&
        (!isIconType(w.type) || !w.text.empty())) {
      resolveText(w, w.formatted_cache);
      options.text = &w.formatted_cache;
    }
    if (w.type == "progress_bar") {
      options.fraction = progressFraction(w);
    }
    if (w.type == "icon_counter") {
      options.slots = counterSlots(w);
      options.filled = counterFilled(w, options.slots);
    }
    if (w.type == "button") {
      const ImVec2 mp = io.MousePos;
      const bool in_viewport =
          mp.x >= origin.x && mp.x < end.x && mp.y >= origin.y && mp.y < end.y;
      const bool hovered = in_viewport && mp.x >= p0.x && mp.x <= p1.x &&
                           mp.y >= p0.y && mp.y <= p1.y;
      const bool menu_button = w.event_type == "hud.menu";
      const bool focused = menu_button && menuBlocksGameplay() &&
                           menu_buttons_.size() == menu_focus_;
      if (menu_button) {
        menu_buttons_.push_back({{p0.x, p0.y, p1.x, p1.y}, w.event_target});
      }
      options.highlighted = hovered || focused;
      if (menu_button && w.event_target == "toggle_hud" &&
          w.text == "Toggle gameplay HUD") {
        w.formatted_cache =
            show_gameplay_hud_ ? "Hide gameplay HUD" : "Show gameplay HUD";
      }
      if (!menu_button && hovered &&
          ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
          !w.event_type.empty()) {
        Event ev;
        ev.type = w.event_type;
        ev.target = w.event_target.empty() ? w.id : w.event_target;
        ev.value = 1.0f;
        postEvent(std::move(ev));
      }
    }
    drawHudWidget(*dl, w, p0, p1, options);
  }

  // Toasts pushed by hud.toast without an authored toast widget use the
  // built-in message style through the same path (and the same fade) as an
  // authored one.
  if (!has_toast_widget && !toasts_.empty() && !menuBlocksGameplay() &&
      show_gameplay_hud_) {
    static const HudWidget fallback = [] {
      HudWidget w;
      w.id = "__default_toast";
      w.type = "toast";
      w.bg_color = {20, 24, 30, 210};
      w.border_color = {255, 255, 255, 110};
      w.radius = 8.0f;
      w.padding_x = 14.0f;
      return w;
    }();
    const float width = (std::min)(420.0f, display.x * 0.6f);
    const float height = 38.0f;
    const float x = origin.x + (display.x - width) * 0.5f;
    float ty = origin.y + 24.0f;
    HudWidgetDraw options;
    for (const auto &toast : toasts_) {
      const auto pose = messagePose(
          fallback, toast.duration_s - toast.remaining_s, toast.duration_s);
      options.opacity = pose.opacity;
      options.text = &toast.text;
      drawHudWidget(*dl, fallback, {x, ty}, {x + width, ty + height}, options);
      ty += height + 8.0f;
    }
  }
  dl->PopClipRect();
}

bool HudCanvas::preview(float width, float height, const nlohmann::json *draft,
                        nlohmann::json &output, std::string &error,
                        float message_time_s,
                        const std::array<float, 4> &safe_insets,
                        std::string_view menu_page) const {
  if (!std::isfinite(width) || !std::isfinite(height) || width <= 0.0f ||
      height <= 0.0f) {
    error = "hud.status canvas_size requires positive finite dimensions";
    return false;
  }
  HudWidget proposed;
  if (draft && !parseWidget(*draft, proposed, error)) {
    return false;
  }

  const auto safe = safeRect(width, height, safe_insets);
  const auto page =
      menu_page.empty() ? std::string_view(menu_page_) : menu_page;
  output = nlohmann::json::array();
  const auto append = [&](const HudWidget &widget) {
    const auto rect =
        widgetRect(widget, width, height, safe, draft ? &proposed : nullptr);
    const auto [x, y, widget_width, widget_height] = rect;
    constexpr float tolerance = 0.001f;
    const bool inside = x >= safe[0] - tolerance && y >= safe[1] - tolerance &&
                        x + widget_width <= safe[0] + safe[2] + tolerance &&
                        y + widget_height <= safe[1] + safe[3] + tolerance;
    std::string text;
    resolveText(widget, text);
    nlohmann::json item{
        {"id", widget.id},
        {"rect", rect},
        {"visible", widgetVisible(widget, page, draft ? &proposed : nullptr)},
        {"inside_safe_area", inside},
        {"text", std::move(text)},
    };
    if (widget.type == "progress_bar") {
      item["fraction"] = progressFraction(widget);
    }
    if (double bound = 0.0; readBoundValue(widget, bound)) {
      item["value"] = bound;
      item["max"] = resolveMaxValue(widget);
    }
    if (widget.type == "icon_counter") {
      item["slots"] = counterSlots(widget);
      item["filled"] = counterFilled(widget, counterSlots(widget));
    }
    if (widget.type == "toast" && message_time_s >= 0.0f) {
      const auto pose = messagePose(widget, message_time_s, 3.0);
      item["message_pose"] = {{"opacity", pose.opacity},
                              {"slide_y", pose.slide},
                              {"scale", pose.scale}};
    }
    output.push_back(std::move(item));
  };
  bool replaced = false;
  for (const HudWidget &widget : widgets_) {
    if (draft && widget.id == proposed.id) {
      append(proposed);
      replaced = true;
    } else {
      append(widget);
    }
  }
  if (draft && !replaced) {
    append(proposed);
  }
  return true;
}

nlohmann::json HudCanvas::snapshot() const {
  nlohmann::json out = nlohmann::json::object();
  nlohmann::json widgets_arr = nlohmann::json::array();
  for (const auto &w : widgets_) {
    widgets_arr.push_back(serializeWidget(w));
  }
  out["widgets"] = std::move(widgets_arr);
  out["count"] = widgets_.size();
  out["revision"] = revision_;
  out["menu"] = {{"page", menu_page_.empty() ? "gameplay" : menu_page_},
                 {"gameplay_hud", show_gameplay_hud_}};

  nlohmann::json toasts_arr = nlohmann::json::array();
  for (const auto &t : toasts_) {
    nlohmann::json item = nlohmann::json::object();
    item["text"] = t.text;
    item["remaining_s"] = t.remaining_s;
    item["duration_s"] = t.duration_s;
    toasts_arr.push_back(std::move(item));
  }
  out["toasts"] = std::move(toasts_arr);

  // Runtime animation state per widget (only widgets with something in flight)
  // and the images that will draw nothing: a missing icon is silent on screen,
  // so it is reported.
  nlohmann::json animations = nlohmann::json::object();
  {
    std::lock_guard<std::mutex> lock(anim_mutex_);
    for (const auto &[id, state] : anim_states_) {
      if (state.active()) {
        animations[id] = state.describe();
      }
    }
  }
  out["animations"] = std::move(animations);
  nlohmann::json missing = nlohmann::json::array();
  for (const auto &w : widgets_) {
    if (!isIconType(w.type)) {
      continue;
    }
    const auto report = [&](const std::string &path, const char *field) {
      const std::string problem =
          path.empty() ? std::string("not_set") : hudImageProblem(path);
      if (!problem.empty()) {
        missing.push_back({{"widget", w.id},
                           {"field", field},
                           {"path", path},
                           {"reason", problem}});
      }
    };
    report(w.icon, "icon");
    if (w.type == "icon_counter" && !w.empty_icon.empty()) {
      report(w.empty_icon, "empty_icon");
    }
  }
  out["missing_images"] = std::move(missing);
  return out;
}

nlohmann::json HudCanvas::toAuthoredJson() const {
  nlohmann::json widgets_arr = nlohmann::json::array();
  for (const auto &w : widgets_) {
    widgets_arr.push_back(serializeWidget(w));
  }
  return widgets_arr;
}

HudCanvas &hudCanvas() {
  static HudCanvas instance;
  return instance;
}

} // namespace Game
