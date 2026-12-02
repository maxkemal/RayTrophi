// SPDX-License-Identifier: MIT
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "UI/ImagePreview.h"
#include "Texture.h"
#include "ui_modern.h"
#include <SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

extern SDL_Renderer *renderer;

namespace UI::ImagePreview {
namespace {

struct CachedTexture {
  SDL_Texture *sdl_texture = nullptr;
  SDL_Renderer *owner = nullptr;
  std::weak_ptr<Texture> source;
  uint64_t source_uid = 0;
  int width = 0;
  int height = 0;
  bool hdr_format = false;
  bool has_alpha = false;
};

std::unordered_map<std::string, CachedTexture> g_cache;

void destroyEntry(CachedTexture &entry) {
  // SDL owns textures after renderer destruction. Do not destroy them twice.
  if (entry.sdl_texture && renderer && entry.owner == renderer) {
    SDL_DestroyTexture(entry.sdl_texture);
  }
  entry.sdl_texture = nullptr;
  entry.owner = nullptr;
  entry.source.reset();
  entry.source_uid = 0;
  entry.width = 0;
  entry.height = 0;
  entry.hdr_format = false;
  entry.has_alpha = false;
}

uint8_t toneMapChannel(float value) {
  value = std::isfinite(value) ? (std::max)(0.0f, value) : 0.0f;
  const float mapped = std::pow(value / (1.0f + value), 1.0f / 2.2f);
  return static_cast<uint8_t>(std::clamp(mapped, 0.0f, 1.0f) * 255.0f + 0.5f);
}

ImVec4 withAlpha(const ImVec4 &c, float alpha) {
  return ImVec4(c.x, c.y, c.z, std::clamp(alpha, 0.0f, 1.0f));
}

ImVec4 lerpColor(const ImVec4 &a, const ImVec4 &b, float t) {
  return ImVec4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}

bool ensureUploaded(const std::shared_ptr<Texture> &texture,
                    CachedTexture &entry, bool &outTextureChanged,
                    std::string &outError) {
  outTextureChanged = false;
  if (!texture || !renderer || texture->width <= 0 || texture->height <= 0) {
    outError = "Preview unavailable: missing texture pixels or UI renderer.";
    return false;
  }

  const size_t srcCount = static_cast<size_t>(texture->width) *
                          static_cast<size_t>(texture->height);
  const bool hdr = texture->is_hdr;
  if ((hdr && texture->float_pixels.size() < srcCount) ||
      (!hdr && texture->pixels.size() < srcCount) ||
      texture->width > (std::numeric_limits<int>::max)() / 4) {
    outError = "Preview unavailable: incomplete pixel buffer.";
    return false;
  }

  const bool identityChanged =
      entry.source.lock() != texture || entry.source_uid != texture->m_uid ||
      entry.width != texture->width || entry.height != texture->height ||
      entry.hdr_format != hdr;

  const bool needsUpload = identityChanged || entry.owner != renderer ||
                           entry.has_alpha != texture->has_alpha ||
                           !entry.sdl_texture;

  outTextureChanged = identityChanged;

  if (!needsUpload) {
    outError.clear();
    return true;
  }

  destroyEntry(entry);

  SDL_RendererInfo info{};
  if (SDL_GetRendererInfo(renderer, &info) != 0) {
    outError = std::string("Preview renderer query failed: ") + SDL_GetError();
    return false;
  }

  int uploadW = texture->width;
  int uploadH = texture->height;
  const int maxW =
      info.max_texture_width > 0 ? info.max_texture_width : uploadW;
  const int maxH =
      info.max_texture_height > 0 ? info.max_texture_height : uploadH;

  if (uploadW > maxW || uploadH > maxH) {
    const float scale =
        (std::min)(static_cast<float>(maxW) / static_cast<float>(uploadW),
                   static_cast<float>(maxH) / static_cast<float>(uploadH));
    uploadW = (std::max)(1, static_cast<int>(std::floor(uploadW * scale)));
    uploadH = (std::max)(1, static_cast<int>(std::floor(uploadH * scale)));
  }

  SDL_Texture *sdlTex =
      SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32,
                        SDL_TEXTUREACCESS_STATIC, uploadW, uploadH);
  if (!sdlTex) {
    outError =
        std::string("Preview texture allocation failed: ") + SDL_GetError();
    return false;
  }

  const size_t uploadCount =
      static_cast<size_t>(uploadW) * static_cast<size_t>(uploadH);
  std::vector<uint8_t> rgba(uploadCount * 4);

  if (uploadW == texture->width && uploadH == texture->height) {
    for (size_t i = 0; i < uploadCount; ++i) {
      if (hdr) {
        const float4 &p = texture->float_pixels[i];
        rgba[i * 4 + 0] = toneMapChannel(p.x);
        rgba[i * 4 + 1] = toneMapChannel(p.y);
        rgba[i * 4 + 2] = toneMapChannel(p.z);
        const float a = std::isfinite(p.w) ? std::clamp(p.w, 0.0f, 1.0f) : 1.0f;
        rgba[i * 4 + 3] = static_cast<uint8_t>(a * 255.0f + 0.5f);
      } else {
        const CompactVec4 &p = texture->pixels[i];
        rgba[i * 4 + 0] = p.r;
        rgba[i * 4 + 1] = p.g;
        rgba[i * 4 + 2] = p.b;
        rgba[i * 4 + 3] = p.a;
      }
    }
  } else {
    for (int y = 0; y < uploadH; ++y) {
      const int sy = (std::min)(texture->height - 1,
                                static_cast<int>((static_cast<long long>(y) *
                                                  texture->height) /
                                                 uploadH));
      for (int x = 0; x < uploadW; ++x) {
        const int sx = (std::min)(texture->width - 1,
                                  static_cast<int>((static_cast<long long>(x) *
                                                    texture->width) /
                                                   uploadW));
        const size_t srcIdx = static_cast<size_t>(sy) * texture->width + sx;
        const size_t dstIdx = static_cast<size_t>(y) * uploadW + x;
        if (hdr) {
          const float4 &p = texture->float_pixels[srcIdx];
          rgba[dstIdx * 4 + 0] = toneMapChannel(p.x);
          rgba[dstIdx * 4 + 1] = toneMapChannel(p.y);
          rgba[dstIdx * 4 + 2] = toneMapChannel(p.z);
          const float a =
              std::isfinite(p.w) ? std::clamp(p.w, 0.0f, 1.0f) : 1.0f;
          rgba[dstIdx * 4 + 3] = static_cast<uint8_t>(a * 255.0f + 0.5f);
        } else {
          const CompactVec4 &p = texture->pixels[srcIdx];
          rgba[dstIdx * 4 + 0] = p.r;
          rgba[dstIdx * 4 + 1] = p.g;
          rgba[dstIdx * 4 + 2] = p.b;
          rgba[dstIdx * 4 + 3] = p.a;
        }
      }
    }
  }

  if (SDL_UpdateTexture(sdlTex, nullptr, rgba.data(), uploadW * 4) != 0) {
    outError = std::string("Preview texture upload failed: ") + SDL_GetError();
    SDL_DestroyTexture(sdlTex);
    return false;
  }

  SDL_SetTextureBlendMode(sdlTex, SDL_BLENDMODE_BLEND);

  entry.sdl_texture = sdlTex;
  entry.owner = renderer;
  entry.source = texture;
  entry.source_uid = texture->m_uid;
  entry.width = texture->width;
  entry.height = texture->height;
  entry.hdr_format = hdr;
  entry.has_alpha = texture->has_alpha;

  outError.clear();
  return true;
}

void drawEmptyBox(float requestedHeight, const char *message,
                  const Theme &theme) {
  const ImVec2 avail = ImGui::GetContentRegionAvail();
  const float width = (std::max)(1.0f, avail.x);
  const float height =
      requestedHeight > 0.0f
          ? (std::max)(ImGui::GetFrameHeight() * 2.0f, requestedHeight)
          : (std::max)(ImGui::GetFrameHeight() * 2.0f, avail.y);

  const ImVec2 rectMin = ImGui::GetCursorScreenPos();
  const ImVec2 rectMax(rectMin.x + width, rectMin.y + height);
  ImGui::Dummy(ImVec2(width, height));

  if (!ImGui::IsRectVisible(rectMin, rectMax)) {
    return;
  }

  ImDrawList *drawList = ImGui::GetWindowDrawList();
  drawList->AddRectFilled(rectMin, rectMax,
                          ImGui::GetColorU32(theme.colors.surface),
                          theme.style.frameRounding);
  drawList->AddRect(rectMin, rectMax, ImGui::GetColorU32(theme.colors.border),
                    theme.style.frameRounding);

  if (message && message[0] != '\0') {
    const float fontSize = ImGui::GetFontSize();
    const float wrapWidth =
        (std::max)(fontSize * 4.0f, width - fontSize * 2.0f);
    const ImVec2 textSize =
        ImGui::CalcTextSize(message, nullptr, false, wrapWidth);
    const ImVec2 textPos(rectMin.x + (width - textSize.x) * 0.5f,
                         rectMin.y + (height - textSize.y) * 0.5f);
    drawList->PushClipRect(rectMin, rectMax, true);
    drawList->AddText(ImGui::GetFont(), fontSize, textPos,
                      ImGui::GetColorU32(theme.colors.textMuted), message,
                      nullptr, wrapWidth);
    drawList->PopClipRect();
  }
}

void drawMetadataBadge(const Texture &texture, const Theme &theme) {
  const float fontSize = ImGui::GetFontSize();
  const float padX = fontSize * 0.45f;
  const float gap = fontSize * 0.30f;
  const float rowH = ImGui::GetFrameHeight();

  char resText[64];
  std::snprintf(resText, sizeof(resText), "%d \xC3\x97 %d px", texture.width,
                texture.height);
  const char *fmtText = texture.is_hdr ? "HDR" : "LDR";

  const ImVec2 resSize = ImGui::CalcTextSize(resText);
  const ImVec2 fmtSize = ImGui::CalcTextSize(fmtText);

  const float resBoxW = resSize.x + padX * 2.0f;
  const float fmtBoxW = fmtSize.x + padX * 2.0f;
  const float totalW = resBoxW + gap + fmtBoxW;

  const ImVec2 start = ImGui::GetCursorScreenPos();
  ImGui::Dummy(ImVec2(totalW, rowH));
  ImDrawList *drawList = ImGui::GetWindowDrawList();

  // Resolution pill
  const ImVec2 resMin(start.x, start.y);
  const ImVec2 resMax(start.x + resBoxW, start.y + rowH);
  drawList->AddRectFilled(resMin, resMax,
                          ImGui::GetColorU32(theme.colors.surface),
                          theme.style.frameRounding);
  drawList->AddRect(resMin, resMax, ImGui::GetColorU32(theme.colors.border),
                    theme.style.frameRounding);
  drawList->AddText(
      ImVec2(resMin.x + padX, resMin.y + (rowH - resSize.y) * 0.5f),
      ImGui::GetColorU32(theme.colors.textMuted), resText);

  // Format pill (HDR / LDR)
  const ImVec2 fmtMin(resMax.x + gap, start.y);
  const ImVec2 fmtMax(fmtMin.x + fmtBoxW, start.y + rowH);
  const ImVec4 fmtBg =
      texture.is_hdr
          ? lerpColor(theme.colors.surface, theme.colors.accent, 0.28f)
          : lerpColor(theme.colors.surface, theme.colors.primary, 0.40f);
  const ImVec4 fmtTextCol =
      texture.is_hdr ? theme.colors.accent : theme.colors.text;

  drawList->AddRectFilled(fmtMin, fmtMax, ImGui::GetColorU32(fmtBg),
                          theme.style.frameRounding);
  drawList->AddRect(fmtMin, fmtMax,
                    ImGui::GetColorU32(withAlpha(fmtTextCol, 0.35f)),
                    theme.style.frameRounding);
  drawList->AddText(
      ImVec2(fmtMin.x + padX, fmtMin.y + (rowH - fmtSize.y) * 0.5f),
      ImGui::GetColorU32(fmtTextCol), fmtText);
}

bool drawActionButton(const char *label, const ImVec2 &size, bool danger,
                      bool enabled, const Theme &theme) {
  ImGui::BeginDisabled(!enabled);
  const ImVec4 base =
      danger ? lerpColor(theme.colors.surface, theme.colors.error, 0.25f)
             : theme.colors.primary;
  const ImVec4 hover =
      danger ? lerpColor(theme.colors.surface, theme.colors.error, 0.45f)
             : lerpColor(theme.colors.primary, theme.colors.text, 0.14f);
  const ImVec4 active =
      danger ? lerpColor(theme.colors.surface, theme.colors.error, 0.65f)
             : lerpColor(theme.colors.primary, theme.colors.accent, 0.30f);

  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, theme.style.frameRounding);
  ImGui::PushStyleColor(ImGuiCol_Button, base);
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, active);
  ImGui::PushStyleColor(ImGuiCol_Text, theme.colors.text);
  const bool clicked = ImGui::Button(label, size);
  ImGui::PopStyleColor(4);
  ImGui::PopStyleVar();
  ImGui::EndDisabled();
  return clicked && enabled;
}

} // namespace

Actions draw(const char *id, const std::shared_ptr<Texture> &texture,
             Canvas2D::State &canvasState, const Options &options) {
  Actions actions;
  const char *safeId = (id && id[0] != '\0') ? id : "##image_preview";
  const Theme &theme = ThemeManager::instance().current();

  ImGui::PushID(safeId);

  const bool hasTexture = texture && texture->width > 0 && texture->height > 0;
  if (!hasTexture) {
    release(safeId);
    drawEmptyBox(options.height, options.empty_message, theme);
  } else {
    CachedTexture &entry = g_cache[safeId];
    bool textureChanged = false;
    std::string uploadError;
    const bool uploaded =
        ensureUploaded(texture, entry, textureChanged, uploadError);
    if (textureChanged) {
      canvasState.initialized = false;
    }

    const float fontSize = ImGui::GetFontSize();
    const float fitPad = fontSize * 1.1f;
    const float availW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float targetH =
        options.height > 0.0f
            ? (std::max)(1.0f, options.height)
            : (std::max)(1.0f, ImGui::GetContentRegionAvail().y);
    const float fitAvailW = (std::max)(1.0f, availW - fitPad * 2.0f);
    const float fitAvailH = (std::max)(1.0f, targetH - fitPad * 2.0f);
    const float expectedFitZoom =
        (std::min)(fitAvailW / static_cast<float>(texture->width),
                   fitAvailH / static_cast<float>(texture->height));
    if (!canvasState.initialized && expectedFitZoom < canvasState.min_zoom) {
      canvasState.min_zoom = (std::max)(0.005f, expectedFitZoom * 0.5f);
    }

    const float halfW = static_cast<float>(texture->width) * 0.5f;
    const float halfH = static_cast<float>(texture->height) * 0.5f;

    Canvas2D::Options canvasOpts;
    canvasOpts.height = options.height;
    canvasOpts.grid_step = 64.0f;
    canvasOpts.has_content_bounds = true;
    canvasOpts.content_min = ImVec2(-halfW, -halfH);
    canvasOpts.content_max = ImVec2(halfW, halfH);
    canvasOpts.fit_padding = fitPad;

    Canvas2D::View view;
    if (Canvas2D::begin("##canvas", canvasState, view, canvasOpts)) {
      const ImVec2 imgMin = view.worldToScreen(ImVec2(-halfW, -halfH));
      const ImVec2 imgMax = view.worldToScreen(ImVec2(halfW, halfH));

      if (uploaded && entry.sdl_texture) {
        if (options.show_checkerboard) {
          Canvas2D::drawCheckerboard(view.draw_list, imgMin, imgMax,
                                     fontSize * 0.70f);
        }

        const ImU32 tintCol = ImGui::GetColorU32(
            ImVec4(1.0f, 1.0f, 1.0f, std::clamp(options.opacity, 0.0f, 1.0f)));
        view.draw_list->AddImage((ImTextureID)(intptr_t)entry.sdl_texture,
                                 imgMin, imgMax, ImVec2(0.0f, 0.0f),
                                 ImVec2(1.0f, 1.0f), tintCol);
        view.draw_list->AddRect(imgMin, imgMax,
                                ImGui::GetColorU32(theme.colors.border));
      } else if (!uploadError.empty()) {
        const float wrapW =
            (std::max)(fontSize * 4.0f, view.size.x - fontSize * 2.0f);
        const ImVec2 errSize =
            ImGui::CalcTextSize(uploadError.c_str(), nullptr, false, wrapW);
        const ImVec2 errPos(view.rect_min.x + (view.size.x - errSize.x) * 0.5f,
                            view.rect_min.y + (view.size.y - errSize.y) * 0.5f);
        view.draw_list->AddText(ImGui::GetFont(), fontSize, errPos,
                                ImGui::GetColorU32(theme.colors.error),
                                uploadError.c_str(), nullptr, wrapW);
      }

      Canvas2D::end();
    }
  }

  const bool showMetadata = options.show_metadata && hasTexture;
  const bool showReplace =
      options.replace_label != nullptr && options.replace_label[0] != '\0';
  const bool showClear =
      options.clear_label != nullptr && options.clear_label[0] != '\0';

  if (showMetadata || showReplace || showClear) {
    const ImGuiStyle &style = ImGui::GetStyle();
    const float rowAvail = ImGui::GetContentRegionAvail().x;
    const float btnH = ImGui::GetFrameHeight();
    const float padX = style.FramePadding.x * 2.0f;

    const float replaceW =
        showReplace ? (ImGui::CalcTextSize(options.replace_label).x + padX)
                    : 0.0f;
    const float clearW =
        showClear ? (ImGui::CalcTextSize(options.clear_label).x + padX) : 0.0f;
    const float actionsW =
        (showReplace ? replaceW : 0.0f) +
        ((showReplace && showClear) ? style.ItemSpacing.x : 0.0f) +
        (showClear ? clearW : 0.0f);

    if (showMetadata) {
      drawMetadataBadge(*texture, theme);
    }

    if (showReplace || showClear) {
      if (showMetadata) {
        const float metaWidth = ImGui::GetItemRectSize().x;
        const float remainingOnLine =
            rowAvail - metaWidth - style.ItemSpacing.x;
        if (remainingOnLine >= actionsW) {
          ImGui::SameLine();
          if (remainingOnLine > actionsW) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() +
                                 (remainingOnLine - actionsW));
          }
        }
      } else if (rowAvail > actionsW) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (rowAvail - actionsW));
      }

      if (showReplace) {
        actions.replace_clicked = drawActionButton(
            options.replace_label, ImVec2(replaceW, btnH), false, true, theme);
        if (showClear) {
          ImGui::SameLine();
        }
      }
      if (showClear) {
        actions.clear_clicked = drawActionButton(
            options.clear_label, ImVec2(clearW, btnH), true, hasTexture, theme);
      }
    }
  }

  ImGui::PopID();
  return actions;
}

void release(const char *id) {
  if (!id || id[0] == '\0') {
    return;
  }
  auto it = g_cache.find(id);
  if (it != g_cache.end()) {
    destroyEntry(it->second);
    g_cache.erase(it);
  }
}

void releaseAll() {
  for (auto &kv : g_cache) {
    destroyEntry(kv.second);
  }
  g_cache.clear();
}

} // namespace UI::ImagePreview
