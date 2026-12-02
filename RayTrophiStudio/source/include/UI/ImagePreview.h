// SPDX-License-Identifier: MIT
#pragma once

#include "UI/Canvas2D.h"
#include <memory>

class Texture;

namespace UI::ImagePreview {

struct Actions {
    bool replace_clicked = false;
    bool clear_clicked = false;
};

struct Options {
    float height = 220.0f;
    float opacity = 1.0f;
    bool show_metadata = true;
    bool show_checkerboard = true;
    const char* replace_label = nullptr;
    const char* clear_label = nullptr;
    const char* empty_message = "No image selected";
};

Actions draw(const char* id, const std::shared_ptr<Texture>& texture,
             Canvas2D::State& canvasState, const Options& options = {});

void release(const char* id);
void releaseAll();

} // namespace UI::ImagePreview
