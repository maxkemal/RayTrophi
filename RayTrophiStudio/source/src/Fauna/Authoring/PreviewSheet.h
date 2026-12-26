#pragma once

#include "AuthorPreview.h"

#include <string>

namespace Fauna::Authoring {

// Produces a deterministic 512x512 PNG: front, side, top and a walk pose.
bool previewSheet(const Draft& draft, unsigned level, const std::string& clip,
                  unsigned frame, std::string& pngBase64, std::string& error);

} // namespace Fauna::Authoring
