#pragma once

#include "Game/HudCanvas.h"

#include <charconv>
#include <cmath>
#include <string_view>

#if defined(__ANDROID__)
#include <locale>
#include <sstream>
#endif

namespace Game {

inline void applyHudAnchorOffsetDefaults(HudWidget& widget) {
    if (widget.type == "crosshair" && widget.anchor == "center") {
        widget.offset_x = 0.0f;
        widget.offset_y = 0.0f;
    }
}

inline bool parseHudComparisonNumber(std::string_view literal, double& value) {
    if (literal.empty() || literal.front() == '+') {
        return false;
    }
#if defined(__ANDROID__)
    // NDK releases without floating-point from_chars still need locale-independent parsing.
    std::istringstream stream{std::string(literal)};
    stream.imbue(std::locale::classic());
    stream >> std::noskipws >> value;
    return !stream.fail() && stream.eof() && std::isfinite(value);
#else
    const char* end = literal.data() + literal.size();
    const auto parsed = std::from_chars(literal.data(), end, value);
    return parsed.ec == std::errc() && parsed.ptr == end && std::isfinite(value);
#endif
}

} // namespace Game
