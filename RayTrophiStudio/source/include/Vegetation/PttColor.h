#pragma once
// Linear working-space colour with sRGB hex input.
// Ported from three.js 0.187.0 src/math/{Color,ColorManagement}.js
// (MIT, Copyright (c) 2010-2026 three.js authors). Texts: assets/licenses/threejs.

#include "Vegetation/PttMath.h"

#include <string_view>

namespace Vegetation::Ptt {

// three.js uses these rounded constants; the exact sRGB curve would not match.
inline double srgbToLinear(double c) {
    return c < 0.04045 ? c * 0.0773993808 : std::pow(c * 0.9478672986 + 0.0521327014, 2.4);
}
inline double linearToSrgb(double c) {
    return c < 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 0.41666) - 0.055;
}

struct Color {
    double r = 1.0, g = 1.0, b = 1.0;

    Color& setRGB(double nr, double ng, double nb) { r = nr; g = ng; b = nb; return *this; }
    Color& multiply(const Color& c) { r *= c.r; g *= c.g; b *= c.b; return *this; }
    Color& multiplyScalar(double s) { r *= s; g *= s; b *= s; return *this; }
    Color& lerp(const Color& c, double t) {
        r += (c.r - r) * t;
        g += (c.g - g) * t;
        b += (c.b - b) * t;
        return *this;
    }
    Color& convertLinearToSRGB() {
        return setRGB(linearToSrgb(r), linearToSrgb(g), linearToSrgb(b));
    }
};

// "#rrggbb", any case.
inline bool isHexColour(std::string_view s) {
    if (s.size() != 7 || s[0] != '#') return false;
    return std::all_of(s.begin() + 1, s.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    });
}

// new THREE.Color('#rrggbb'). Recipes only hold validated strings; anything else gives white.
inline Color colorFromHex(std::string_view s) {
    Color c;
    if (!isHexColour(s)) return c;
    const auto digit = [](char ch) {
        return ch <= '9' ? ch - '0' : (ch <= 'F' ? ch - 'A' : ch - 'a') + 10;
    };
    const auto channel = [&](size_t i) { return (digit(s[i]) * 16 + digit(s[i + 1])) / 255.0; };
    return c.setRGB(srgbToLinear(channel(1)), srgbToLinear(channel(3)), srgbToLinear(channel(5)));
}

} // namespace Vegetation::Ptt
