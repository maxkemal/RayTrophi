#pragma once

#include "json.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace Game {

struct DynamicTextureFrames {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> pixels;
    std::vector<double> ends;

    std::size_t frameBytes() const {
        return static_cast<std::size_t>(width) * height * 4;
    }

    std::size_t frameAt(double seconds, bool loop) const;
};

bool validateFrameSource(nlohmann::json& spec, std::string& error);
bool loadFrameSource(const nlohmann::json& spec, std::size_t remainingBytes,
                     DynamicTextureFrames& output, std::string& error);
} // namespace Game
