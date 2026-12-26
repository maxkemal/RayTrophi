#pragma once
#include "UsdCameraLights.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace StudioUsd {
std::string activeDensityGrid(const std::string& file, const std::string& requested);

struct HairCurves {
    std::string name;
    std::vector<int> counts;
    std::vector<std::array<float, 3>> points;
    std::vector<float> widths; // World-space diameters in metres.
    std::array<float, 3> color{.15f, .08f, .04f};
};

struct DensityVolume {
    std::string name, grid = "density";
    std::array<float, 16> placement{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    std::vector<uint8_t> bytes;
    float densityScale = 1;
    bool cloudSnapshot = false;
};

struct NaturalAssets : CameraLights {
    std::vector<HairCurves> hair;
    std::vector<DensityVolume> volumes;
    std::string cloudSettings;
    uint64_t strands = 0, hairPoints = 0, volumeBytes = 0;
};
}
