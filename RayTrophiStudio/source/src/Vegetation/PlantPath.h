#pragma once
#include "Vegetation/VegetationBuild.h"
#include <array>

namespace Vegetation {
inline constexpr auto kIvyVersion = "landscape-ivy-v1";
inline constexpr auto kHedgeVersion = "landscape-hedge-v1";
inline constexpr auto kPrivetVersion = "landscape-privet-v1";
inline constexpr auto kRoseVersion = "landscape-rose-v1";
inline constexpr auto kBorderVersion = "landscape-border-v1";

struct PathParams {
    enum class Detail { Low, High };
    Detail detail = Detail::High;
    unsigned seed = 42;
    bool ivy = false;
    enum class Row { None, Privet, Rose, Mixed };
    Row row = Row::None;
    float variation = .15f;
    float scatterWidth = .08f;
    float scale = 1.f;
    std::array<float, 3> tint{1.f, 1.f, 1.f};
    std::array<std::string, 3> sources{"Lavender", "Daisy", "Short Meadow"};
    float width = .65f;
    float height = 1.1f;
    float spacing = .12f;
    float offset = .02f;
    float leafSize = .065f;
    std::array<float, 3> leafColor{.035f, .135f, .018f};
    std::array<float, 3> tipColor{.19f, .35f, .055f};
    std::vector<std::array<float, 6>> path;
};

PathParams pathPreset(bool ivy);
PathParams rowPreset(PathParams::Row row);
BuildResult buildPlantRow(const PathParams& p);
std::string validatePath(const PathParams& p);
BuildResult buildPath(const PathParams& p);
}
