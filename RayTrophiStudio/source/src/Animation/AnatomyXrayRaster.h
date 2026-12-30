#pragma once
#include <cstdint>
#include <string_view>

// Reserved internal clone names. The flag rides the existing material word;
// only Material/RayFusion raster shaders interpret it. RT opacity is unchanged.
namespace AnatomyXrayRaster {
inline constexpr uint32_t coverageFlag = 1u << 27u;
inline bool isClone(std::string_view name) {
    return name.ends_with("__Anatomy_skin_material__Xray") ||
           name.ends_with("__Anatomy_muscle_material__Xray");
}
}
