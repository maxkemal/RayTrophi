#pragma once

#include "Api/RtApiResult.h"
#include "Backend/RestirGiTypes.h"
#include <optional>

namespace rtapi {

VulkanRT::RestirGiSettings restirGiSettings();
void applyRestirGiSettings(const VulkanRT::RestirGiSettings& settings);
Result setRestirGi(std::optional<bool> enabled,
                   std::optional<int> temporal_m_max = std::nullopt,
                   std::optional<int> spatial_samples = std::nullopt,
                   std::optional<bool> visibility_ray = std::nullopt);
VulkanRT::RestirGiStats restirGiStats(bool synchronize = true);
void drawRestirGiControls();

} // namespace rtapi
