#pragma once

#include "InstanceGroup.h"
#include <algorithm>

namespace ScatterLod {

// Source identity survives RTP and Player loads. A mixed group must never
// authorize component thinning for its rigid sources just because one is a tree.
inline bool foliageSource(const InstanceGroup& group) {
    if (group.transient) {
        return false;
    }
    if (group.wind_settings.enabled) {
        return true;
    }
    return !group.sources.empty() &&
           std::all_of(group.sources.begin(), group.sources.end(), [](const ScatterSource& src) {
               return src.asset_relative_path.empty() && src.asset_id.size() > 6 &&
                      src.asset_id.rfind("plant:", 0) == 0 && !src.flat_meshes.empty();
           });
}

} // namespace ScatterLod
