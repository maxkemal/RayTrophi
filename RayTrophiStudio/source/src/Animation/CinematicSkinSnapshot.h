#pragma once
#include "Matrix4x4.h"
#include <vector>

namespace CinematicAnatomy::Runtime {
// Copy only this actor's validated slots from the palette actually used to skin.
// Missing slots invalidate the snapshot, so samples cannot reuse an old pose.
inline void snapshotSkinPalette(const std::vector<unsigned>& slots,
                                const std::vector<Matrix4x4>& global,
                                std::vector<Matrix4x4>& compact) {
    compact.clear();
    for(const auto slot:slots) {
        if(slot>=global.size()){compact.clear();return;}
        compact.push_back(global[slot]);
    }
}
}
