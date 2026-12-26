#pragma once
#include "InsectDetail.h"
#include "Fauna/BirdWorld.h"

namespace Fauna::Render {
// Use the same pixel thresholds as insects, with an independent four-bird quota.
// Results are indexed by pose, history by persistent key (flocks can reorder).
struct BirdDetail {
    InsectDetail history;
    std::vector<unsigned> levels;

    template<class Visible>
    void select(std::span<const BirdPose> poses, std::span<const BirdSpeciesInfo> species,
                Vec3 eye, float pixels, Visible visible) {
        levels.assign(poses.size(), InsectDetail::hidden);
        history.visible.clear();
        for (unsigned i = 0; i < poses.size(); ++i) {
            const auto& p = poses[i];
            if (p.species >= species.size() || !species[p.species].modelSpec) continue;
            const float span = species[p.species].look.wingspan_m;
            if (!visible(p.at, span)) continue;
            const float distance = (std::max)((p.at - eye).length(), .001f);
            history.add(LiveWorld::hashKey(p.key), i, pixels * span / distance);
        }
        history.finish();
        for (const auto& item : history.visible) levels[item.index] = item.level;
    }
};
} // namespace Fauna::Render
