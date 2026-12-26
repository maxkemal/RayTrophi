#pragma once
#include "CreatureModelGpu.h"
#include "InsectDetail.h"
#include "../FaunaHost.h"
#include <unordered_set>

namespace Fauna::Render {
inline uint64_t insectId(const Pose& p) {
    return LiveWorld::hashKey(p.key) * 4u + 3u;
}

inline bool hasModelInsects() {
    const auto f = drawFrame();
    for (const auto& p : f.poses) {
        if (p.species < f.species.size() && f.species[p.species].modelSpec) return true;
    }
    return false;
}

// The post-trace stamp pass skips submitted geometry and subpixel insects.
inline std::unordered_map<VkDevice, std::unordered_set<uint64_t>> tracedInsects;

template<class Visible, class Submit>
void insectModels(InsectDetail& history, DrawFrame f, VkDevice device, VkPhysicalDevice physical,
                  Vec3 eye, float pixels, Visible visible, Submit submit) {
    history.visible.clear();
    for (unsigned n = 0; n < f.poses.size(); ++n) {
        const auto& p = f.poses[n];
        if (p.species >= f.species.size() || !f.species[p.species].modelSpec || p.scale <= 0) continue;
        const auto& look = f.species[p.species].look;
        const float span = p.scale * (std::max)(2 * look.wing_length_m, look.body_length_m);
        if (!visible(p.at, span)) continue;
        const float px = pixels * span / (std::max)((p.at - eye).length(), 0.001f);
        history.add(insectId(p), n, px);
    }
    history.finish();
    bool prepared = false;
    for (const auto& c : history.visible) {
        if (c.level == InsectDetail::stamp) continue;
        if (!prepared) {
            prepareModels(device, physical);
            prepared = true;
        }
        const auto& p = f.poses[c.index];
        CreatureMotion motion;
        motion.kind = CreatureKind::Insect;
        motion.wingCycles = p.wing_phase / 6.283185307f;
        motion.initialPhase = float(c.id >> 48) / 65536.f;
        Vec3 up = p.surfaceUp;
        switch (p.activity) {
        case InsectActivity::Idle: motion.insect = Clip::Idle; break;
        case InsectActivity::Rest: motion.insect = Clip::Rest; break;
        case InsectActivity::Feeding: motion.insect = Clip::Graze; break;
        case InsectActivity::Startled:
        case InsectActivity::Flight:
            motion.insect = p.activity == InsectActivity::Startled ? Clip::Alert : Clip::Fly;
            up = flightUp(p.yaw, p.pitch);
            break;
        }
        ModelDraw draw;
        if (modelDraw(device, f.species[p.species].modelSpec, c.id, p.at, p.scale,
                      up, p.yaw, motion, draw)) {
            submit(c, draw);
        }
    }
}
} // namespace Fauna::Render
