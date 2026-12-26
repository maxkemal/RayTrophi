#include "LightAttractors.h"
#include "Light.h"
#include <algorithm>
#include <cmath>

namespace Fauna {
bool LightAttractors::update(std::span<const std::shared_ptr<Light>> lights) {
    ++pass_;
    bool changed = false;
    auto mark = [&] {
        if (!changed) removed_.clear();
        changed = true;
    };
    for (const auto& light : lights) {
        if (!light || light->type() == LightType::Directional) continue;
        const auto& p = light->position;
        if (!(std::abs(p.x) <= 1e10f && std::abs(p.y) <= 1e10f && std::abs(p.z) <= 1e10f)) continue;
        auto it = slots_.find(light);
        if (it == slots_.end()) {
            Slot slot;
            slot.key = {LiveWorld::sourceId("fauna.local-light"), LiveWorld::cellAt(p.x,p.z), next_++};
            it = slots_.emplace(Owner(light),slot).first;
        }
        auto& slot = it->second;
        if (slot.seen == pass_) continue;
        slot.seen = pass_;
        if (slot.index == SIZE_MAX) {
            mark();
            slot.index = points_.size();
            auto& a = points_.emplace_back();
            a.key = slot.key;
            a.kind = AttractorKind::Light;
            a.capacity = 0;
        }
        auto& a = points_[slot.index];
        const auto& c = light->color;
        const float power = light->intensity * (std::max)({c.x,c.y,c.z});
        const bool active = light->visible && light->intensity > 0 && std::isfinite(power) && power > 0;
        const float strength = active ? power / (power + 1.0f) : 0.f;
        if (a.active != active || a.strength != strength ||
            a.at.x != p.x || a.at.y != p.y || a.at.z != p.z) {
            mark();
            a.active = active;
            a.strength = strength;
            a.at = p;
        }
    }

    bool compact = false;
    for (auto it = slots_.begin(); it != slots_.end();) {
        auto& slot = it->second;
        if (slot.seen != pass_ && slot.index != SIZE_MAX) {
            mark();
            auto& a = points_[slot.index];
            a.active = false;
            a.strength = 0;
            removed_.push_back(a);
            a.key = {};
            slot.index = SIZE_MAX;
            compact = true;
        }
        if (it->first.expired()) it = slots_.erase(it);
        else ++it;
    }
    if (compact) {
        // Keep insertion order independent of pointer addresses.
        std::erase_if(points_, [](const Attractor& a) { return !a.key.valid(); });
        std::sort(points_.begin(), points_.end(), [](const Attractor& a, const Attractor& b) {
            return a.key.candidate < b.key.candidate;
        });
        for (auto& [owner,slot] : slots_) {
            if (slot.index == SIZE_MAX) continue;
            const auto found = std::lower_bound(points_.begin(), points_.end(), slot.key.candidate,
                [](const Attractor& a, uint32_t id) { return a.key.candidate < id; });
            slot.index = static_cast<size_t>(found - points_.begin());
        }
    }
    if (changed) ++revision_;
    return changed;
}
} // namespace Fauna
