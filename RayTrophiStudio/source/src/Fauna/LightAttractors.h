#pragma once
#include "Fauna/FaunaTypes.h"
#include <map>
#include <memory>
#include <vector>

class Light;
namespace Fauna {
// One publisher per scene. Do not retain the scene's lights or use their display names.
class LightAttractors {
  public:
    bool update(std::span<const std::shared_ptr<Light>> lights);
    std::span<const Attractor> points() const { return points_; }
    // Inactive entries for removals at the last revision, separate so an empty
    // scene publishes zero points even immediately after deleting its last light.
    std::span<const Attractor> removed() const { return removed_; }
    static constexpr uint32_t known_attractors = kindBit(AttractorKind::Light);
    uint64_t revision() const { return revision_; }

  private:
    struct Slot {
        LiveWorld::EntityKey key;
        uint64_t seen = 0;
        size_t index = SIZE_MAX;
    };
    using Owner = std::weak_ptr<Light>;
    std::map<Owner, Slot, std::owner_less<>> slots_;
    std::vector<Attractor> points_, removed_;
    uint32_t next_ = 0;
    uint64_t revision_ = 0, pass_ = 0;
};
} // namespace Fauna
