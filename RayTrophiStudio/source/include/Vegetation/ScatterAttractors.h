#pragma once

#include "Fauna/FaunaTypes.h"
#include "LiveWorld/ChangeLedger.h"
#include "Water/WaterShoreField.h"
#include <unordered_map>
#include <vector>

namespace Vegetation {

class ScatterAttractors {
  public:
    // Call clear + add on placement/source changes only, never for wind animation.
    // One local landing height per source slot. Negative means not a flower.
    void clear();
    template<class Group>
    void addGroup(const Group& group, std::span<const float> heights,
                  Fauna::AttractorKind kind = Fauna::AttractorKind::Flower) {
        if (group.transient) return;
        for (float h : heights) {
            if (h >= 0) published_ |= Fauna::kindBit(kind);
        }
        dirty_ = true;
        const auto& rest = group.initial_instances.size() == group.instances.size()
            ? group.initial_instances : group.instances;
        for (size_t i = 0; i < rest.size() && i < group.scatter.keys.size(); ++i) {
            const auto& t = rest[i];
            const auto slot = static_cast<size_t>(t.source_index);
            if (slot >= heights.size() || heights[slot] < 0) continue;
            Fauna::Attractor point;
            point.key = group.scatter.keys[i];
            point.at = t.position;
            point.at.y += heights[slot] * t.scale.y;
            point.kind = kind;
            insert(point);
        }
    }

    void addShore(const Water::ShoreFieldData& field, uint64_t source);
    bool update(const Fauna::Viewer& viewer, const LiveWorld::ChangeLedger& ledger,
                const LiveWorld::ClockSample& clock, bool flowering);
    std::span<const Fauna::Attractor> points() const { return points_; }
    uint32_t known_attractors = 0;
    uint64_t attractor_revision = 0;
    uint64_t visits = 0;

  private:
    void insert(const Fauna::Attractor& point);
    std::unordered_map<uint64_t, std::vector<Fauna::Attractor>> cells_;
    std::vector<Fauna::Attractor> points_, scratch_;
    std::vector<uint64_t> sources_;
    uint32_t published_ = 0;
    uint64_t season_ = 0;
    bool dirty_ = true, flowering_ = false;
    Fauna::Viewer viewer_;
    const LiveWorld::ChangeLedger* ledger_ = nullptr;
    uint64_t revision_ = 0;
    double last_ = 0, next_ = -1;
};

} // namespace Vegetation
