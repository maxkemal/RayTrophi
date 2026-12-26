#pragma once
#include "LiveWorld/Environment.h"
#include "LiveWorld/EntityKey.h"
#include "Vegetation/PlantSeason.h"
#include <string>
#include <unordered_set>
#include <vector>

namespace Vegetation {
// One simulation-thread writer before visibility update and fauna queries.
// Curves are sampled at day boundaries. No authored transforms are changed.
class FloweringState {
  public:
    struct Values { float flower,leaf; };
    struct Source {
        std::string species;
        bool flowers=false;
        std::vector<LiveWorld::EntityKey> keys;
        Values values{1,1};
    };
    static Values evaluate(std::string_view species,float year) {
        const int day=1+(std::min)(364,int(365*(year-std::floor(year))));
        auto profile=Season::profileFor(species);
        auto leaves=Season::evaluate(species,day);
        const int start=profile.emerge, end=profile.fallStart;
        double bloom=Season::ramp(day,start,(std::min)(start+14,end))
                    *(1-Season::ramp(day,(std::max)(start,end-14),end));
        return {float(bloom),float(leaves.leafFrac)};
    }
    void replace(std::vector<Source> sources) {
        sources_=std::move(sources);
        dirty_=true;
    }
    bool tick(const LiveWorld::ClockSample& c) {
        if (!std::isfinite(c.seconds) || !std::isfinite(c.year_fraction)) return false;
        double second=std::floor(c.seconds);
        if (!dirty_ && second==second_ && !c.jumped) return false;
        second_=second;
        bool diff=dirty_;
        for (auto& source:sources_) {
            auto v=evaluate(source.species,c.year_fraction);
            diff |= v.flower!=source.values.flower || v.leaf!=source.values.leaf;
            source.values=v;
        }
        if (!diff) return false;
        dirty_=false;
        Hidden next;
        for (const auto& source:sources_) {
            float density=source.flowers ? source.values.flower : source.values.leaf;
            if (density>=1) continue;
            for (const auto& key:source.keys)
                if (key.valid() && LiveWorld::random01(0,key,73)>=density) next.insert(key);
        }
        if (next==hidden_) return false;
        hidden_.swap(next);
        ++revision_;
        return true;
    }
    const auto& sources() const {return sources_;}
    const auto& hidden() const {return hidden_;}
    bool shown(const LiveWorld::EntityKey& k) const {return !hidden_.contains(k);}
    uint64_t revision() const {return revision_;}
  private:
    using Hidden=std::unordered_set<LiveWorld::EntityKey,LiveWorld::EntityKeyHash>;
    Hidden hidden_;
    std::vector<Source> sources_;
    double second_=-1;
    uint64_t revision_=0;
    bool dirty_=true;
};

inline FloweringState& floweringState() {
    static FloweringState state;
    return state;
}
} // namespace Vegetation
