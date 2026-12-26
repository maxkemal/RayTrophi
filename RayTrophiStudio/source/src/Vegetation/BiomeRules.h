#pragma once
#include "LiveWorld/Environment.h"
#include <array>
#include <string>
#include <utility>

namespace Vegetation::Biome {
struct Profile {
    const char* id;
    float celsius, temperatureRange, moisture, moistureRange, slopeLimit, elevationLimit;
};
// Authoring presets, not measured species tolerance data.
inline constexpr Profile profiles[] = {
    {"grass",18,24,.55f,.65f,45,3000},
    {"oak",16,18,.60f,.55f,40,2200},
    {"pine",9,24,.38f,.70f,55,3800}
};
inline constexpr const char* channels[]={"temperature","moisture","slope","elevation"};
struct Proposal {
    std::array<float,4> factors{1,1,1,1};
    unsigned missing=0;
    float multiplier=1;
    int count=0;
    const char* reason="suitable";
};
Proposal evaluate(const Profile&,const LiveWorld::EnvironmentSample&,int target);

struct Target {
    int group, count;
    std::string identity;
};
// The only field this operation can change is the next procedural fill target.
template<class Group>
bool exchangeCount(Group& g,const Target& target,int& alternate) {
    if (g.transient || g.id!=target.group || g.scatter.id!=target.identity) return false;
    std::swap(g.brush_settings.target_count,alternate);
    return true;
}
bool inspect(int group,Vec3 at,Target& out,LiveWorld::EnvironmentSample& sample);
bool commit(const Target& target,int count);
} // namespace Vegetation::Biome
