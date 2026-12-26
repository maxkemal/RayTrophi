#include "Api/RtApiEcosystem.h"
#include "EcosystemWhy.h"
#include "../Vegetation/BiomeRules.h"
#include <cmath>
#include <climits>

namespace rtapi {
using Json=nlohmann::json;
namespace {
Result propose(const Json& p,Json& out,bool apply) {
    using namespace Vegetation::Biome;
    if (!p.is_object()) return Result::fail("params: expected object");
    for (const auto& [k,v]:p.items())
        if (k!="at" && k!="species" && k!="group_id") return Result::fail(k+": unknown field");
    if (!p.contains("group_id") || !p["group_id"].is_number_integer() ||
        p["group_id"].get<double>()<0 || p["group_id"].get<double>()>INT_MAX)
        return Result::fail("group_id: expected non-negative integer");
    if (!p.contains("at") || !p["at"].is_array() || p["at"].size()!=3)
        return Result::fail("at: expected [x,y,z]");
    float xyz[3];
    for (int i=0;i<3;++i) {
        auto& a=p["at"][i];
        if (!a.is_number() || !(std::abs(a.get<double>())<=1e10))
            return Result::fail("at["+std::to_string(i)+"]: invalid coordinate");
        xyz[i]=a.get<float>();
    }
    const Profile* profile=nullptr;
    if (p.contains("species") && p["species"].is_string())
        for (const auto& candidate:profiles) if (p["species"]==candidate.id) profile=&candidate;
    if (!profile) return Result::fail("species: expected grass, oak or pine");
    Target target;
    LiveWorld::EnvironmentSample s;
    if (!inspect(p["group_id"].get<int>(),Vec3(xyz[0],xyz[1],xyz[2]),target,s))
        return Result::fail("group_id: persistent scatter group required");
    auto value=evaluate(*profile,s,target.count);
    Json missing=Json::array(),factors=Json::object();
    for (unsigned i=0;i<4;++i) {
        if (value.missing & (1u<<i)) missing.push_back(channels[i]);
        else factors[channels[i]]=value.factors[i];
    }
    bool change=apply && value.count!=target.count;
    if (change && !commit(target,value.count)) return Result::fail("group_id: stale group or unavailable undo history");
    out={{"species",profile->id},{"group_id",target.group},{"target_count",target.count},
         {"proposed_count",value.count},{"multiplier",value.multiplier},{"reason",value.reason},
         {"unknown_channels",missing},{"factors",factors},{"applied",change}};
    return Result::success();
}
}
Result ecosystemPreview(const Json& p,Json& out){return propose(p,out,false);}
Result ecosystemWhy(const Json& p,Json& out){
    Json proposal;
    if (auto r=propose(p,proposal,false); !r) return r;
    if (auto r=explainFauna(p.at("at"),proposal); !r) return r;
    out=std::move(proposal);
    return Result::success();
}
Result ecosystemApply(const Json& p,Json& out){return propose(p,out,true);}
} // namespace rtapi
