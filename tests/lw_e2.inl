#include "Api/EcosystemWhy.h"
#include "Api/RtApiFauna.h"
#include "Fauna/AnimalHost.h"
#include "LiveWorld/WorldState.h"

LiveWorld::WorldState& LiveWorld::worldState(){static WorldState w;return w;}
static bool animalsOn=true;
Fauna::AnimalSettings Fauna::animalSettings() noexcept {AnimalSettings s;s.enabled=animalsOn;return s;}
rtapi::Result rtapi::faunaSample(const Json& p,Json& out) {
    Json row={{"id","test.fly"},{"total",.2},{"reason","present"},{"hour",1},{"season",1},
              {"temperature",.8},{"rain",.2},{"wind",1},{"attractor",1},{"water",1}};
    out={{"species",Json::array({row})}};
    return Result::success();
}
struct Land final:Habitat {
    HabitatSample sample(const Vec3& at,const ClockSample&) const override {
        HabitatSample s;s.walkable=Reading::of(at.x<0?0:1);return s;
    }
    Place find(Resource r,const Vec3&,float,const ClockSample&) const override {
        Place p;p.known=true;p.found=r!=Resource::Browse;p.amount=p.found?1.f:0.f;return p;
    }
    uint64_t revision()const override{return 1;}
};
static void checkWhy(Json p){
    auto reply=ipc("why",p);
    if(reply.contains("__error"))std::puts(reply.dump().c_str());
    check(reply["animals"].size()>=2 && reply["animals"][0]["total"].is_null() &&
          reply["animals"][0]["reason"]=="unknown","E2 unknown");
    rtapi::setEcosystemHabitatReader([]()->const Habitat*{static Land land;return &land;});
    reply=ipc("why",p);
    check(reply["insects"][0]["reason"]=="rain" && reply["reason"]=="slope","E2 weakest");
    bool deer=false,hare=false;
    for(auto& a:reply["animals"]){
        if(a["id"]=="animal.red_deer")deer=a["total"]==0 && a["reason"]=="browse";
        if(a["id"]=="animal.hare")hare=a["total"]==1;
    }
    check(deer && hare,"E2 diet");
    animalsOn=false;
    check(ipc("why",p)["animals"][0]["reason"]=="disabled","E2 disabled");
    animalsOn=true;
    p["at"][0]=-1;
    check(ipc("why",p)["animals"][0]["reason"]=="walkable","E2 point");
}
