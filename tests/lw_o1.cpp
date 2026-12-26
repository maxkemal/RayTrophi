#include "LiveWorld/WorldEventModule.h"
#include "LiveWorld/Calendar.h"
#include "Game/GameModule.h"
#include "Fauna/AnimalSceneFeed.h"
#include <iostream>
struct SceneData {};
namespace LiveWorld {
WorldState& worldState(){static WorldState w;return w;}
Vec3 eventViewer(const SceneData&){return Vec3(0);}
CalendarView view{};
CalendarView calendarView(){return view;}
}
namespace Fauna {
std::vector<AnimalPose> animals;
std::vector<AnimalSpeciesInfo> defs(1);
std::span<const AnimalPose> animalPoses() noexcept{return animals;}
std::span<const AnimalSpeciesInfo> animalSpecies() noexcept{return defs;}
}
namespace Game {
bool ModuleRegistry::registerEventType(const std::string& type,const std::string& module,std::string&){
    return events_.emplace(type,module).second;
}
bool ModuleRegistry::hasEventType(std::string_view t) const{return events_.contains(t);}
bool ModuleRegistry::registerHooks(ModuleHooks h,std::string&){hooks_.push_back(std::move(h));return true;}
}
void check(bool ok,const char* s){
    std::cout<<(ok?"PASS ":"FAIL ")<<s<<std::endl;
    if(!ok) std::exit(1);
}
int main(){
    using namespace LiveWorld;
    Game::ModuleRegistry r;
    registerWorldEvents(r);
    SceneData scene;
    auto& h=r.hooks().at(0);
    check(h.module=="living_world" && !h.optional,"O1 module");
    h.playtest_start(scene);
    Fauna::defs[0].id="deer";
    auto& a=Fauna::animals;
    a.resize(2);
    for(unsigned i=0;i<2;++i){
        a[i].key={sourceId("deer"),{0,0},i+1};
        a[i].form=Fauna::AnimalForm::Full;
        a[i].herd=17;
        a[i].at.x=70;
    }
    auto tick=[&](std::initializer_list<std::string> expected,const char* label){
        std::vector<Game::Event> events;
        h.live_tick(scene,.1f);
        h.live_tick(scene,.1f);
        Game::drainEvents(events);
        check(std::equal(events.begin(),events.end(),expected.begin(),expected.end(),
            [&](auto& e,auto& type){return e.type==type && r.hasEventType(type);}),label);
    };
    view.day=59;
    view.sun.y=-1;
    tick({},"O1 baseline");
    a[0].at.x=a[1].at.x=10;
    tick({"animal.seen","herd.approached","animal.seen"},"O1 herd");
    a[0].act=Fauna::AnimalAct::Flee;
    tick({"animal.fled"},"O1 flee");
    auto key=a[0].key;
    a.clear();
    tick({},"O1 no false death");
    worldState().ledger.record({key,ChangeKind::Removed,0,-1});
    tick({"animal.died"},"O1 death");
    worldState().ledger.record({{1,{0,0},1},ChangeKind::Removed,0,-1});
    view.sun.y=1;
    view.day=60;
    tick({"world.day_started","world.season_changed"},"O1 day and season");
    view.sun.y=-1;
    tick({"world.night_started"},"O1 night");
    auto j=h.playtest_status(scene);
    check(j["total"]==8 && j["recent"].size()==8 && j["recent"][4]["target"]=="deer","O1 playtest");
    h.playtest_stop(scene);
    tick({},"O1 no history");
    check(h.playtest_status(scene)["total"]==0,"O1 reset");
}
