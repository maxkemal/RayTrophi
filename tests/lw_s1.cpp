#include "Vegetation/ScatterAttractors.h"
#include "Vegetation/ScatterVisibility.h"
#include <cstdio>
#include <cstdlib>
using namespace LiveWorld;
using namespace Vegetation;
void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}

struct Group {
    int id=7,dirty=0;
    bool transient=false;
    struct {std::vector<EntityKey> keys;uint64_t source()const{return 1;}uint64_t brush()const{return 2;}} scatter;
    struct Item {Vec3 position{0,0,0},scale{1};int source_index=0;};
    std::vector<Item> instances,initial_instances;
    void markTransformsDirty(){++dirty;}
};
int main(){
    auto& state=floweringState();
    auto winter=state.evaluate("American Beech",.01f);
    auto summer=state.evaluate("American Beech",.5f);
    check(winter.leaf==0 && summer.leaf==1 && winter.flower==0 && summer.flower==1 &&
          state.evaluate("Pine",0).leaf==1,"S1 curves");
    EntityKey flower{1,{0,0},0},leaf{1,{0,0},1};
    std::vector<Group> groups(1);
    auto& g=groups.front();
    g.scatter.keys={flower,leaf};
    g.instances.resize(2);
    g.instances[1].source_index=1;
    ScatterVisibility visibility;
    ScatterAttractors a;
    float heights[]={.3f,-1};
    a.addGroup(g,heights);
    Fauna::Viewer viewer;
    ChangeLedger ledger;
    ClockSample clock;
    state.replace({{"American Beech",true,{flower}},{"American Beech",false,{leaf}}});
    state.tick(clock);
    visibility.update(groups,ledger,0);
    a.update(viewer,ledger,clock,true);
    check(a.points().size()==1 && a.points()[0].active && visibility.visible(g,0),"S1 summer");
    clock.year_fraction=.01f;
    clock.seconds=.9;
    check(!state.tick(clock) && state.shown(flower),"S1 throttle");
    clock.seconds=1;
    check(state.tick(clock) && visibility.update(groups,ledger,1) && !visibility.visible(g,0) &&
          !visibility.visible(g,1) && g.dirty==1,"S1 hidden and leaf density");
    check(a.update(viewer,ledger,clock,true) && !a.points()[0].active,"S1 inactive");
    auto rev=a.attractor_revision;
    for(int i=2;i<10002;++i){
        clock.seconds=i;
        if(state.tick(clock)||visibility.update(groups,ledger,i)||a.update(viewer,ledger,clock,true))return 2;
    }
    check(g.dirty==1 && a.attractor_revision==rev,"S1 idle GPU");
    ledger.record({flower,ChangeKind::Removed,0,-1});
    clock.year_fraction=.5f; clock.jumped=true;
    state.tick(clock);
    visibility.update(groups,ledger,clock.seconds,true);
    a.update(viewer,ledger,clock,true);
    check(!visibility.visible(g,0)&&visibility.visible(g,1)&&!a.points()[0].active,"S1 ledger");
    ledger.clear();
    visibility.update(groups,ledger,clock.seconds);
    a.update(viewer,ledger,clock,true);
    check(visibility.visible(g,0)&&a.points()[0].active,"S1 restored");
}
