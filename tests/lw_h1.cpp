#include "Vegetation/PastureMap.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <cmath>
static size_t allocations;
void* operator new(size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}
using namespace LiveWorld;
using namespace Vegetation;
int main(){
    PastureMap map;
    ScatterVisibility visibility;
    ChangeLedger ledger;
    const auto& log=visibility.journal();
    ClockSample clock;
    Vec3 at(2,0,2);
    std::vector<PastureMap::Terrain> soil(500*500,{0,0,0,.5f,.1f,0,.2f});
    soil[1]={};
    soil[2].slopeDeg=41;
    soil[3].waterDepth=.8f;
    soil[4].waterDepth=.1f;
    soil[6].grass=.8f;
    struct Item { Vec3 position; int source_index; };
    struct Group {
        bool transient=false;
        int id=9;
        std::vector<Item> instances,initial_instances;
        void markTransformsDirty() {}
        struct {
            uint64_t source() const {return 1;}
            uint64_t brush() const {return 2;}
            std::vector<EntityKey> keys;
        } scatter;
    };
    std::vector<Group> groups(1);
    auto& g=groups[0];
    g.instances.push_back({at,0});
    g.scatter.keys.push_back({1,{0,0},1});
    visibility.update(groups,ledger,0);
    std::vector<PastureMap::Plant> plants;
    PastureMap::Yield yield{4,1,.3f};
    PastureMap::appendGroup(plants,g,{&yield,1},[](auto&,size_t){return true;});
    check(map.build({0,0,0},4,500,soil,plants,log),"H1 build");
    auto read=[&]{return map.sample(at,clock).pasture_kg_m2.value;};
    check(std::abs(read()-.35f)<1e-5 && !map.sample({6,0,2},clock).pasture_kg_m2.known &&
          !map.find(Resource::Pasture,{6,0,2},1,clock).known,"H1.1 scatter terrain unknown");
    auto revision=map.revision();
    check(map.applyIntake(at,3,clock)==3 && read()<.2f,"H1.2 intake");
    clock.seconds=30*86400;
    float month=read();
    for(int i=1;i<=30;++i){
        clock.seconds=i*86400;
        if(read()>.35f) return 2;
    }
    check(month==read() && std::abs(month-(.35-3*std::exp(-1.)/16))<1e-6 &&
          revision==map.revision() && map.sample({26,0,2},clock).pasture_kg_m2.value==.5f,"H1.2 recovery cap");
    check(map.sample({10,0,2},clock).walkable.value==0 &&
          map.sample({14,0,2},clock).walkable.value==0 &&
          map.find(Resource::Water,at,20,clock).at.x==18,"H1.4 slope water");
    ledger.record({g.scatter.keys[0],ChangeKind::Removed,0,-1});
    visibility.update(groups,ledger,clock.seconds);
    map.sync(log,[&](int,size_t i){return visibility.visible(g,i);});
    check(map.touched()==1 && map.revision()==revision+1 && read()<.1f,"H1.5 cut one");
    map.sync(log,[](int,size_t){return false;});
    check(!map.touched(),"H1.5 idle");
    ledger.clear();
    visibility.update(groups,ledger,clock.seconds,true);
    map.sync(log,[&](int,size_t i){return visibility.visible(g,i);});
    check(read()==month,"H1.4 restored");
    {
        PastureMap bites;
        std::vector<PastureMap::Terrain> flat(16);
        std::vector<PastureMap::Plant> tufts;
        for (uint32_t i=0;i<3;++i)
            tufts.push_back({1,i,{7,{0,0},i},{1,0,1},.05f,0,0,true});
        ScatterJournal none;
        bites.build({0,0,0},4,4,flat,tufts,none);
        int gone=0;
        auto eat=[&](float kg){
            bites.applyIntake({1,0,1},kg,clock);
            bites.eatenPlants(clock,[&](const EntityKey&){++gone;return true;});
        };
        for (int i=0;i<49;++i) eat(.001f);
        check(gone==0,"H1.6 bites leave the plant");
        eat(.0015f);
        check(gone==1,"H1.6 one eaten plant leaves");
        eat(.001f);
        check(gone==1,"H1.6 debt settled");
    }
    auto start=std::chrono::steady_clock::now();
    auto count=allocations;
    int found=0;
    for(int i=0;i<1000;++i){
        Vec3 p(float((i*173)%2000),0,float((i*137)%2000));
        found+=map.find(i%2?Resource::Water:Resource::Pasture,p,3000,clock).found;
    }
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/1000;
    auto allocated=allocations-count;
    std::printf("1000 queries %.3f us/query allocations=%zu\n",us,allocated);
    check(found==1000 && us<20 && allocated==0,"H1.3 budget");
}
