#include "LiveWorld/Regrowth.h"
#include "Vegetation/ScatterVisibility.h"
#include <chrono>
#include <iostream>
#include <cmath>
using namespace LiveWorld;
using namespace Vegetation;
struct Group {
    bool transient=false;
    int id=7;
    struct {
        uint64_t source() const {return 1;}
        uint64_t brush() const {return 2;}
        std::vector<EntityKey> keys;
    } scatter;
    int dirty=0;
    void markTransformsDirty(){++dirty;}
};
void check(bool ok,const char* s){
    std::cout<<(ok?"PASS ":"FAIL ")<<s<<std::endl;
    if(!ok) std::exit(1);
}
constexpr double D=86400;
ClockSample at(double day){
    ClockSample c;
    c.seconds=day*D;
    c.year_fraction=float(std::fmod(day,365.)/365.);
    return c;
}
int main(){
    Regrowth g;
    ChangeLedger l;
    EntityKey k{1,{0,0},1};
    using enum PlantKind;
    using enum Harvest;
    check(!g.record(l,k,Grass,Grazed,at(0)) && l.list().empty(),"G1.3 default");
    g.enabled=true;
    check(g.record(l,k,Tree,Manual,at(0)) && !g.record(l,k,Tree,Cut,at(2)) &&
          l.holds(k,ChangeKind::Removed,10000*D),"G1.3 permanent");
    l.clear();
    check(g.deadline(g.rules[0],at(0))==89*D && g.deadline(g.rules[1],at(0))==135*D &&
          g.deadline(g.rules[2],at(0))==845*D,"G1.1 species");
    check(g.deadline({20,350,10},at(0))==360*D,"G1.1 winter");
    g.rules[0]={40,20,100};
    g.record(l,k,Grass,Grazed,at(0));
    auto change=l.list().at(0);
    check(g.fraction(change,Grass,at(12))==0 && std::abs(g.fraction(change,Grass,at(40))-.5)<1e-5,
          "G1.1 pause");
    std::vector<Group> groups(1);
    auto& keys=groups[0].scatter.keys;
    keys.push_back(k);
    ScatterVisibility jump,daily;
    jump.update(groups,l,0);
    daily.update(groups,l,0);
    ScatterCursor cursor;
    daily.journal().read(cursor,[](auto){});
    int edits=0;
    for(int i=1;i<=60;++i) {
        daily.update(groups,l,i*D);
        daily.journal().read(cursor,[&](auto e){edits+=(i==60 && e.visible && e.key==k)?1:100;});
    }
    check(jump.update(groups,l,60*D) && edits==1 && g.fraction(change,Grass,at(60))==1 &&
          jump.generation(1)==daily.generation(1),"G1.1 60 days + G1.2 journal");
    l.clear();
    keys.clear();
    for(unsigned i=0;i<100000;++i){
        k.candidate=i+1;
        keys.push_back(k);
        g.rules[0]={double(1+i%365),0,365};
        g.record(l,k,Grass,Cut,at(0));
    }
    ScatterVisibility v;
    v.update(groups,l,0);
    ScatterCursor c;
    v.journal().read(c,[](auto){});
    auto start=std::chrono::steady_clock::now();
    bool changed=v.update(groups,l,D);
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    int count=0;
    v.journal().read(c,[&](auto e){if(e.visible) ++count;});
    std::cout<<"100k day "<<ms<<" ms, restored "<<count<<std::endl;
    check(changed && count==274 && ms<1,"G1.2 100k");
    int dirty=groups[0].dirty;
    check(!v.update(groups,l,1.5*D) && groups[0].dirty==dirty,"G1.2 idle");
}
