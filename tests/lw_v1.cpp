#include "Vegetation/ScatterVisibility.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace LiveWorld;

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAIL " << __LINE__ << ": " #expr; std::exit(1); } } while (0)

struct TestGroup {
    bool transient = false;
    struct {
        uint64_t source() const { return sourceId("forest"); }
        uint64_t brush() const { return sourceId("forest#brush"); }
        std::vector<EntityKey> keys;
    } scatter;
    std::vector<float> instances;
    std::vector<float> initial_instances;
    int dirty = 0;
    void markTransformsDirty() { ++dirty; }
};

using namespace Vegetation;
struct Group : TestGroup { int id = 7; };
static void expect(bool ok,const char* what){
    std::cout << (ok?"PASS ":"FAIL ") << what << std::endl;
    if(!ok) std::exit(1);
}
int main(){
    ScatterVisibility v;
    ChangeLedger ledger;
    std::vector<Group> groups(1);
    auto& s = groups[0].scatter;
    s.keys = {{s.source(),{1,2},1},{s.brush(),{1,2},3}};
    ScatterCursor raster,rt;
    std::vector<ScatterEdit> rows;
    auto read=[&](ScatterCursor& c){
        rows.clear();
        return v.journal().read(c,[&](auto e){ rows.push_back(e); });
    };
    v.update(groups,ledger,0);
    expect(read(raster)&&read(rt)&&!read(rt)&&rows.empty(),"V1.1 initial");
    CHECK(ledger.record({s.keys[1],ChangeKind::Removed,1,2}));
    v.update(groups,ledger,1);
    expect(!read(raster)&&rows.size()==1&&rows[0].group_id==7&&rows[0].index==1&&
           rows[0].key==s.keys[1]&&!rows[0].visible,"V1.1 one cut");
    CHECK(!read(raster)&&rows.empty());
    v.update(groups,ledger,3);
    expect(!read(rt)&&rows.size()==2&&!rows[0].visible&&rows[1].visible&&
           !read(raster)&&rows.size()==1&&rows[0].visible,"V1.2 independent");
    v.update(groups,ledger,4,true);
    expect(read(rt)&&read(raster),"V1.1 jump");
    for(size_t i=0;i<=ScatterJournal::capacity;++i){
        if(i%2==0) CHECK(ledger.record({s.keys[0],ChangeKind::Removed,4,-1}));
        else ledger.clear();
        v.update(groups,ledger,5);
        CHECK(!read(raster)&&rows.size()==1);
    }
    expect(read(rt)&&rows.empty()&&!read(rt)&&rows.empty(),"V1.2 bounded");
    CHECK(ledger.record({s.keys[1],ChangeKind::Removed,5,-1}));
    v.update(groups,ledger,5);
    ledger.clear();
    v.update(groups,ledger,5);
    expect(!read(rt)&&rows.size()==3&&rows[1].index!=rows[2].index,"V1.1 multiple");
    v.invalidate();
    expect(read(rt)&&read(raster),"V1.2 invalidation");
}
