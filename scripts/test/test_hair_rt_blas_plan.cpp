#include "../../RayTrophiStudio/source/src/Hair/HairRtBlasSplit.h"
#ifdef main
#undef main
#endif
#include <iostream>
#include <stdexcept>
using namespace Hair::RtBlasSplit;
static void check(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
static Push groom(uint32_t start,uint32_t count,uint32_t children,uint32_t points){
    Push p{};p.segmentBase=start;p.guideCount=count;p.childrenPerGuide=children;p.pointsPerStrand=points;p.Kmax=1;p.useBSpline=1;return p;
}
int main(){try{
    auto coat=groom(0,25000,39,4),mane=groom(4875000,1312,45,16),fore=groom(5878680,224,45,16),tail=groom(6050040,896,45,16);
    std::vector<Push> jobs{coat,mane,fore,tail};std::vector<uint8_t> flags{0,1,1,1};
    auto a=plan(jobs,&flags,6735480,true,true);
    check(a==std::vector<Range>{{0,4875000,false},{4875000,1860480,true}},"real horse");
    for(const auto& r:a)for(uint32_t j=0;j<r.count;++j)check(globalSegment(customIndex(r,true),j)==r.base+j,"global mapping");
    const std::vector<uint8_t> microFlags{0,3,3,3};
    const auto micro=microPlan(jobs,&microFlags,6735480,true,a);
    check(micro==std::vector<Range>{{0,4875000,false,false,0},{4875000,1860480,true,true,0}},"micro long only");
    for(const auto& r:micro)for(uint32_t j=0;j<primitiveCount(r);++j)check(globalSegment(customIndex(r,micro.size()>1),j)==r.base+(r.micro?j/2:j),"micro global mapping");
    auto longOnly=std::vector<Push>{groom(0,1312,45,16),groom(1003680,224,45,16),groom(1175040,896,45,16)};
    std::vector<uint8_t> noDynamics{2,2,2};
    auto only=microPlan(longOnly,&noDynamics,1860480,false,{{0,1860480,false}});
    check(only==std::vector<Range>{{0,1860480,false,true,0}},"paused long-only partition");
    check(customIndex(only.front(),false)==MicroMarker,"single micro tag");
    auto oddJobs=std::vector<Push>{groom(0,1,1,4),groom(5,2,1,16)};
    std::vector<uint8_t> oddFlags{0,3};std::vector<Range> oddFallback{{0,39,true}};
    check(microPlan(oddJobs,&oddFlags,39,true,oddFallback)==oddFallback,"odd base guard");
    auto huge=std::vector<Push>{groom(0,200000,1,16)};std::vector<uint8_t> hugeFlags{3};
    check(microPlan(huge,&hugeFlags,3400000,true,{{0,3400000,true}})==std::vector<Range>{{0,3400000,true}},"memory cap guard");
    // Actual reverse ordering, static in the middle and identical segment IDs.
    jobs={groom(0,1312,45,16),groom(1003680,25000,39,4),groom(5878680,224,45,16),groom(6050040,896,45,16)};
    flags={1,0,1,1};a=plan(jobs,&flags,6735480,true,true);
    check(a.size()==3&&a[0].dynamic&&!a[1].dynamic&&a[2].dynamic,"three disjoint ranges");
    for(const auto& r:a)for(uint32_t j=0;j<r.count;++j)check(globalSegment(customIndex(r,true),j)==r.base+j,"reordered index");
    check(plan(jobs,&flags,6735480,true,false).size()==1,"disabled fallback");
    check(plan(jobs,nullptr,6735480,true,true).size()==1,"missing flags fallback");
    jobs[1].segmentBase++;check(plan(jobs,&flags,6735480,true,true).size()==1,"gap rejected");
    jobs={groom(0,2000000,1,4),groom(10000000,1,1,4)};flags={0,1};
    check(plan(jobs,&flags,10000005,true,true).size()==1,"24-bit custom index overflow fallback");
    check(globalSegment(17,123456)==123456,"untagged legacy index unchanged");
    std::cout<<"PASS: 13,470,960 segment IDs and partition/fallback gates\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
