// HIZ-2/4: compile with actual Player includes and Vec3.cpp.
#include "../../RayTrophiStudio/source/src/Hair/HairGroomEdit.h"
#undef main
#include <cstring>
#include <iostream>
#include <stdexcept>
using Hair::HairGenerationParams; using Hair::GroomEdit::plan;
namespace {
void check(bool x){if(!x)throw std::runtime_error("HIZ-2 style update regression");}
bool bitVec(const Vec3& a,const Vec3& b){
    return std::memcmp(&a.x,&b.x,sizeof(float))==0&&std::memcmp(&a.y,&b.y,sizeof(float))==0&&std::memcmp(&a.z,&b.z,sizeof(float))==0;
}
void identical(const Hair::HairStrand& a,const Hair::HairStrand& b) {
    check(a.points.size()==b.points.size()&&a.groomedPositions.size()==b.groomedPositions.size());
    check(a.restGroomedPositions.size()==b.restGroomedPositions.size()&&a.prevPositions.size()==b.prevPositions.size());
    check(a.strandID==b.strandID&&a.triangleIndex==b.triangleIndex&&a.barycentricUV.x==b.barycentricUV.x&&a.barycentricUV.y==b.barycentricUV.y);
    check(a.baseLength==b.baseLength&&a.randomSeed==b.randomSeed&&bitVec(a.baseRootPos,b.baseRootPos));
    for(size_t i=0;i<a.points.size();++i)check(bitVec(a.points[i].position,b.points[i].position)&&a.points[i].radius==b.points[i].radius);
    for(size_t i=0;i<a.groomedPositions.size();++i)check(bitVec(a.groomedPositions[i],b.groomedPositions[i]));
    for(size_t i=0;i<a.restGroomedPositions.size();++i)check(bitVec(a.restGroomedPositions[i],b.restGroomedPositions[i]));
    for(size_t i=0;i<a.prevPositions.size();++i)check(bitVec(a.prevPositions[i],b.prevPositions[i]));
}
}
int main() {
    HairGenerationParams old;old.guideCount=32;old.pointsPerStrand=8;old.useDynamics=true;old.useMeshMap=true;old.length=0.65f;
    Hair::HairGroom groom;groom.params=old;groom.guides.resize(old.guideCount);
    // Uneven combed, curved, root-bound guides, all with prior dynamic state.
    for(size_t i=0;i<groom.guides.size();++i) {
        auto& s=groom.guides[i];s.strandID=(uint32_t)i;s.triangleIndex=(uint32_t)(i%9);
        s.barycentricUV=Vec2(.17f,.39f);s.randomSeed=float(i)/float(old.guideCount);s.baseLength=.45f+.005f*float(i);s.baseRootPos=Vec3(float(i)*.002f,1.f,.5f);
        for(unsigned j=0;j<old.pointsPerStrand;++j) {
            float t=float(j)/float(old.pointsPerStrand-1);Vec3 p=s.baseRootPos+Vec3(.1f*t*t,-.44f*t,.17f*t);
            Hair::HairPoint hp{};hp.position=p;hp.radius=.0007f*(1-t)+.0001f*t;
            s.points.push_back(hp);s.groomedPositions.push_back(p);s.restGroomedPositions.push_back(p+Vec3(0,.02f,0));s.prevPositions.push_back(p+Vec3(.001f,0,0));
        }
    }
    const auto before=groom.guides;
    check(!plan(old,old).changed());
    // Visibility only and clump/child-only changes never even enter guide snapshot branch.
    groom.isVisible=false;groom.isVisible=true;
    auto next=old;next.clumpiness=.82f;next.childRadius=.021f;next.interpolatedPerGuide=11;
    auto p=plan(old,next);check(p.children&&!p.reseed&&!p.guides()&&!p.dynamics);
    groom.params=next;
    for(size_t i=0;i<groom.guides.size();++i)identical(before[i],groom.guides[i]);
    // The child-only route restores previous parameters without replacing guide storage.
    groom.params=old;for(size_t i=0;i<groom.guides.size();++i)identical(before[i],groom.guides[i]);
    // Physics coefficients, tangent and quality remain metadata only.
    next=old;next.physicsDamping=.6f;next.physicsMass=2.f;next.useBSpline=!old.useBSpline;next.subdivisions++;
    p=plan(old,next);check(p.metadata&&!p.reseed&&!p.guides()&&!p.children);
    next=old;next.useDynamics=false;p=plan(old,next);check(p.dynamics&&!p.guides()&&!p.reseed);
    // Length and radius edits change geometry in place with the exact same roots.
    next=old;next.length*=.5f;next.rootRadius=.002f;next.tipRadius=.00003f;
    p=plan(old,next);check(p.length&&p.radius&&p.guides()&&!p.reseed);
    groom.params=next;Hair::GroomEdit::editGuideDimensions(groom,old,p);
    for(size_t i=0;i<groom.guides.size();++i){
        const auto& a=before[i];const auto& b=groom.guides[i];
        check(bitVec(a.points.front().position,b.points.front().position)&&bitVec(a.restGroomedPositions.front(),b.restGroomedPositions.front()));
        check(a.triangleIndex==b.triangleIndex&&a.strandID==b.strandID&&b.baseLength==a.baseLength*.5f);
        check(b.points.front().radius==next.rootRadius&&b.points.back().radius==next.tipRadius);
        check(std::abs((b.points.back().position-b.points.front().position).length()-(a.points.back().position-a.points.front().position).length()*.5f)<1e-6f);
    }
    next=old;next.waveFrequency=7.f;check(plan(old,next).shape&&!plan(old,next).reseed);
    next=old;next.guideCount++;check(plan(old,next).reseed);
    next=old;next.pointsPerStrand++;check(plan(old,next).reseed);
    next=old;next.useMeshMap=false;check(plan(old,next).reseed);
    next=old;next.lift=.01f;check(plan(old,next).reseed);
    old.useMeshMap=false;next=old;next.lift=.01f;check(!plan(old,next).reseed);
    std::cout<<"32 combed guides, 256 control points: visibility/clump/children and parameter undo bit equal; style/length preserve roots; reseed policy PASS\n";
}
