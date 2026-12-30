// Offline gate: exact authored frame cadence, no pause/seek evolution,
// bounded skipped-frame damped mass and old controller identity. This does not
// substitute for live authored_clip, Face/Secondary/mesh shape integration.
#include "SecondaryPlaybackClock.h"
#include "FleshSwingMath.h"
#include <cassert>
#include <cstdio>
#include <cmath>
using namespace PhysicalAnimation;
using namespace FleshSwingMath;
int main(){
    AuthoredFrameClock c;auto tick=[&](int f,bool play,bool clip=false){return c.sample(f,30.f,play,clip,"walk",float(f)/360);};
    auto s=tick(0,true,true);assert(s.rebase&&s.dt==0);
    s=tick(1,true);assert(!s.rebase&&std::abs(s.dt-1.f/30.f)<1e-7f);
    s=tick(1,true);assert(!s.rebase&&s.dt==0);
    s=tick(5,true);assert(!s.rebase&&std::abs(s.dt-4.f/30.f)<1e-7f);
    Mass m{},legacy{},split{};V a{0,10,3};advanceSpan(m,a,s.dt,8,.2,.5,true);assert(norm(m.x)>1e-5);
    advance(split,a,s.dt/2,8,.2,.5);advance(split,a,s.dt/2,8,.2,.5);for(unsigned i=0;i<3;++i){assert(std::abs(m.x[i]-split.x[i])<1e-14);assert(std::abs(m.v[i]-split.v[i])<1e-13);}
    const auto x=m.x,v=m.v;
    for(int i=0;i<100;++i){s=tick(5,false);assert(s.dt==0&&!s.rebase);advanceSpan(m,a,s.dt,8,.2,.5,true);}assert(m.x==x&&m.v==v);
    s=tick(50,false);assert(s.dt==0&&s.rebase);assert(m.x==x&&m.v==v);
    s=tick(51,true);assert(s.dt==0&&s.rebase);s=tick(52,true);assert(s.dt>0&&!s.rebase);
    advanceSpan(m,a,s.dt,8,.2,.5,true);assert(m.x!=x);
    s=tick(120,true);assert(s.dt==0&&s.rebase);s=tick(0,true);assert(s.dt==0&&s.rebase);
    s=tick(1,true,true);assert(s.dt==0&&s.rebase);
    const double dt=.035;advance(legacy,a,dt,8,.2,.5);Mass old{};advanceSpan(old,a,dt,8,.2,.5,false);assert(old.x==legacy.x&&old.v==legacy.v);
    // A 120fps authored timeline is evaluated against its own frame clock.
    AuthoredFrameClock high;high.sample(0,120,true,true,"walk",0);double total=0;
    for(int i=1;i<=120;++i)total+=high.sample(i,120,true,false,"walk",i/120.f).dt;
    assert(std::abs(total-1.)<1e-6);
    std::printf("PASS authored clock: 30/120fps, duplicate/pause/seek/rebase, skip 4 frames, held mass exact, legacy old step exact; peak %.4f mm\n",norm(x)*1000);
}
