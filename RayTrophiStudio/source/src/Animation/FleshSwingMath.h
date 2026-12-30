#pragma once
// Five independent translational damped masses, exact constant-acceleration step.
// Parameters are estimates matching soft_swing.py, not measured tissue constants.
#include <array>
#include <algorithm>
#include <cmath>
namespace FleshSwingMath {
using V = std::array<double,3>;
inline constexpr size_t count = 5;
inline constexpr std::array<double,count> frequency{8,8,7,7,4.2};
inline constexpr std::array<double,count> damping{.20,.20,.20,.20,.16};
inline constexpr std::array<double,count> carry{.5,.5,.8,.8,.8};
struct Mass { V x{}, v{}; };
inline double norm(V v) { return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); }
inline V bound(V x,double limit) { const double n=norm(x); if(n<=1e-12||limit<=0)return {}; const double k=limit*std::tanh(n/limit)/n; for(auto &c:x)c*=k; return x; }
inline void strike(std::array<Mass,count>& mass,size_t foot,double down,double bellyShare=.16) {
    if(foot>=4||!(down>0)||!std::isfinite(down))return;
    mass[foot].v[1]-=.40*down; mass[foot^1].v[1]-=.10*down; mass[4].v[1]-=bellyShare*down;
}
inline void advance(Mass& m,V acceleration,double dt,double hz,double zeta,double gain) {
    if(!(dt>0&&dt<=.1&&hz>.0&&zeta>0&&zeta<1))return;
    const double w=6.283185307179586*hz,d=w*zeta,f=std::sqrt(w*w-d*d),c=std::cos(f*dt),s=std::sin(f*dt)/f,e=std::exp(-d*dt);
    for(size_t i=0;i<3;++i){
        const double target=-gain*acceleration[i]/(w*w),x=m.x[i]-target,v=m.v[i];
        m.x[i]=target+(x*c+(v+d*x)*s)*e;
        m.v[i]=(v*c-(d*v+w*w*x)*s)*e;
    }
}
// A selected timeline may skip display frames while playing; the underlying
// exact solver remains bounded to 100 ms. Constant measured acceleration is
// held over bounded analytic substeps, with no duplicate impulse/pose sample.
inline void advanceSpan(Mass& m,V a,double dt,double hz,double zeta,double gain,bool authored){
    if(!authored||dt<=.1){advance(m,a,dt,hz,zeta,gain);return;}
    if(!std::isfinite(dt)||dt>.5)return;
    const unsigned n=static_cast<unsigned>(std::ceil(dt/.09));
    for(unsigned i=0;i<n;++i)advance(m,a,dt/n,hz,zeta,gain);
}
// Data-driven single internal abdominal mass. Its three mesh basis channels
// are breath, vertical and longitudinal; they are not additional oscillators.
struct Abdomen {
    bool enabled=false;
    V center{0,.94,0}, radii{.38,.44,.47};
    double hz=2.3,damp=.55,gain=.52,strikeShare=0.,verticalLimit=.012,longitudinalLimit=.016;
    double followTau=.035,stiffen=.65,idleBreath=.20,walkBreath=.28,breathM=.010,chestM=.020;
    V chestCenter{0,1.08,.40},chestRadii{.30,.38,.23};
};
inline double ease(double x){x=std::clamp(x,0.,1.);return x*x*(3.-2.*x);}
inline double bump(double x,double r){const double t=x/r,u=1.-t*t;return u>0.?u*u:0.;}
inline double dbump(double x,double r){const double t=x/r,u=1.-t*t;return u>0.?-4.*t*u/r:0.;}
struct AbdominalBasis { std::array<V,3> field{}; double support=0., chest=0.; };
inline AbdominalBasis abdominalBasis(const Abdomen& q,V p,double limbWeight,double trunkWeight) {
    const double x=p[0]-q.center[0],y=p[1]-q.center[1],z=p[2]-q.center[2];
    const double rx=q.radii[0],ry=q.radii[1],rz=q.radii[2];
    const double bx=bump(x,rx),by=bump(y,ry),bz=bump(z,rz),dx=dbump(x,rx),dy=dbump(y,ry),dz=dbump(z,rz);
    const double m=1.-ease((limbWeight-.05)/.45);
    AbdominalBasis out;
    // Compact, first-order divergence-free stream functions before limb suppression.
    // field[0] = breath, field[1] = Y, field[2] = Z. The field is dimensionless.
    out.field[0]={m*x/rx*bx*bz*(by+y*dy),-m*(bx+x*dx)*bz*y/rx*by,0.};
    out.field[1]={0.,m*bx*by*(bz+z*dz),-m*bx*dy*z*bz};
    out.field[2]={0.,-m*bx*y*by*dz,m*bx*(by+y*dy)*bz};
    out.support=m*bx*by*bz;
    (void)trunkWeight; // Same continuous no-limb mask as the reference.
    out.chest=m;
    for(size_t i=0;i<3;++i)out.chest*=bump(p[i]-q.chestCenter[i],q.chestRadii[i]);
    return out;
}
inline double signedBound(double x,double limit){return limit>0?limit*std::tanh(x/limit):0.;}
inline double follow(double previous,double target,double dt,double tau){return previous+(target-previous)*(1.-std::exp(-dt/tau));}
} // namespace FleshSwingMath
