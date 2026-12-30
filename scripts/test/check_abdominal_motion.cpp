#include "../../RayTrophiStudio/source/src/Animation/FleshSwingMath.h"
#include <cstdio>
#include <cassert>
#include <algorithm>
int main(){
 using namespace FleshSwingMath;
 Abdomen profile;profile.enabled=true;
 // Analytic basis is divergence-free inside its support (constant limb mask).
 double worst=0.;constexpr double h=1e-5;
 for(double x=-.30;x<.31;x+=.075)for(double y=.60;y<1.33;y+=.09)for(double z=-.4;z<.41;z+=.08){
  V p{x,y,z};for(size_t k=0;k<3;++k){double div=0.;for(size_t axis=0;axis<3;++axis){auto a=p,b=p;a[axis]+=h;b[axis]-=h;div+=(abdominalBasis(profile,a,0.,1.).field[k][axis]-abdominalBasis(profile,b,0.,1.).field[k][axis])/(2*h);}worst=std::max(worst,std::abs(div));}
 }
 assert(worst<1e-5);
 const auto p=abdominalBasis(profile,{.1,.82,.18},0.,1.);const auto fixed=abdominalBasis(profile,{.1,.82,.18},1.,0.);
 assert(p.support>0.&&fixed.support==0.&&fixed.chest==0.);for(const auto& f:fixed.field)assert(norm(f)==0.);
 const auto outside=abdominalBasis(profile,{0.,1.8,1.2},0.,1.);assert(outside.support==0.&&outside.chest==0.);
 const auto left=abdominalBasis(profile,{.15,.94,0.},0.,1.);const auto right=abdominalBasis(profile,{-.15,.94,0.},0.,1.);assert(left.field[0][0]>0.&&right.field[0][0]<0.);
 const auto chest=abdominalBasis(profile,profile.chestCenter,0.,1.);assert(std::abs(chest.chest-1.)<1e-12);
 // Values measured by Python soft_swing.abdominal_basis on same body data.
 const std::array<V,3> points{{{.1,.82,.18},{-.17,.91,-.22},{.12,1.08,.40}}};
 const std::array<double,3> limb{.2,0.,.1};
 const std::array<std::array<V,3>,3> ref{{
     {{{.07148895315051806,.08879680496590664,0.},{0.,.12509239420247678,-.19302017350639872},{0.,-.18349716229361626,.2716580219719687}}},
     {{{-.16968529639820507,-2.6419509255931298e-05,0.},{0.,-.04727836272892418,.052953087176619555},{0.,.0591539704286063,.3792965448901055}}},
     {{{.008337477723160184,-.009859798647636798,0.},{0.,-.4569457742586143,.06186245674646064},{0.,.17674987641845913,.026402012790007243}}}
 }};
 const std::array<double,3> ch{.0011980168424884482,0.,.6814024691358024};
 double parity=0.;for(size_t i=0;i<3;++i){auto v=abdominalBasis(profile,points[i],limb[i],1.-limb[i]);for(size_t k=0;k<3;++k)for(size_t a=0;a<3;++a)parity=std::max(parity,std::abs(v.field[k][a]-ref[i][k][a]));parity=std::max(parity,std::abs(v.chest-ch[i]));}assert(parity<1e-12);
 printf("Python/C++ abdominal field fixture max diff %.9g\n",parity);
 // The body profile can move/shorten its longitudinal support w/o code changes.
 // Verify the narrower caudal support against the Python fixture as well.
 Abdomen caudal=profile;caudal.center[2]=-.06;caudal.radii[2]=.35;
 const std::array<std::array<V,3>,3> finalRef{{
     {{{.027556552039496588,.03422813832274312,0.},{0.,-.39351945192920573,-.09920358734218769},{0.,-.2739180716751933,.10471489775008705}}},
     {{{-.17411365045697083,-2.7108991158768346e-05,0.},{0.,-.022511093638697938,.03951638391557706},{0.,.07858418142963572,.3891952186685231}}},
     {{{0.,0.,0.},{0.,0.,0.},{0.,0.,0.}}}
 }};
 double finalParity=0.;for(size_t i=0;i<3;++i){auto v=abdominalBasis(caudal,points[i],limb[i],1.-limb[i]);for(size_t k=0;k<3;++k)for(size_t a=0;a<3;++a)finalParity=std::max(finalParity,std::abs(v.field[k][a]-finalRef[i][k][a]));finalParity=std::max(finalParity,std::abs(v.chest-ch[i]));}assert(finalParity<1e-12);
 printf("Caudal updated Python/C++ fixture max diff %.9g\n",finalParity);


 // Four KAVAL limb impulses retained exactly; the single belly does not receive an old strike.
 std::array<Mass,count> legacy{},newmass{};strike(legacy,0,1.);strike(newmass,0,1.,0.);
 for(size_t i=0;i<4;++i)assert(legacy[i].v==newmass[i].v);assert(norm(newmass[4].v)==0.);
 for(int i=0;i<50;++i)advance(newmass[4],{0.,6.,4.},1./60.,profile.hz,profile.damp,profile.gain);
 assert(newmass[4].x[1]<0&&newmass[4].x[2]<0);const double peak=norm(newmass[4].x);
 for(int i=0;i<60;++i)advance(newmass[4],{},1./60.,profile.hz,profile.damp,profile.gain);
 assert(norm(newmass[4].x)<peak*.01);assert(std::abs(signedBound(100.,profile.verticalLimit))<=profile.verticalLimit);
 assert(follow(0.,1.,.035,.035)>0.6&&follow(0.,1.,.035,.035)<.7);
 printf("PASS ÖNB compact divergence %.9g, limb mask, breath symmetry, chest field, four KAVAL impulses exact, single internal mass decay/clamp/follow\n",worst);
}
