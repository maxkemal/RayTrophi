#include "../../RayTrophiStudio/source/src/Animation/FleshSwingMath.h"
#include <cassert>
#include <cstdio>
#include <algorithm>
int main(){
 using namespace FleshSwingMath;
 std::array<Mass,count> masses{};
 double own=0,pair=0,belly=0;
 for(int k=0;k<120;++k){
  if(k==18)strike(masses,0,1.);
  for(size_t i=0;i<count;++i)advance(masses[i],{},1./60.,frequency[i],damping[i],carry[i]);
  if(k<18)for(const auto& m:masses)assert(norm(m.x)==0.);
  own=std::max(own,std::abs(masses[0].x[1]));pair=std::max(pair,std::abs(masses[1].x[1]));belly=std::max(belly,std::abs(masses[4].x[1]));
  if(k==18)assert(masses[0].x[1]<-.002);
  assert(norm(bound(masses[0].x,.035))<=.035);
  assert(norm(masses[2].x)==0&&norm(masses[3].x)==0);
 }
 assert(own>2.*pair&&belly>.001&&norm(masses[0].x)<own*.05&&norm(masses[4].x)<belly*.05);
 Mass accel;for(int i=0;i<600;++i)advance(accel,{0.,2.,0.},1./60.,8.,.2,.5);
 const double w=6.283185307179586*8.;assert(std::abs(accel.x[1]+1./(w*w))<1e-9);assert(norm(accel.v)<1e-9);
 assert(norm(bound({30.,20.,10.},.035))<=.035+1e-12);
 printf("PASS five damped masses: strike peaks own %.3f mm pair %.3f mm belly %.3f mm; equilibrium %.6f m; clamp 35 mm; zero-input stable\n",own*1000,pair*1000,belly*1000,accel.x[1]);
}
