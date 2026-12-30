// Read true skinned goals/capsule tracks, integrate production guide solver. No Studio/GPU.
#include "../../RayTrophiStudio/source/src/Hair/HairGuideDynamicsMath.h"
#include "../../RayTrophiStudio/source/src/Hair/HorseNeckContacts.h"
#include <fstream>
#include <cstdio>
#include <chrono>
using namespace Hair::GuideDynamics;
int main(int argc,char** av){
 if(argc!=3)return 2;std::ifstream in(av[1],std::ios::binary);std::ofstream out(av[2],std::ios::binary);
 auto read=[&](void* p,size_t z){return bool(in.read(static_cast<char*>(p),z));};
 unsigned H[4];if(!read(H,sizeof H))return 3;auto [F,G,P,C]=H;
 if(F>300||G>3000||P!=16||C>64||!C)return 4;
 Model m;m.count=G;m.points=P;m.active.assign(G,1);m.goals.resize(m.size());m.lengths.resize(m.size());m.normals.resize(G);
 using namespace Hair::NeckContact;std::vector<Hair::NeckContact::Pair> anchors(G*P);unsigned anchorsN=0;
 float neighborSpacing=.012f;if(!read(&neighborSpacing,4))return 9;
 if(!read(anchors.data(),anchors.size()*sizeof(Hair::NeckContact::Pair))||!read(&anchorsN,4))return 9;
 std::vector<Plane> supports(anchorsN);
 std::vector<Capsule> caps(C);Params par;par.clear=.0005f;
 double contactMs=0,solverMs=0;using Clock=std::chrono::steady_clock;
 for(unsigned i=0;i<F;++i){if(!read(m.goals.data(),m.size()*12)||!read(m.normals.data(),G*12)||!read(caps.data(),C*28))return 5;
   if(!i){m.p=m.prev=m.goals;std::vector<Vec3> roots;for(unsigned g=0;g<G;++g){roots.push_back(m.goals[g*P]);for(unsigned k=1;k<P;++k)m.lengths[g*P+k]=(m.goals[g*P+k]-m.goals[g*P+k-1]).length();}m.neighbors=neighborPairs(roots,m.active,neighborSpacing);}
   else {auto start=Clock::now();m.simulate(par,caps,{});solverMs+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
   if(!read(supports.data(),supports.size()*sizeof(Plane)))return 10;
   auto start=Clock::now();for(unsigned g=0;g<G;++g) project(m.p.data()+g*P,m.prev.data()+g*P,anchors.data()+g*P,P,.004f,[&](unsigned i){return supports[i];});
   contactMs+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
   out.write(reinterpret_cast<char*>(m.p.data()),m.p.size()*12);
 }std::printf("contact_ms_per_frame %.6f solver_ms_per_tick %.6f\n",contactMs/F,solverMs/(F-1));return out?0:6;
}
