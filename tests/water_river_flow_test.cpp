// Offline test of the W6a river: one curve for mesh, physics and flow; the flow
// solve around rocks, shoals and dams; the currents handed to the wake field.
// Scene-free. Build & run (MSVC, x64):
//   cl /std:c++20 /O2 /EHsc /DNOMINMAX /I RayTrophiStudio/source/include
//      tests/water_river_flow_test.cpp RayTrophiStudio/source/src/Math/Vec3.cpp
//      and from RayTrophiStudio/source/src/Water/: WaterRiverCurve WaterRiverFlow
//      WaterRiverMesh WaterWorld WaterQuery WaterShoreline WaterSpectrum
//      WaterWaveSet WaterDynamicWaves WaterFalls WaterRiverEdit (.cpp)
#include <algorithm>
#include "Water/WaterRiverFlow.h"
#include "Water/WaterRiverMesh.h"
#include "Water/WaterQuery.h"
#include "Water/WaterWorld.h"
#include "Water/WaterDynamicWaves.h"
#include "Water/WaterFalls.h"
#include "Water/WaterRiverEdit.h"
#include <chrono>
#include <cmath>
#include <cstdio>
using namespace Water;
static int fails=0;
#define CHECK(c,...) do{bool ok=(c); printf("%s ",ok?"PASS":"FAIL"); printf(__VA_ARGS__); printf("\n"); if(!ok)++fails;}while(0)
WaterRiverPoint P(float x,float y,float z,float w,float d,float u){WaterRiverPoint p;p.position=Vec3(x,y,z);p.width=w;p.depth=d;p.flowSpeed=u;p.froude=.3f;p.foamPotential=0;return p;}
struct R{RiverFlowGrid g;RiverFlowField f;double ms;};
R solve(const RiverCurve&c,float bedDepth,std::vector<Vec3> rocks,int dam=-1,RiverFlowGridOptions o={}){R r;r.g=makeRiverFlowGrid(c,o);RiverGround G;G.bed.assign(r.g.count(),kRiverNoGround);G.solid.assign(r.g.count(),0);
 for(uint32_t i=0;i<r.g.rows;i++)for(uint32_t j=0;j<r.g.cols;j++){Vec3 p=r.g.position(i,j);size_t k=r.g.index(i,j);if(bedDepth>0)G.bed[k]=p.y-bedDepth;for(auto&q:rocks){float dx=p.x-q.x,dz=p.z-q.z;if(dx*dx+dz*dz<q.y*q.y)G.solid[k]=1;} if(dam>=0&&(int)i>=dam&&(int)i<dam+4)G.solid[k]=1;}
 auto t=std::chrono::steady_clock::now();r.f=solveRiverFlow(c,r.g,G);r.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();return r;}
void info(const char*n,const R&r){auto&s=r.f.stats;printf("   %s %ux%u %.0f ms sweeps %u res %.4f rocks %u dam %u max %.2f pile %.3f\n",n,s.rows,s.cols,r.ms,s.sweeps,s.residual,s.obstacles,s.blockedRows,s.maxSpeed,s.maxPileUpMeters);}
int main(){
 WaterWorld&w=WaterWorld::global();w.clear();
 WaterBody b;b.name="S";b.kind=WaterBodyKind::River;b.riverPoints={P(0,1,0,10,1,1.5f),P(40,1,0,10,1,1.5f),P(80,1,0,10,1,1.5f)};
 uint64_t id;w.createBody(b,id);auto c=*acquireRiverCurves(w)->find(id);
 auto e=solve(c,1,{});info("empty",e);
 float mn=9,mx=0;for(size_t i=0;i<e.f.layer0.size();i+=4){mn=std::min(mn,e.f.layer0[i]);mx=std::max(mx,e.f.layer0[i]);}
 CHECK(mn>1.49f&&mx<1.51f,"empty channel keeps 1.5 m/s: %.3f..%.3f",mn,mx);
 auto k=solve(c,1,{Vec3(30,1.2f,0)});info("rock",k);
 auto S=[&](R&r,float x,float z){return r.f.sample(x/80.f,.5f+z/10.f);};
 auto a=S(k,28.6f,0),s1=S(k,30,1.6f),wk=S(k,32.5f,0),fr=S(k,60,0),off=S(k,30,-1.6f);
 printf("   bow v %.2f h %.3f | side v %.2f h %.3f foam %.2f | wake v %.2f h %.3f foam %.2f | far v %.2f h %.3f foam %.2f\n",a.along,a.height,s1.along,s1.height,s1.foam,wk.along,wk.height,wk.foam,fr.along,fr.height,fr.foam);
 CHECK(a.along<.9f&&a.height>.03f,"water stops and piles up in front");
 CHECK(s1.along>1.7f&&s1.height<0,"faster and lower beside");
 CHECK(wk.along<.6f&&wk.foam>.2f,"slow foamy wake");
 CHECK(std::fabs(fr.along-1.5f)<.1f&&fr.foam<.05f,"recovers downstream");
 CHECK(S(k,28.8f,1.0f).cross>0&&S(k,28.8f,-1.0f).cross<0,"deflects outwards both sides");
 CHECK(std::fabs(s1.along-off.along)<.02f,"symmetric");
 CHECK(k.f.stats.obstacles==1,"one obstacle");
 auto bank=solve(c,1,{Vec3(30,2,5)});CHECK(bank.f.stats.obstacles==0,"bank bulge is not a free rock");
 // shoal
 {auto g=makeRiverFlowGrid(c);RiverGround G;G.bed.resize(g.count());G.solid.assign(g.count(),0);for(uint32_t i=0;i<g.rows;i++)for(uint32_t j=0;j<g.cols;j++){Vec3 p=g.position(i,j);G.bed[g.index(i,j)]=p.y-((p.x>38&&p.x<42)?.5f:1.f);}auto f=solveRiverFlow(c,g,G);auto q=f.sample(.5f,.5f);printf("   shoal %.2f deep %.2f\n",q.along,f.sample(.4f,.5f).along);CHECK(q.along>1.9f*f.sample(.4f,.5f).along,"half depth doubles speed");}
 auto dm=solve(c,1,{},100);info("dam",dm);CHECK(dm.f.stats.blockedRows==4&&std::isfinite(dm.f.stats.maxSpeed)&&dm.f.stats.maxSpeed<2,"dam stays finite");
 // flux conservation
 {double q0=0,worst=0;for(uint32_t i=2;i<k.g.rows-2;i++){double q=0;for(uint32_t j=0;j<k.g.cols;j++){size_t t=(size_t(j)*k.g.rows+i)*4;q+=k.f.layer0[t]*k.f.layer0[t+2]*k.g.cellCross(i);}if(i==2)q0=q;if(i<60)worst=std::max(worst,std::fabs(q/q0-1));}printf("   discharge drift upstream %.4f\n",worst);CHECK(worst<.05,"upstream discharge constant");}
 // long, bendy, cinematic
 WaterBody l;l.name="L";l.kind=WaterBodyKind::River;std::vector<Vec3> rocks;for(int i=0;i<12;i++)l.riverPoints.push_back(P(i*60.f,30-i*1.5f,(i%2)?25.f:-25.f,8+(i%3)*3.f,1,1.8f));
 uint64_t lid;w.createBody(l,lid);auto lc=*acquireRiverCurves(w)->find(lid);for(int i=0;i<60;i++){auto r=lc.at(lc.length*(i+.5f)/60);float o=std::sin(i*7.f)*3;rocks.push_back(Vec3(r.center.x+r.right.x*o,.4f+.8f*std::fabs(std::sin(i*3.f)),r.center.z+r.right.z*o));}
 auto lr=solve(lc,1,rocks);info("long",lr);CHECK(lr.ms<300,"long river solve %.0f ms",lr.ms);
 RiverFlowGridOptions co;co.targetCellMeters=.18f;co.maxRows=4096;co.maxCols=96;info("cine",solve(lc,1,rocks,-1,co));
 // K10: every mesh vertex inside the ribbon projects back to itself
 auto m=buildRiverRibbonMesh(lc);float eY=0,eL=0;int miss=0,n=0;for(auto&v:m.vertices){if(v.crossUV<.02f||v.crossUV>.98f)continue;n++;auto q=queryWaterAt(w,Vec3(v.posX,v.posY-.1f,v.posZ));if(!q.valid){miss++;continue;}eY=std::max(eY,std::fabs(q.surfaceElevation-v.posY));RiverProjection h;projectToRiver(lc,v.posX,v.posZ,h);eL=std::max(eL,std::fabs(h.cross01-v.crossUV)*lc.maxWidth);}
 CHECK(miss==0&&eY<.03f&&eL<.15f,"query = mesh: %d verts, miss %d, dY %.4f m, dCross %.3f m",n,miss,eY,eL);
 RiverFlowRegistry::global().publish(std::make_shared<RiverFlowField>(k.f));
 w.removeBody(lid);auto q=queryWaterAt(w,Vec3(28.8f,0.5f,1));CHECK(q.valid&&q.flowVelocity.z>0,"physics query reads the deflected flow %.2f %.2f",q.flowVelocity.x,q.flowVelocity.z);
 std::vector<float> cur(64*64*4);uint32_t cn=fillRiverCurrents(w,0,-40,cur.data());CHECK(cn>300,"currents grid covers %u nodes",cn);
 {auto t=std::chrono::steady_clock::now();for(int i=0;i<20;i++)fillRiverCurrents(w,0,-40,cur.data());printf("   currents fill %.2f ms\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/20);}
// W6b: one waterfall, 8 m
 {w.clear();WaterBody fb;fb.name="F";fb.kind=WaterBodyKind::River;fb.riverPoints={P(0,10,0,8,1,1.5f),P(30,10,0,8,1,1.5f),P(34,2,0,8,1,1.5f),P(64,2,0,8,1,1.5f)};
 uint64_t fid;w.createBody(fb,fid);auto fc=*acquireRiverCurves(w)->find(fid);
 CHECK(fc.falls.size()==1,"one fall found (%zu)",fc.falls.size());if(fc.falls.empty())return 1;const auto&F=fc.falls[0];
 printf("   lip %.1f,%.1f base %.1f,%.1f drop %.2f width %.1f flight %.2f impact %.2f q %.2f pool %.1f strength %.2f\n",F.lip.x,F.lip.y,F.base.x,F.base.y,F.drop,F.width,F.flightSeconds,F.impactSpeed,F.unitDischarge,F.poolRadius,F.strength);
 CHECK(F.drop>7&&F.drop<=8.2f,"drop %.2f of 8",F.drop);
 float ve=std::sqrt(1.5f*1.5f+2*9.81f*F.drop);CHECK(std::fabs(F.impactSpeed/ve-1)<.1f,"impact speed %.2f from energy %.2f",F.impactSpeed,ve);
 CHECK(std::fabs(F.flightSeconds/std::sqrt(2*F.drop/9.81f)-1)<.25f,"time of flight %.2f",F.flightSeconds);
 float py=99,worstUp=0;bool fin=true;for(auto&r:fc.rings){if(r.inFall)worstUp=std::max(worstUp,r.center.y-py);py=r.center.y;fin=fin&&std::isfinite(r.center.y+r.speed+r.depth);}
 CHECK(fin&&worstUp<=1e-4f,"profile only goes down");
 auto fs=solve(fc,1,{});info("fall",fs);auto at=[&](float al,float cr){return fs.f.sample(al/fc.length,cr);};
 auto up=at(F.alongLip-12,.5f),pool=at(F.alongBase+1.5f,.5f),far=at(F.alongBase+22,.5f);
 printf("   above v %.2f foam %.2f | pool v %.2f foam %.2f | far v %.2f foam %.2f\n",up.along,up.foam,pool.along,pool.foam,far.along,far.foam);
 CHECK(std::isfinite(fs.f.stats.maxSpeed)&&std::fabs(up.along-1.5f)<.2f&&up.foam<.1f,"calm above the lip");
 CHECK(pool.foam>.5f&&far.foam<pool.foam*.5f,"white pool that clears downstream");
 auto fm=buildRiverRibbonMesh(fc);int ms=0,nn=0;float dy=0;for(auto&v:fm.vertices){if(v.crossUV<.05f||v.crossUV>.95f||v.fallenMeters>0)continue;nn++;auto q=queryWaterAt(w,Vec3(v.posX,v.posY-.1f,v.posZ));if(!q.valid){ms++;continue;}dy=std::max(dy,std::fabs(q.surfaceElevation-v.posY));}
 CHECK(ms==0&&dy<.05f,"query = mesh off the fall: %d, miss %d, dY %.3f",nn,ms,dy);
 auto fmesh=buildFallMesh(fc);bool sane=!fmesh.indices.empty();for(auto i:fmesh.indices)sane=sane&&i<fmesh.vertices.size();for(auto&v:fmesh.vertices)for(int i=0;i<4;i++)sane=sane&&std::isfinite(v.posKind[i]+v.a[i]+v.b[i]+v.c[i]);
 CHECK(sane&&fmesh.indices.size()==fmesh.curtainIndices+6u*fmesh.sprayCards,"fall mesh %zu verts, %u curtain tris, %u cards",fmesh.vertices.size(),fmesh.curtainIndices/3,fmesh.sprayCards);
 bool nOut=true;for(auto&v:fmesh.vertices)if(v.posKind[3]==0)nOut=nOut&&(v.b[0]>-1e-3f);CHECK(nOut,"curtain normals face away from the rock");
 std::vector<WaterWakeSource> pl,p2,p3;appendPlungeSources(w,12.5,F.base.x,F.base.z,30,pl);appendPlungeSources(w,12.5,F.base.x,F.base.z,30,p2);appendPlungeSources(w,12.5,5000,0,30,p3);
 bool same=pl.size()==p2.size();for(size_t i=0;same&&i<pl.size();i++)same=pl[i].depth==p2[i].depth&&pl[i].id==p2[i].id;
 CHECK(pl.size()>=3&&same&&p3.empty(),"plunge sources %zu, repeatable, none far away",pl.size());
 {std::vector<WaterWakeSource> n;appendPlungeSources(w,12.51,F.base.x,F.base.z,30,n);float e=0;for(size_t i=0;i<n.size();i++)e=std::max(e,std::fabs((n[i].depth-pl[i].depth)/.01f-pl[i].depthRate));CHECK(e<.15f,"depth rate is its derivative (%.3f)",e);}
 auto near_=collectWaterSounds(w,Vec3(F.base.x+4,4,3)),gone=collectWaterSounds(w,Vec3(5000,0,0));
 for(auto&s:near_)printf("   sound %s gain %.2f pitch %.2f min %.1f max %.0f\n",s.fall?"fall":"stream",s.gain,s.pitch,s.minDistance,s.maxDistance);
 CHECK(!near_.empty()&&near_[0].fall&&gone.empty(),"the fall is the loudest nearby, silent far away");
 WaterBody st=fb;st.name="V";for(auto&p:st.riverPoints)p.position.z+=200;st.riverPoints[2].position.x=30.05f;uint64_t vid;w.createBody(st,vid);auto vc=*acquireRiverCurves(w)->find(vid);bool vf=vc.falls.size()==1;for(auto&r:vc.rings)vf=vf&&std::isfinite(r.center.x+r.right.x+r.right.z+r.tangent.y);CHECK(vf,"vertical drop stays finite");
 WaterBody rp=fb;rp.name="Rapid";for(auto&p:rp.riverPoints)p.position.z+=400;rp.riverPoints[2].position.y=9.7f;rp.riverPoints[3].position.y=9.7f;uint64_t rid;w.createBody(rp,rid);CHECK(acquireRiverCurves(w)->find(rid)->falls.empty()&&buildFallMesh(*acquireRiverCurves(w)->find(rid)).indices.empty(),"a riffle is no fall and costs no mesh");
 }
 // W6d: the shape between the points, and editing them
 {WaterBody s;s.kind=WaterBodyKind::River;for(float x:{0.f,12.f,40.f,60.f,100.f})s.riverPoints.push_back(P(x,10-x/20,0,6,1,1.5f));
 auto c=buildRiverCurve(s);float off=0;for(auto&r:c.rings)off=std::max(off,std::fabs(r.center.y-(10-r.center.x/20)));
 CHECK(off<.01f&&c.pointAlong.size()==5,"steady slope over uneven points stays a slope: %.4f m",off);
 s.riverPoints[2].position.z=14;s.riverPoints[2].width=11;c=buildRiverCurve(s);bool order=true;for(size_t i=1;i<c.pointAlong.size();i++)order=order&&c.pointAlong[i]>c.pointAlong[i-1];
 CHECK(order&&std::fabs(c.pointAlong.back()-c.length)<1e-3f,"points lie in order along the river");
 float mnW=99,mxW=0;for(auto&r:c.rings){mnW=std::min(mnW,r.width);mxW=std::max(mxW,r.width);}CHECK(mnW>5.99f&&mxW<11.01f,"width never overshoots its points %.2f..%.2f",mnW,mxW);
 WaterRiverPoint np;size_t at=0;bool put=riverPointOnCurve(s,.5f*(c.pointAlong[1]+c.pointAlong[2]),np,at);WaterBody t=s;if(put)t.riverPoints.insert(t.riverPoints.begin()+at,np);auto d=buildRiverCurve(t);
 float dev=0;for(auto&r:c.rings){float best=99;for(auto&q:d.rings)best=std::min(best,std::hypot(q.center.x-r.center.x,q.center.z-r.center.z));dev=std::max(dev,best);}
 CHECK(put&&at==2&&dev<.9f,"inserting on the line keeps it: at %zu, off by %.2f m (rings are .75 apart)",at,dev);
 // hairpin tighter than the river is wide
 WaterBody h;h.kind=WaterBodyKind::River;h.riverPoints={P(0,2,0,10,1,1),P(30,2,0,10,1,1),P(33,2,3,10,1,1),P(30,2,6,10,1,1),P(0,2,6,10,1,1)};auto hc=buildRiverCurve(h);auto hm=buildRiverRibbonMesh(hc);
 int flip=0,tris=0;for(size_t i=0;i+2<hm.indices.size();i+=3){auto&a=hm.vertices[hm.indices[i]];auto&b=hm.vertices[hm.indices[i+1]];auto&e=hm.vertices[hm.indices[i+2]];float ar=(b.posX-a.posX)*(e.posZ-a.posZ)-(b.posZ-a.posZ)*(e.posX-a.posX);tris++;if(ar>1e-4f)flip++;}
 flip=std::min(flip,tris-flip);CHECK(flip*50<tris,"tight bend: %d of %d triangles folded",flip,tris);}
 printf("%d failures\n",fails);return fails;}
