// Production guide batch vs the immutable 4a01d402 reference, real horse input
// generated from all three HIZ-2 grooms. No renderer, no IPC.
#include "HairGuideDynamicsMath.h"
#include "HairGuideDynamicsBaseline.h"
#include "HorseNeckContacts.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <cstring>
#include <stdexcept>
#include <numeric>
#include <omp.h>
using namespace Hair;
using Clock=std::chrono::steady_clock;
namespace N=GuideDynamics; namespace O=GuideDynamicsBaseline;
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
template<class M> void init(M& m,unsigned G,unsigned P,const Vec3* g,const Vec3* n){
    m.count=G;m.points=P;m.active.assign(G,1);m.goals.assign(g,g+G*P);m.normals.assign(n,n+G);m.p=m.prev=m.goals;m.lengths.resize(G*P);
    std::vector<Vec3> roots;for(unsigned j=0;j<G;++j){roots.push_back(g[j*P]);for(unsigned k=1;k<P;++k)m.lengths[j*P+k]=(g[j*P+k]-g[j*P+k-1]).length();}
    if constexpr(std::is_same_v<M,N::Model>)m.neighbors=N::neighborPairs(roots,m.active,.024f);
    else m.neighbors=O::neighborPairs(roots,m.active,.024f);
}
int main(int argc,char** argv){
 if(argc<2)return 2;std::ifstream f(argv[1],std::ios::binary);
 auto read=[&](void* p,size_t n){if(!f.read(static_cast<char*>(p),n))throw std::runtime_error("truncated");};
 unsigned H[4];read(H,16);auto [F,G,P,C]=H;
 if(F!=61||G!=2432||P!=16||C!=24)return 3;
 const unsigned gs[]={1312,224,896};unsigned starts[]={0,1312,1536};
 float spacing;read(&spacing,4);if(spacing!=.024f)return 4;
 std::vector<NeckContact::Pair> anchor(G*P);read(anchor.data(),anchor.size()*sizeof(anchor[0]));
 unsigned Q;read(&Q,4);std::vector<NeckContact::Plane> planes(Q);std::vector<Vec3> goals(G*P),ns(G);
 std::vector<N::Capsule> nc(C);std::vector<O::Capsule> oc(C);
 std::array<N::Model,3> nm;std::array<O::Model,3> om;std::array<N::Task,3> tasks;
 struct Contact {N::Model* m;const NeckContact::Pair* anchors;const NeckContact::Plane* planes;};std::array<Contact,3> contacts;
 N::Params nq;O::Params oq;nq.clear=oq.clear=.0005f;
 double oldMS=0,newMS=0,maxMS=0,postMs=0;unsigned long long values=0;
 omp_set_dynamic(0);if(argc>2)omp_set_num_threads(std::atoi(argv[2]));
 auto project=[&](auto& m,unsigned j){
    for(unsigned gi=0;gi<m.count;++gi){auto b=size_t(gi)*P;
        NeckContact::project(m.p.data()+b,m.prev.data()+b,anchor.data()+size_t(starts[j])*P+b,P,.004f,[&](unsigned i){return planes[i];});}
 };
 for(unsigned k=0;k<F;++k){
    read(goals.data(),goals.size()*12);read(ns.data(),ns.size()*12);read(nc.data(),C*28);read(planes.data(),Q*24);
    for(unsigned i=0;i<C;++i)oc[i]={nc[i].a,nc[i].b,nc[i].radius};
    for(unsigned j=0;j<3;++j){const auto g=goals.data()+starts[j]*P;const auto n=ns.data()+starts[j];
        if(!k){init(om[j],gs[j],P,g,n);init(nm[j],gs[j],P,g,n);}
        else{om[j].goals.assign(g,g+gs[j]*P);nm[j].goals=om[j].goals;om[j].normals.assign(n,n+gs[j]);nm[j].normals=om[j].normals;}
        tasks[j]={&nm[j],&nc,nq,{}};contacts[j]={&nm[j],anchor.data()+size_t(starts[j])*P,planes.data()};
        tasks[j].postContext=&contacts[j];tasks[j].post=[](const void* x,unsigned gi){auto& c=*static_cast<const Contact*>(x);auto b=size_t(gi)*c.m->points;NeckContact::project(c.m->p.data()+b,c.m->prev.data()+b,c.anchors+b,c.m->points,.004f,[&](unsigned i){return c.planes[i];});};
    }
    auto timer=Clock::now();
    if(k){for(unsigned j=0;j<3;++j){om[j].simulate(oq,oc,{});project(om[j],j);}oldMS+=ms(timer);}
    else for(unsigned j=0;j<3;++j)project(om[j],j);
    timer=Clock::now();if(k)N::Model::simulateBatch(tasks.data(),3);
    if(!k)for(unsigned j=0;j<3;++j)project(nm[j],j);
    if(k){newMS+=ms(timer);maxMS=std::max(maxMS,ms(timer));}
    for(unsigned j=0;j<3;++j){auto& a=om[j];auto& b=nm[j];
        for(auto pair:{std::pair{&a.p,&b.p},std::pair{&a.prev,&b.prev}}){
            if(std::memcmp(pair.first->data(),pair.second->data(),a.size()*12)){
                for(unsigned i=0;i<a.size();++i)if(std::memcmp(&(*pair.first)[i],&(*pair.second)[i],12)){
                    std::cerr<<"DIFF tick "<<k<<" group "<<j<<" control "<<i<<"\n";return 5;
                }
            }
            values+=a.size()*3;
        }
    }
 }
 std::cout<<"BIT_EXACT "<<values<<" floats, "<<F<<" poses, "<<G<<" guides, threads "<<omp_get_max_threads()<<"\n";
 std::cout<<"reference_ms_per_tick "<<oldMS/(F-1)<<" batch_ms_per_tick "<<newMS/(F-1)<<" including_parallel_contact "<<1<<" max_ms "<<maxMS<<"\n";
}
