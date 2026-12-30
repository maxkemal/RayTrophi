// HIZ-1: actual static packing helper, old-active-list oracle, static edit
// invalidation. Standalone test; never launches/links the renderer.
#include "../../RayTrophiStudio/source/src/Backend/ShapeRecords.h"
#include "../../RayTrophiStudio/source/include/DNA/ShapeStaticRevision.h"
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
struct V{float x,y,z;};
struct Delta{uint32_t vertex;V position,normal;};
struct Shape{float weight;std::vector<Delta> deltas;};
float fl(uint32_t q){float x;std::memcpy(&x,&q,4);return x;}
void add(V& p,V d,float w){p.x+=w*d.x;p.y+=w*d.y;p.z+=w*d.z;}
void normalize(V& v){float q=std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z);if(q>0){v.x/=q;v.y/=q;v.z/=q;}}
bool same(V a,V b){return std::memcmp(&a,&b,sizeof(V))==0;}
std::pair<V,V> evaluate(const std::vector<uint32_t>& words,size_t v,const std::vector<Shape>& shapes){
    const auto* row=words.data()+v*8;
    V p{fl(row[0]),fl(row[1]),fl(row[2])},n{fl(row[3]),fl(row[4]),fl(row[5])};
    for(uint32_t i=row[6];i<row[7];i+=7){
        const auto* d=words.data()+i;const float w=shapes[d[0]].weight;
        if(w==0)continue;
        add(p,{fl(d[1]),fl(d[2]),fl(d[3])},w);
        add(n,{fl(d[4]),fl(d[5]),fl(d[6])},w);
    }
    normalize(n);return {p,n};
}
int main(){
    namespace P=VulkanRT::ShapeRecords;
    std::vector<V> p={{1,2,3},{4,5,6},{-1,2,1},{1,0,0}},n={{0,1,0},{0,1,1},{0,1,0},{1,0,0}};
    std::vector<uint32_t> corners={0,1,2,2,1,3};
    std::vector<Shape> shapes={{.3f,{{0,{.1f,.2f,.3f},{0,.2f,.1f}},{2,{.1f,.2f,.3f},{.1f,0,0}},
        {0,{.01f,.02f,.03f},{.03f,0,0}}}},
        {0,{{2,{.4f,.2f,.1f},{.4f,.1f,0}},{3,{.1f,.4f,.2f},{.1f,.2f,0}}}},
        {-.5f,{{0,{.2f,.1f,.4f},{.1f,.3f,0}},{3,{.01f,.02f,.03f},{0,.1f,0}}}}};
    std::vector<uint32_t> words;
    const auto identity=[](size_t i){return i;};
    const auto corner=[&](size_t i){return corners[i];};
    const auto pack=[&](const auto& index,uint32_t count){return P::pack(p.data(),n.data(),p.size(),count,shapes,index,words);};
    unsigned tested=0;
    for(bool raster:{false,true}) {
        const uint32_t count=raster?uint32_t(corners.size()):uint32_t(p.size());
        if(raster)assert(pack(corner,count));else assert(pack(identity,count));
        const auto stable=words;const auto revision=DNA::readShapeStaticRevision();
        std::mt19937 rng(77);std::uniform_real_distribution<float> dist(-2,2);
        for(int frame=0;frame<1000;frame++){
            // Weight-only animation, explicit zero-to-active and signed dynamics.
            for(size_t k=0;k<shapes.size();k++)shapes[k].weight=(frame+k)%5==0?0.f:dist(rng);
            for(uint32_t v=0;v<count;v++){
                const size_t i=raster?corners[v]:v;V oldP=p[i],oldN=n[i];
                for(const auto& sh:shapes)if(sh.weight!=0)for(const auto& d:sh.deltas)if(d.vertex==i){
                    add(oldP,d.position,sh.weight);add(oldN,d.normal,sh.weight);
                }
                normalize(oldN);auto got=evaluate(words,v,shapes);
                assert(same(oldP,got.first)&&same(oldN,got.second));++tested;
            }
            assert(words==stable&&DNA::readShapeStaticRevision()==revision);
        }
    }
    const auto prior=words;
    // Same-length delta edit and unchanged-size base and corner mutations
    // must produce different static records; no size-only shortcut.
    shapes[0].deltas[0].position.x+=.05f;assert(pack(corner,corners.size()));assert(words!=prior);
    auto prev=words;p[0].x+=.2f;assert(pack(corner,corners.size()));assert(words!=prev);
    prev=words;std::swap(corners[0],corners[1]);assert(pack(corner,corners.size()));assert(words!=prev);
    const auto rev=DNA::readShapeStaticRevision();DNA::markShapeStaticChanged();
    assert(DNA::readShapeStaticRevision()==rev+1);
    assert(!pack(identity,uint32_t(P::MaxWords/8+1)));
    corners[0]=99;assert(!pack(corner,corners.size()));
    std::cout<<"PASS actual packing "<<tested<<" bit-exact outputs, 1000 frames x indexed/corners, static delta/base/index edits, epoch and invalid bounds\n";
}
