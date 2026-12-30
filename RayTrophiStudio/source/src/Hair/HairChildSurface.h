#pragma once
// Private, per-upload surface snapshot. No persistent child/triangle facades or
// new GPU descriptor: the packed lanes append to the existing guide buffer.
#include "Hair/HairSystem.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "DNA/MeshShapes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <atomic>
#include <memory>
#include <unordered_map>

namespace Hair::ChildSurface {
constexpr uint32_t none = 0xffffffffu;
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed * 747796405u + 2891336453u) {}
    float next() { s = s * 747796405u + 2891336453u; uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; w = (w >> 22u) ^ w; return float(w >> 8u) * (1.0f / 16777216.0f); }
};
// Vec3::normalize intentionally zeroes vectors shorter than 1 mm; for
// 2-8 mm hair and sub-mm triangle edges that is not a unit direction. Match GLSL.
inline Vec3 unit(const Vec3& a, const Vec3& fallback) { float d=a.length_squared(); return d>1e-16f ? a*(1.f/std::sqrt(d)) : fallback; }
inline Vec3 tangent(const Vec3& e, const Vec3& n) { return unit(e - n * Vec3::dot(e, n), unit(Vec3::cross(n, std::abs(n.y) < .9f ? Vec3(0,1,0) : Vec3(1,0,0)), Vec3(1,0,0))); }
inline Vec3 align(const Vec3& x, const Vec3& a, const Vec3& b, const Vec3& t) {
    const float c = std::clamp(Vec3::dot(a,b), -1.f, 1.f);
    if (c < -.9999f) { const Vec3 axis = tangent(t,a); return axis * (2.f * Vec3::dot(axis,x)) - x; }
    Vec3 v = Vec3::cross(a,b); return x + Vec3::cross(v,x) + Vec3::cross(v,Vec3::cross(v,x)) * (1.f / (1.f+c));
}
inline float bits(uint32_t v) { float f; std::memcpy(&f,&v,4); return f; }
struct Vertex {
    Vec3 rest, p, n, dir, color;
    float len = -1.f; // absent; < .001 in an authored map means bare skin
    bool hasDir = false, hasColor = false;
};
// Owned for unbound/import/fixture surfaces; cached groom surfaces share one
// immutable mesh snapshot. Mutable fixture/build access performs COW.
class VertexArray {
    std::vector<Vertex> owned;
    std::shared_ptr<const std::vector<Vertex>> shared;
    void writable(){if(shared){owned=*shared;shared.reset();}}
public:
    const std::vector<Vertex>& read()const{return shared?*shared:owned;}
    void share(std::shared_ptr<const std::vector<Vertex>> v){owned.clear();shared=std::move(v);}
    size_t size()const{return read().size();}
    bool empty()const{return read().empty();}
    const Vertex& operator[](size_t i)const{return read()[i];}
    Vertex& operator[](size_t i){writable();return owned[i];}
    auto begin()const{return read().begin();} auto end()const{return read().end();}
    auto begin(){writable();return owned.begin();} auto end(){writable();return owned.end();}
    void resize(size_t n){writable();owned.resize(n);}
    void push_back(const Vertex& v){writable();owned.push_back(v);}
    template<class It> void insert(std::vector<Vertex>::iterator at,It a,It b){writable();owned.insert(at,a,b);}
};
inline std::atomic<uint64_t> rasterVersionCounter{1};
inline uint64_t nextRasterVersion(){return rasterVersionCounter.fetch_add(1,std::memory_order_relaxed);}
inline std::shared_ptr<const std::vector<float>> staticVertexLanes(const std::vector<Vertex>& v) {
    auto data=std::make_shared<std::vector<float>>(v.size()*8);
    auto* out=data->data();
    #pragma omp parallel for schedule(static) if(v.size()>=8192)
    for(int i=0;i<int(v.size());++i){const auto& x=v[i];float* a=out+size_t(i)*8;
        a[0]=x.rest.x;a[1]=x.rest.y;a[2]=x.rest.z;a[3]=x.len;
        a[4]=x.color.x;a[5]=x.color.y;a[6]=x.color.z;a[7]=x.hasColor?1.f:0.f;}
    return data;
}
// Index map stored as *numeric* float, deliberately not an IEEE bit-cast.
// All permitted corner indices are exactly representable (<2^24); -1 is
// the unreferenced marker. Same production builder is used in native tests.
template<class IndexContainer>
inline std::shared_ptr<const std::vector<float>> buildRasterGatherMap(size_t n,const IndexContainer& indices,const Vec3* dir){
    if(indices.size()>=16777216u)return {};
    auto map=std::make_shared<std::vector<float>>(n*8,0.f);
    for(size_t v=0;v<n;++v)(*map)[8*v]=-1.f;
    for(size_t c=0;c<indices.size();++c){const auto v=indices[c];if(v>=n)return {};float& first=(*map)[size_t(v)*8];if(first<0.f)first=float(c);}
    if(dir)for(size_t v=0;v<n;++v){auto* a=map->data()+v*8;a[1]=dir[v].x;a[2]=dir[v].y;a[3]=dir[v].z;a[4]=1.f;}
    return map;
}
struct Face { std::array<uint32_t,3> v; float cdf = 0; uint32_t slot; uint16_t material = 0; std::array<Vec2,3> uv; };
struct Node { Vec3 p; uint32_t guide, left=none, right=none, axis=0; };
struct Sample {
    uint32_t face=none, guides[3]{none,none,none}; float weight[3]{0,0,0};
    float u=0,v=0, len=-1; Vec3 root, n, t, dir, color; bool hasDir=false, hasColor=false;
};
inline Matrix4x4 skinMatrix(const std::vector<std::pair<int,float>>& weights, const std::vector<Matrix4x4>* palette) {
    if (!palette || palette->empty()) return Matrix4x4::identity();
    float sum=0; for (auto [i,w]:weights) if (i>=0 && size_t(i)<palette->size() && w>1e-7f) sum+=w;
    if (sum < 1e-5f) return Matrix4x4::identity();
    Matrix4x4 m=Matrix4x4::zero(); for(auto [i,w]:weights) if(i>=0&&size_t(i)<palette->size()&&w>1e-7f)
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) m.m[r][c]+=(*palette)[i].m[r][c]*(w/sum);
    return m;
}
// Exact ordered weight tuples, not quantized or merged influences. Sharing
// the IDENTICAL blend/inverse is an optimization of the CPU contact lane only.
struct SkinTupleCache {
    using Weights=std::vector<std::vector<std::pair<int,float>>>;
    struct Key {std::array<uint32_t,9> words{};bool operator==(const Key&)const=default;};
    struct Hash {size_t operator()(const Key& k)const{uint64_t h=1469598103934665603ull;for(auto x:k.words)h=(h^x)*1099511628211ull;return size_t(h);}};
    std::vector<uint32_t> vertex,representative;
    std::vector<Matrix4x4> matrix,normal;
    std::vector<uint8_t> seen;
    std::vector<uint32_t> jobs;
    bool build(const Weights& weights){
        vertex.clear();representative.clear();matrix.clear();normal.clear();seen.clear();jobs.clear();
        std::unordered_map<Key,uint32_t,Hash> keys;keys.reserve(weights.size());vertex.resize(weights.size());
        for(uint32_t i=0;i<weights.size();++i){
            const auto& row=weights[i];if(row.size()>4){vertex.clear();return false;}
            Key key{};key.words[0]=uint32_t(row.size());
            for(size_t j=0;j<row.size();++j){key.words[1+2*j]=uint32_t(row[j].first);std::memcpy(&key.words[2+2*j],&row[j].second,4);}
            auto [it,inserted]=keys.emplace(key,uint32_t(representative.size()));
            if(inserted)representative.push_back(i);vertex[i]=it->second;
        }
        matrix.resize(representative.size());normal.resize(representative.size());seen.resize(representative.size());return true;
    }
    void prepare(const Weights& weights,const std::vector<Matrix4x4>* palette,const std::vector<uint32_t>& demand){
        std::fill(seen.begin(),seen.end(),0);jobs.clear();jobs.reserve(representative.size());
        for(auto v:demand){const auto k=vertex[v];if(!seen[k]){seen[k]=1;jobs.push_back(k);}}
        #pragma omp parallel for schedule(static)
        for(int i=0;i<int(jobs.size());++i){const auto k=jobs[i];matrix[k]=skinMatrix(weights[representative[k]],palette);normal[k]=matrix[k].inverse().transpose();}
    }
};
// Canonical shape deltas are immutable between geometry-generation changes.
// Transpose the CPU reference's shape-major walk into exact per-vertex rows.
// Every contribution remains in its original shape/delta order.
struct ShapeDemandRows {
    struct Entry{uint32_t shape,delta;};
    std::vector<uint32_t> offsets;std::vector<Entry> entries;
    std::vector<std::pair<const void*,size_t>> stamps;
    bool matches(const DNA::GeometryDetail& g)const{
        if(offsets.size()!=g.get_vertex_count()+1||stamps.size()!=g.shapes.size())return false;
        for(size_t i=0;i<stamps.size();++i)if(stamps[i]!=std::pair<const void*,size_t>{g.shapes[i].deltas.data(),g.shapes[i].deltas.size()})return false;return true;
    }
    void build(const DNA::GeometryDetail& g){
        size_t n=g.get_vertex_count();offsets.assign(n+1,0);stamps.clear();entries.clear();
        for(const auto& shape:g.shapes){stamps.emplace_back(shape.deltas.data(),shape.deltas.size());for(const auto& d:shape.deltas)if(d.vertex<n)++offsets[d.vertex+1];}
        for(size_t i=1;i<offsets.size();++i)offsets[i]+=offsets[i-1];entries.resize(offsets.back());auto pos=offsets;
        for(uint32_t s=0;s<g.shapes.size();++s)for(uint32_t d=0;d<g.shapes[s].deltas.size();++d){auto v=g.shapes[s].deltas[d].vertex;if(v<n)entries[pos[v]++]={s,d};}
    }
    void evaluate(const DNA::GeometryDetail& g,size_t i,Vec3& p,Vec3& n,bool normal)const{
        for(uint32_t k=offsets[i];k<offsets[i+1];++k){auto e=entries[k];const auto& s=g.shapes[e.shape];if(s.weight==0)continue;const auto& d=s.deltas[e.delta];p+=d.position*s.weight;if(normal)n+=d.normal*s.weight;}
        if(normal)n=n.normalize();
    }
};
// The reference P is ShapeBase + normalized per-VERTEX LBS, not LBS of a
// barycentric point with interpolated weights (cross terms are wrong).
inline std::vector<Vertex> meshVertices(const DNA::GeometryDetail& g,const Matrix4x4& bindXf,const Matrix4x4& toLocal,const Matrix4x4& currentXf,const std::vector<Matrix4x4>* palette,bool useMap,const std::vector<uint32_t>* demand=nullptr,const std::vector<Vertex>* prior=nullptr,const SkinTupleCache* tuples=nullptr,const ShapeDemandRows* rows=nullptr) {
    const size_t count=g.get_vertex_count();
    const Vec3* rest=g.get_positions_orig(); if(!rest) rest=g.get_positions();
    const Vec3* bp=rest; const Vec3* bn=g.get_normals_orig(); if(!bn) bn=g.get_normals();
    DNA::ShapeBase shape;
    const bool sparse=demand&&prior&&prior->size()==count;
    bool shapeSparse=sparse&&rows&&rows->matches(g)&&palette&&!g.shapes.empty()&&bp;
    if(shapeSparse&&bp==g.get_positions_orig()&&g.get_positions_orig_count()<count)return {};
    if(shapeSparse&&bn&&bn==g.get_normals_orig()&&g.get_core_attribute_count(DNA::Attr::N_orig)<count)bn=nullptr;
    // A rigid edited mesh has live P/N but may still carry P_orig/N_orig.
    // Only reconstruct a bind pose where a skin or ShapeBase actually exists.
    if(!shapeSparse){if(palette && (!g.skin_weights.empty() || !g.shapes.empty())) shape.evaluate(g,bp,bn); else { bp=g.get_positions(); bn=g.get_normals(); }}
    if(!bp||!rest) return {};
    const float* len=useMap?g.get_attribute_data<float>("fur_length"):nullptr;
    const Vec3* dir=useMap?g.get_attribute_data<Vec3>("fur_dir"):nullptr;
    const Vec3* col=useMap?g.get_attribute_data<Vec3>("coat_color"):nullptr;
    Matrix4x4 x=toLocal*currentXf; Matrix4x4 nx=x.inverse().transpose();
    // Optional test-only full ShapeBase oracle, never in ordinary frames.
    if(shapeSparse){static thread_local unsigned checked=0;const char* path=std::getenv("RAYTROPHI_HAIR_SURFACE_VERIFY");if(path&&checked<8){
        const Vec3* fp=bp;const Vec3* fn=bn;shape.evaluate(g,fp,fn);size_t mismatch=0;double worst=0;
        for(auto i:*demand){Vec3 p=bp[i],n=bn?bn[i]:Vec3(0,1,0);rows->evaluate(g,i,p,n,bn!=nullptr);mismatch+=std::memcmp(&p,fp+i,12)!=0||(fn&&std::memcmp(&n,fn+i,12)!=0);worst=std::max(worst,double((p-fp[i]).length())*1000.);}
        if(auto* f=std::fopen(path,"a")){std::fprintf(f,"shape %u demand %zu / %zu mismatch %zu max_mm %.9g\n",checked++,demand->size(),count,mismatch,worst);std::fclose(f);}
        if(mismatch){shapeSparse=false;bp=fp;bn=fn;}
    }}
    std::vector<Vertex> out=sparse?*prior:std::vector<Vertex>(count);
    const size_t work=sparse?demand->size():count;
    #pragma omp parallel for schedule(static)
    for(int j=0;j<int(work);++j) {
        const size_t i=sparse?(*demand)[j]:size_t(j);
        Vertex& v=out[i]; Matrix4x4 m=Matrix4x4::identity(),nm;
        if(tuples){const auto k=tuples->vertex[i];m=tuples->matrix[k];nm=tuples->normal[k];}
        else {if(palette && i<g.skin_weights.size())m=skinMatrix(g.skin_weights[i],palette);nm=m.inverse().transpose();}
        Vec3 shapedP=bp[i],shapedN=bn?bn[i]:Vec3(0,1,0);if(shapeSparse)rows->evaluate(g,i,shapedP,shapedN,bn!=nullptr);
        v.rest=bindXf.transform_point(rest[i]); v.p=x.transform_point(m.transform_point(shapedP));
        v.n=unit(nx.transform_vector(nm.transform_vector(shapedN)),Vec3(0,1,0));
        if(len) v.len=len[i]; if(dir) {v.hasDir=true; v.dir=x.transform_vector(m.transform_vector(dir[i]));}
        if(col){v.hasColor=true;v.color=col[i];}
    }
    return out;
}
inline std::vector<Vertex> meshVertices(const TriangleMesh& mesh,const Matrix4x4& bindXf,const Matrix4x4& toLocal,const Matrix4x4& currentXf,const std::vector<Matrix4x4>* palette,bool useMap) {
    return meshVertices(*mesh.geometry,bindXf,toLocal,currentXf,palette,useMap);
}
struct Surface {
    VertexArray vertices; std::vector<Face> faces, allFaces;
    // Non-zero versions only for verified static data; fallback/legacy uses a
    // fresh version per batch. RT append below keeps its exact legacy ABI.
    uint64_t rasterBindVersion=0,rasterMeshVersion=0;
    std::shared_ptr<const std::vector<float>> rasterFaceNodes,rasterStaticVertices;
    std::shared_ptr<const std::vector<Vertex>> rasterPoseVertices;
    bool rasterUseMap=true;
    const void* rasterGeometry=nullptr;
    uint64_t rasterGatherMapVersion=0,rasterGatherScratchVersion=0;
    std::shared_ptr<const std::vector<float>> rasterGatherMap,rasterGatherScratch;
    Matrix4x4 rasterCurrentXf;
    uint64_t rasterGoalVersion=0;
    std::shared_ptr<const std::vector<float>> rasterGoalRecords;
    std::vector<uint32_t> slotFace; std::vector<Node> nodes;
    bool valid() const {return !faces.empty()&&!nodes.empty();}
    bool hasSurface() const {return !allFaces.empty()||valid();}
    // Root lanes are in guide.points space; applying groom.transform exactly
    // once returns world position, for rigid, posed, and dynamic grooms alike.
    explicit Surface(const HairGroom& g,const std::vector<Matrix4x4>* palette=nullptr,bool buildGuides=true) {
        auto locked=g.bound.lockMeshes(); const bool skinned=g.bound.hasSkinData();
        const Matrix4x4 toLocal=skinned?Matrix4x4::identity():g.transform.inverse();
        const Matrix4x4 bind=skinned?g.initialMeshTransform:Matrix4x4::identity();
        std::unordered_map<const TriangleMesh*,uint32_t> offsets;
        slotFace.assign(g.bound.size(),none); allFaces.reserve(g.bound.size());
        for(size_t slot=0;slot<g.bound.size();++slot){
            Triangle scratch; const Triangle* tri=g.bound.resolve(locked,slot,scratch); if(!tri) continue;
            Face f{}; f.slot=uint32_t(slot); f.material=tri->getMaterialID();
            for(int j=0;j<3;++j) f.uv[j]=tri->t_ref(j);
            if(tri->parentMesh && tri->parentMesh->geometry){
                const auto& mesh=*tri->parentMesh; const auto& geom=*mesh.geometry;
                size_t off=size_t(tri->faceIndex)*3; if(off+2>=geom.indices.size()) continue;
                auto [it,inserted]=offsets.emplace(&mesh,uint32_t(vertices.size()));
                if(inserted){auto v=meshVertices(mesh,bind,toLocal,tri->getTransformMatrix(),palette,g.params.useMeshMap); if(v.empty()){offsets.erase(it);continue;} vertices.insert(vertices.end(),v.begin(),v.end());}
                for(int j=0;j<3;++j) f.v[j]=it->second+geom.indices[off+j];
                if(f.v[0]>=vertices.size()||f.v[1]>=vertices.size()||f.v[2]>=vertices.size()) continue;
            } else {
                const Matrix4x4 x=toLocal*tri->getTransformMatrix(), nx=x.inverse().transpose();
                for(int j=0;j<3;++j){Vertex v; auto m=skinMatrix(tri->getSkinBoneWeights(j),palette); v.rest=bind.transform_point(tri->getOriginalVertexPosition(j));
                    const bool posed=palette&&!tri->getSkinBoneWeights(j).empty();
                    v.p=x.transform_point(posed?m.transform_point(tri->getOriginalVertexPosition(j)):tri->getVertexPosition(j));
                    v.n=unit(nx.transform_vector(posed?m.inverse().transpose().transform_vector(tri->getOriginalVertexNormal(j)):tri->getVertexNormal(j)),Vec3(0,1,0));
                    f.v[j]=uint32_t(vertices.size()); vertices.push_back(v);}
            }
            slotFace[slot]=uint32_t(allFaces.size()); allFaces.push_back(f);
        }
        if(buildGuides)buildSampling(g);
    }
    void buildSampling(const HairGroom& g){
        const auto& vertices=this->vertices.read(); // no detach during static read
        faces.clear();nodes.clear();faces.reserve(allFaces.size());double total=0;std::vector<double> cumulative;cumulative.reserve(allFaces.size());
        for(const auto& f:allFaces){
            const Vertex &a=vertices[f.v[0]],&b=vertices[f.v[1]],&c=vertices[f.v[2]];
            float area=.5f*Vec3::cross(b.rest-a.rest,c.rest-a.rest).length();
            if(a.len>=0 && b.len>=0 && c.len>=0){if((std::max)({a.len,b.len,c.len})<.001f) continue;
                const float avg=(a.len+b.len+c.len)/3.f; area*=std::clamp((std::max)(g.params.length,.02f)/(std::max)(avg,.005f),1.f,4.f);}
            if(!(area>1e-14f)||!std::isfinite(area))continue;
            total+=area; cumulative.push_back(total); faces.push_back(f);
        }
        if(total<=0)return;
        for(size_t i=0;i<faces.size();++i) faces[i].cdf=float(cumulative[i]/total);
        faces.back().cdf=1.f;
        std::vector<Node> src; src.reserve(g.guides.size());
        for(uint32_t i=0;i<g.guides.size();++i){const auto& s=g.guides[i];if(s.points.size()<2)continue; Vec3 p=s.baseRootPos;
            const Face* f=boundFace(s.triangleIndex); if(f){float u=s.barycentricUV.u,v=s.barycentricUV.v;p=mix(*f,&Vertex::rest,u,v);}
            src.push_back({p,i});}
        nodes.reserve(src.size()); build(src,0,src.size(),0);
    }
    Surface()=default; // isolated geometric/packing tests
    const Face* boundFace(uint32_t slot)const{return slot<slotFace.size()&&slotFace[slot]!=none?&allFaces[slotFace[slot]]:nullptr;}
    Vec3 mix(const Face& f,Vec3 Vertex::*field,float u,float v)const{return (vertices[f.v[0]].*field)*(1.f-u-v)+(vertices[f.v[1]].*field)*u+(vertices[f.v[2]].*field)*v;}
    uint32_t build(std::vector<Node>& a,size_t lo,size_t hi,uint32_t depth){if(lo>=hi)return none;uint32_t axis=depth%3;size_t mid=lo+(hi-lo)/2;
        std::nth_element(a.begin()+lo,a.begin()+mid,a.begin()+hi,[axis](const Node& x,const Node& y){return x.p[axis]<y.p[axis]||(x.p[axis]==y.p[axis]&&x.guide<y.guide);});
        uint32_t id=uint32_t(nodes.size());nodes.push_back(a[mid]);nodes[id].axis=axis;uint32_t l=build(a,lo,mid,depth+1),r=build(a,mid+1,hi,depth+1);nodes[id].left=l;nodes[id].right=r;return id;}
    void nearest(const Vec3& p,Sample& s)const{float d[3]{1e30f,1e30f,1e30f};uint32_t stack[64]{0};float bound[64]{0};int n=1;
        while(n){--n;uint32_t id=stack[n];if(id==none||bound[n]>d[2])continue;const Node& nd=nodes[id];float ds=(p-nd.p).length_squared();
            for(int i=0;i<3;++i)if(ds<d[i]||(ds==d[i]&&nd.guide<s.guides[i])){for(int j=2;j>i;--j){d[j]=d[j-1];s.guides[j]=s.guides[j-1];}d[i]=ds;s.guides[i]=nd.guide;break;}
            float delta=p[nd.axis]-nd.p[nd.axis];uint32_t nearNode=delta<=0?nd.left:nd.right,farNode=delta<=0?nd.right:nd.left;
            if(farNode!=none&&delta*delta<=d[2]){stack[n]=farNode;bound[n++]=delta*delta;}if(nearNode!=none){stack[n]=nearNode;bound[n++]=0;}}
        float sum=0;for(int i=0;i<3;++i){if(s.guides[i]!=none){s.weight[i]=1.f/(std::max)(d[i],1e-8f);sum+=s.weight[i];}else s.guides[i]=s.guides[0];}for(float& w:s.weight)w/=sum;
    }
    void evaluatePose(const Face& f,float u,float v,Sample& s)const{
        const auto &a=vertices[f.v[0]],&b=vertices[f.v[1]],&c=vertices[f.v[2]];
        s.root=mix(f,&Vertex::p,u,v);s.n=unit(mix(f,&Vertex::n,u,v),unit(Vec3::cross(b.p-a.p,c.p-a.p),Vec3(0,1,0)));s.t=tangent(b.p-a.p,s.n);
        s.hasDir=a.hasDir&&b.hasDir&&c.hasDir;s.dir=mix(f,&Vertex::dir,u,v);s.hasColor=a.hasColor&&b.hasColor&&c.hasColor;s.color=mix(f,&Vertex::color,u,v);
    }
    bool sample(Rng& rng,Sample& s)const{if(!valid())return false;
        // Deterministic rejection clips partially bare triangles without moving
        // accepted roots off the triangle, and preserves map density weighting.
        for(int trial=0;trial<32;++trial){float r=rng.next(),u=rng.next(),v=rng.next();if(u+v>1.f){u=1.f-u;v=1.f-v;}
            auto it=std::upper_bound(faces.begin(),faces.end(),r,[](float a,const Face& f){return a<f.cdf;});size_t i=(std::min)(size_t(it-faces.begin()),faces.size()-1);const Face& f=faces[i];
            const Vertex &a=vertices[f.v[0]],&b=vertices[f.v[1]],&c=vertices[f.v[2]];float w=1.f-u-v;
            s.len=a.len*w+b.len*u+c.len*v;if(a.len>=0&&b.len>=0&&c.len>=0&&s.len<.001f)continue;
            evaluatePose(f,u,v,s);
            s.u=u;s.v=v;s.face=uint32_t(i);nearest(mix(f,&Vertex::rest,u,v),s);return true;
        }return false;
    }
    std::shared_ptr<const std::vector<float>> staticFaceNodeLanes()const{
        auto data=std::make_shared<std::vector<float>>((faces.size()+2*nodes.size())*4);
        float* p=data->data();for(const auto& f:faces){*p++=f.cdf;*p++=bits(f.v[0]);*p++=bits(f.v[1]);*p++=bits(f.v[2]);}
        for(const auto& n:nodes){*p++=n.p.x;*p++=n.p.y;*p++=n.p.z;*p++=bits(n.guide);
            *p++=bits(n.left);*p++=bits(n.right);*p++=bits(n.axis);*p++=0.f;}
        return data;
    }
    // All offsets relative to the header after guideCount*P, so the existing
    // ping-pong guideOffset rebasing also rebases the added data.
    void append(std::vector<float>& out,const HairGroom& g)const{
        auto lane=[&](float a,float b,float c,float d){out.insert(out.end(),{a,b,c,d});};auto v4=[&](const Vec3& v,float w){lane(v.x,v.y,v.z,w);};
        const uint32_t vb=2+uint32_t(faces.size()), kb=vb+5*uint32_t(vertices.size()), mb=kb+2*uint32_t(nodes.size());
        lane(bits(valid()?uint32_t(faces.size()):0u),bits(vb),bits(kb),bits(mb));lane(g.params.length,g.params.lengthVariation,g.params.lift,0.f);
        for(const auto& f:faces) lane(f.cdf,bits(f.v[0]),bits(f.v[1]),bits(f.v[2]));
        for(const auto& v:vertices){v4(v.rest,v.len);v4(v.p,0);v4(v.n,0);v4(v.dir,v.hasDir?1.f:0.f);v4(v.color,v.hasColor?1.f:0.f);}
        for(const auto& nd:nodes){v4(nd.p,bits(nd.guide));lane(bits(nd.left),bits(nd.right),bits(nd.axis),0);}
        for(const auto& s:g.guides)lane(s.baseLength,s.clumpScale,0,0);
    }
};
// For the CPU materialization performed inside the skinned update, reuse its
// exact current palette. Renderer uploads receive the same palette explicitly.
inline thread_local const std::vector<Matrix4x4>* activePalette=nullptr;
struct PaletteScope{const std::vector<Matrix4x4>* old;explicit PaletteScope(const std::vector<Matrix4x4>& p):old(activePalette){activePalette=&p;}~PaletteScope(){activePalette=old;}};
inline void generateSampled(HairStrand& child,const HairGroom& g,const Surface& surface,const Sample& s,Rng& rng){
    const Face& f=surface.faces[s.face];const HairStrand& a=g.guides[s.guides[0]];child.type=StrandType::INTERPOLATED;child.materialID=a.materialID;child.meshMaterialID=f.material;
    child.triangleIndex=f.slot;child.barycentricUV=Vec2(s.u,s.v);child.baseRootPos=s.root;child.rootNormal=s.n;
    child.rootUV=Vec2(f.uv[0].u*(1.f-s.u-s.v)+f.uv[1].u*s.u+f.uv[2].u*s.v,f.uv[0].v*(1.f-s.u-s.v)+f.uv[1].v*s.u+f.uv[2].v*s.v);
    child.hasCoatColor=s.hasColor||a.hasCoatColor;child.coatColor=s.hasColor?s.color:a.coatColor;child.randomSeed=rng.next();float variation=1.f+(rng.next()-.5f)*2.f*g.params.lengthVariation;
    const uint32_t P=g.params.pointsPerStrand;auto pt=[&](int k,uint32_t p)->const HairPoint&{auto& points=g.guides[s.guides[k]].points;return points[(std::min)(size_t(p),points.size()-1)];};
    auto blend=[&](uint32_t p){Vec3 q(0,0,0);for(int k=0;k<3;++k)q=q+(pt(k,p).position-pt(k,0).position)*s.weight[k];return q;};
    Vec3 aDir=unit(blend(1),s.n),bDir=s.hasDir?unit(unit(s.dir,s.n)*(1.f-std::clamp(g.params.lift,0.f,1.f))+s.n*std::clamp(g.params.lift,0.f,1.f),s.n):aDir;
    float base=0,clump=0;Vec3 center(0,0,0);for(int k=0;k<3;++k){base+=g.guides[s.guides[k]].baseLength*s.weight[k];clump+=g.guides[s.guides[k]].clumpScale*s.weight[k];center=center+pt(k,0).position*s.weight[k];}
    float scale=s.len>=0?g.params.length*s.len*variation/(std::max)(base,1e-6f):1.f;child.baseLength=base*scale;
    Vec3 pull=center-s.root;float d=pull.length();if(d>g.params.childRadius&&d>0.f)pull=pull*(g.params.childRadius/d);
    Vec3 bit=Vec3::cross(s.n,s.t);child.points.resize(P);for(uint32_t p=0;p<P;++p){float t=float(p)/float((std::max)(P-1,1u));Vec3 q=blend(p);if(s.hasDir)q=align(q,aDir,bDir,s.t);Vec3 pos=s.root+q*scale+pull*(g.params.clumpiness*clump*t*t);
        if(g.params.frizz>0.f){float jx=rng.next()-.5f,jy=rng.next()-.5f,jz=rng.next()-.5f;pos=pos+(s.t*jx+bit*jy+s.n*jz)*(g.params.frizz*t*.01f);}
        float radius=0;for(int k=0;k<3;++k)radius+=pt(k,p).radius*s.weight[k];child.points[p].v_coord=t;child.points[p].position=pos;child.points[p].radius=radius*(.7f+.3f*rng.next());}
    child.rootRadius=child.points.empty()?0.f:child.points[0].radius;
}
inline void generate(HairStrand& child,const HairGroom& g,const Surface& surface,uint32_t gi,uint32_t ci,uint32_t seed){
    if(!surface.valid()){if(surface.hasSurface())child.points.clear();else generateChildStrand(child,g.guides[gi],gi,ci,g.params,seed);return;}
    Rng rng(seed+gi*2654435761u+(ci+1u)*2246822519u);Sample s;child.points.clear();if(!surface.sample(rng,s))return;
    generateSampled(child,g,surface,s,rng);
}
}
