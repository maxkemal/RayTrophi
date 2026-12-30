#pragma once
// Private versioned anatomy transport, independent from Scene/GPU/UI.
// All non-index attribute vectors use lane-major SoA: x[0..n), y[0..n), z[0..n).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace CinematicAnatomy {
inline constexpr uint32_t version=1;
inline constexpr std::array<char,8> magic{{'R','T','A','N','A','T','0','1'}};
inline constexpr uint64_t maxFileBytes=512ull*1024ull*1024ull;
struct Joint { std::string name; int32_t parent=-1; std::array<float,3> rest{}; };
struct Part {
    std::string name;
    uint32_t vertexCount=0;
    bool dynamic=false;
    std::vector<uint32_t> triangles,joints; // triangles: triples; joints: 4 lanes
    // Static parts: p1/n1/effort/flesh/abdominal empty by contract. p1=p0 and n1=n0 conceptually.
    std::vector<float> weights,p0,p1,n0,n1,uv,effort,flesh,abdominal,color;
};
struct Asset { std::string species; std::vector<Joint> rig; std::vector<Part> parts; };
template<class T> inline T lane(const std::vector<T>& a,uint32_t n,uint32_t vertex,uint32_t component) { return a[size_t(component)*n+vertex]; }
inline const Part* part(const Asset& a,const std::string& name) {
    const auto it=std::find_if(a.parts.begin(),a.parts.end(),[&](const Part& p){return p.name==name;});
    return it==a.parts.end()?nullptr:&*it;
}
namespace Detail {
class Input {
    std::ifstream file;
public:
    uint64_t remaining=0;
    std::string error;
    Input(const std::filesystem::path& p,uint64_t n):file(p,std::ios::binary),remaining(n) { if(!file)error="cinematic_anatomy_open_failed"; }
    bool fail(const std::string& e){if(error.empty())error=e;return false;}
    bool bytes(void* p,size_t n) {
        if(!error.empty())return false;
        if(n>remaining)return fail("cinematic_anatomy_truncated");
        if(n&&!file.read(static_cast<char*>(p),static_cast<std::streamsize>(n)))return fail("cinematic_anatomy_truncated");
        remaining-=n;return true;
    }
    template<class T> bool scalar(T& v){return bytes(&v,sizeof(T));}
    bool string(std::string& s){
        uint32_t n=0;if(!scalar(n))return false;
        if(!n||n>128||n>remaining)return fail("cinematic_anatomy_invalid_string");
        s.resize(n);if(!bytes(s.data(),n))return false;
        if(std::any_of(s.begin(),s.end(),[](unsigned char c){return c<32||c>=127;}))return fail("cinematic_anatomy_invalid_string");
        return true;
    }
    template<class T> bool vector(std::vector<T>& v,uint64_t n){
        if(n>std::numeric_limits<size_t>::max()/sizeof(T)||n>remaining/sizeof(T))return fail("cinematic_anatomy_truncated_array");
        v.resize(static_cast<size_t>(n));return bytes(v.data(),v.size()*sizeof(T));
    }
    bool finite(const std::vector<float>& a){
        if(std::any_of(a.begin(),a.end(),[](float x){return !std::isfinite(x);}))return fail("cinematic_anatomy_nonfinite");
        return true;
    }
    bool bounded(const std::vector<float>& a,float lo,float hi){
        if(std::any_of(a.begin(),a.end(),[&](float x){return !std::isfinite(x)||x<lo||x>hi;}))return fail("cinematic_anatomy_attribute_range");
        return true;
    }
};
inline bool readPart(Input& in,Part& p,uint32_t nJ){
    uint32_t ni=0,flags=0;if(!in.string(p.name)||!in.scalar(p.vertexCount)||!in.scalar(ni)||!in.scalar(flags))return false;
    const bool dynamic=p.name=="skin"||p.name=="fascia"||p.name=="muscle";
    if(!(dynamic||p.name=="bone"||p.name=="eye")||flags>1||bool(flags)!=dynamic)return in.fail("cinematic_anatomy_invalid_part");
    p.dynamic=dynamic;const uint64_t n=p.vertexCount;
    if(n==0||n>2000000||ni<3||ni>12000000||ni%3)return in.fail("cinematic_anatomy_invalid_counts");
    // Static bone/eye serialize only real geometry and bind weights; missing
    // endpoint aliases mean p1=p0, n1=n0, and no motion coefficients.
    const uint64_t vertexBytes=(dynamic?45ull:19ull)*sizeof(uint32_t);
    if(uint64_t(ni)*sizeof(uint32_t)+n*vertexBytes>in.remaining)return in.fail("cinematic_anatomy_truncated_part");
    if(!in.vector(p.triangles,ni)||!in.vector(p.joints,n*4)||!in.vector(p.weights,n*4)||!in.vector(p.p0,n*3))return false;
    if(dynamic&&!in.vector(p.p1,n*3))return false;
    if(!in.vector(p.n0,n*3))return false;
    if(dynamic&&!in.vector(p.n1,n*3))return false;
    if(!in.vector(p.uv,n*2))return false;
    if(dynamic&&(!in.vector(p.effort,n*4)||!in.vector(p.flesh,n*4)||!in.vector(p.abdominal,n*12)))return false;
    if(!in.vector(p.color,n*3))return false;
    if(std::any_of(p.triangles.begin(),p.triangles.end(),[&](uint32_t x){return x>=n;}))return in.fail("cinematic_anatomy_invalid_triangle");
    if(std::any_of(p.joints.begin(),p.joints.end(),[&](uint32_t x){return x>=nJ;}))return in.fail("cinematic_anatomy_invalid_weight_joint");
    if(!in.bounded(p.weights,0,1)||!in.bounded(p.effort,0,1)||!in.bounded(p.uv,0,1)||!in.bounded(p.color,0,1)||
       !in.finite(p.p0)||!in.finite(p.p1)||!in.finite(p.n0)||!in.finite(p.n1)||!in.finite(p.flesh)||!in.finite(p.abdominal))return false;
    for(uint32_t i=0;i<p.vertexCount;++i){
        float sum=0;for(uint32_t j=0;j<4;++j)sum+=lane(p.weights,p.vertexCount,i,j);
        if(std::abs(sum-1.f)>2e-5f)return in.fail("cinematic_anatomy_weight_sum");
        if(dynamic){const float f=lane(p.flesh,p.vertexCount,i,3);if(f<0||f>1.00001f)return in.fail("cinematic_anatomy_flesh_range");}
    }
    return true;
}
} // namespace Detail

// The caller supplies the expected *species asset rig* in reference-size metres.
// Exact joint name/order/parent identity, and <=1 micrometre rest-position tolerance.
// The scene still validates its actual skeleton binding against these named roles.
inline bool read(const std::filesystem::path& path,const std::string& expectedSpecies,
                 const std::vector<Joint>& expectedRig,Asset& output,std::string& error) {
    error.clear();
    static_assert(sizeof(float)==4&&sizeof(uint32_t)==4&&std::numeric_limits<float>::is_iec559);
    if constexpr(std::endian::native!=std::endian::little){error="cinematic_anatomy_unsupported_endian";return false;}
    std::error_code ec;const auto size=std::filesystem::file_size(path,ec);
    if(ec){error="cinematic_anatomy_file_missing: "+path.string();return false;}
    if(size<24||size>maxFileBytes){error="cinematic_anatomy_file_size";return false;}
    try {
        Detail::Input in(path,size);Asset a;std::array<char,8> sig{};uint32_t ver=0,nJ=0,nP=0;
        auto done=[&](){error=in.error;return false;};
        if(!in.bytes(sig.data(),sig.size())||!in.scalar(ver))return done();
        if(sig!=magic||ver!=version){in.fail("cinematic_anatomy_bad_version");return done();}
        if(!in.string(a.species)||!in.scalar(nJ)||!in.scalar(nP))return done();
        if(expectedSpecies.empty()||a.species!=expectedSpecies){in.fail("cinematic_anatomy_species_mismatch");return done();}
        if(!nJ||nJ>1024||nJ!=expectedRig.size()||nP!=5){in.fail("cinematic_anatomy_rig_or_part_count_mismatch");return done();}
        a.rig.resize(nJ);std::unordered_set<std::string> names;
        for(uint32_t j=0;j<nJ;++j){auto& q=a.rig[j];const auto& ref=expectedRig[j];
            if(!in.string(q.name)||!in.scalar(q.parent)||!in.bytes(q.rest.data(),sizeof(float)*3))return done();
            if(!names.insert(q.name).second||q.name!=ref.name||q.parent!=ref.parent||q.parent>=int32_t(j)||q.parent<-1||((j==0)!=(q.parent==-1))){in.fail("cinematic_anatomy_rig_identity_mismatch: "+q.name);return done();}
            for(size_t k=0;k<3;++k)if(!std::isfinite(q.rest[k])||!std::isfinite(ref.rest[k])||std::abs(q.rest[k]-ref.rest[k])>1e-6f){in.fail("cinematic_anatomy_rig_rest_mismatch: "+q.name);return done();}
        }
        a.parts.resize(nP);names.clear();
        for(auto& p:a.parts){if(!Detail::readPart(in,p,nJ))return done();if(!names.insert(p.name).second){in.fail("cinematic_anatomy_duplicate_part");return done();}}
        if(in.remaining){in.fail("cinematic_anatomy_trailing_bytes");return done();}
        for(const char* n:{"skin","fascia","muscle","bone","eye"})if(!names.count(n)){in.fail("cinematic_anatomy_missing_part");return done();}
        output=std::move(a);return true;
    } catch(const std::exception& e){error=std::string("cinematic_anatomy_read_error: ")+e.what();return false;}
}
} // namespace CinematicAnatomy
