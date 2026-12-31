#pragma once
// Private 144-byte/groom material table. Existing 32-byte line vertex ABI:
// position.xyz, encoded material/strand coordinate, diameter, raw coat RGB24 + two deterministic randoms.
// No new per-segment buffers or RT material/geometry changes.
#include "Hair/HairBSDF.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
namespace Hair::RasterMaterial {
inline constexpr uint32_t Legacy=UINT32_MAX;
struct alignas(16) Record {
    float surface[4]{.3f,.3f,1.55f,.034906585f}; // longitudinal/radial roughness, eta, cuticle radians
    float weights[4]{0,.5f,0,1};                // specular tint, softness, coat, self-shadow proxy
    float tint[4]{1,1,1,0};
    float coatTint[4]{1,1,1,0};
    float tip[4]{.6f,.4f,.25f,0};               // tip unit transmission, gradient balance
    float emission[4]{0,0,0,0};
    float root[4]{.4f,.25f,.15f,0}; // unit transmission and color mode
    float direct[4]{.4f,.25f,.15f,0};
    float pigment[4]{.8f,.5f,0,0}; // melanin, redness, random value/hue
};
static_assert(sizeof(Record)==144);
inline float unit(float v){return std::clamp(std::isfinite(v)?v:0.f,0.f,1.f);}
inline float safeColor(float v){return std::clamp(std::isfinite(v)?v:0.f,.001f,.99f);}
inline Vec3 transmittance(const HairMaterialParams& m){
    if(m.colorMode==HairMaterialParams::ColorMode::MELANIN){
        float mel=unit(m.melanin),red=unit(m.melaninRedness);
        float eu=mel*(1.f-.5f*red),ph=mel*red;
        // Exact RT melanin_to_absorption coefficients. A=exp(-2*sigma).
        return {std::exp(-16.f*(.419f*eu+.187f*ph)),std::exp(-16.f*(.697f*eu+.4f*ph)),
                std::exp(-16.f*(1.37f*eu+1.05f*ph))};
    }
    if(m.colorMode==HairMaterialParams::ColorMode::ABSORPTION)
        return {std::exp(-2.f*std::max(0.f,m.absorptionCoefficient.x)),
                std::exp(-2.f*std::max(0.f,m.absorptionCoefficient.y)),
                std::exp(-2.f*std::max(0.f,m.absorptionCoefficient.z))};
    return {safeColor(m.color.x),safeColor(m.color.y),safeColor(m.color.z)};
}
// RT packed coat uses sigma=-log(c)*.25 rather than direct color *.5.
inline Vec3 coatTransmission(const Vec3& c){
    auto q=[](float x){return std::sqrt(safeColor(std::floor(unit(x)*255.f+.5f)/255.f));};
    return {q(c.x),q(c.y),q(c.z)};
}
inline uint32_t hash(uint32_t v){uint32_t state=v*747796405u+2891336453u,word=((state>>((state>>28u)+4u))^state)*277803737u;return (word>>22u)^word;}
inline float random(uint32_t v){return float(hash(v))*(1.f/4294967296.f);}
// Encode raw, material-independent strand data. Color edits never rebuild
// vertices. RGB24 is exactly representable in float (no bitcast NaN/subnormal).
inline Vec3 rawPigment(const Vec3* coat,uint32_t id){
    auto q=[](float x){return uint32_t(unit(x)*255.f+.5f);};
    uint32_t rgb=coat?(q(coat->x)|(q(coat->y)<<8u)|(q(coat->z)<<16u)):0u;
    return {float(rgb),random(id*1973u),random(id*9277u+83492791u)};
}
inline Record record(const HairMaterialParams& m){
    Record r;
    r.surface[0]=std::max(.08f,unit(m.roughness));r.surface[1]=std::max(.08f,unit(m.radialRoughness));
    r.surface[2]=std::clamp(std::isfinite(m.ior)?m.ior:1.55f,1.01f,2.5f);
    r.surface[3]=std::clamp(std::isfinite(m.cuticleAngle)?m.cuticleAngle:0.f,-15.f,15.f)*.01745329252f;
    r.weights[0]=unit(m.specularTint);r.weights[1]=unit(m.diffuseSoftness);
    r.weights[2]=unit(m.coat);r.weights[3]=unit(m.selfShadow);
    auto copy=[](float* dest,const Vec3& v){dest[0]=unit(v.x);dest[1]=unit(v.y);dest[2]=unit(v.z);};
    copy(r.tint,m.tintColor);r.tint[3]=unit(m.tint);copy(r.coatTint,m.coatTint);
    copy(r.tip,m.tipColor);r.tip[3]=m.enableRootTipGradient?unit(m.rootTipBalance):0.f;
    float e=std::clamp(std::isfinite(m.emissionStrength)?m.emissionStrength:0.f,0.f,65504.f);
    auto emit=[&](float x){return float(std::clamp(double(std::isfinite(x)?x:0.f)*e,0.,65504.));};
    r.emission[0]=emit(m.emission.x);r.emission[1]=emit(m.emission.y);r.emission[2]=emit(m.emission.z);
    auto A=transmittance(m);r.root[0]=A.x;r.root[1]=A.y;r.root[2]=A.z;r.root[3]=float(m.colorMode);
    copy(r.direct,m.color);r.pigment[0]=unit(m.melanin);r.pigment[1]=unit(m.melaninRedness);
    r.pigment[2]=unit(m.randomValue);r.pigment[3]=unit(m.randomHue);
    return r;
}
// Numeric float, not uintBitsToFloat: exact even on implementations that flush
// subnormal values. 13-bit index, 10-bit v; 2^24 representable integers.
inline float encode(uint32_t index,float v,bool coat=false){
    if(index==Legacy)return v;
    return float(index*2048u+(coat?1024u:0u)+uint32_t(unit(v)*1023.f+.5f));
}
struct Request {const std::vector<Record>* records;const std::vector<std::string>* names;bool only,published=false;};
inline thread_local Request* pending=nullptr;
struct Scope {
    Request request;Request* old;
    Scope(const std::vector<Record>& v,const std::vector<std::string>& names,bool only=false):request{&v,&names,only},old(pending){pending=&request;}
    ~Scope(){pending=old;}
    bool published()const{return request.published;}
};
} // namespace Hair::RasterMaterial
