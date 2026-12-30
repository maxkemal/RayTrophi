#pragma once
#include "Hair/HairBSDF.h"
#include "Api/RtApiResult.h"
#include <limits>

namespace rtapi::hair_edit {
// One field table for readback and strict patch validation. Texture identity,
// shared material names and serialized file paths are never accepted as input.
#define RT_HAIR_SCALARS(F) \
    F(melanin,0,1) F(melaninRedness,0,1) F(tint,0,1) F(roughness,0,1) F(radialRoughness,0,1) \
    F(cuticleAngle,-90,90) F(ior,1,3) F(randomHue,0,1) F(randomValue,0,1) F(coat,0,1) \
    F(emissionStrength,0,maxFloat) F(rootTipBalance,0,1) F(specularTint,0,1) F(diffuseSoftness,0,1) F(selfShadow,0,1)
#define RT_HAIR_VECTORS(F) \
    F(color,1) F(tintColor,1) F(absorptionCoefficient,maxFloat) F(coatTint,1) F(emission,maxFloat) F(tipColor,1)

inline nlohmann::json read(const Hair::HairMaterialParams& m) {
    nlohmann::json out={{"colorMode",static_cast<int>(m.colorMode)},{"enableRootTipGradient",m.enableRootTipGradient}};
#define FIELD(n,a,b) out[#n]=m.n;
    RT_HAIR_SCALARS(FIELD)
#undef FIELD
#define FIELD(n,b) out[#n]={m.n.x,m.n.y,m.n.z};
    RT_HAIR_VECTORS(FIELD)
#undef FIELD
    return out;
}
inline bool number(const nlohmann::json& j,double lo,double hi,float& out) {
    if(!j.is_number())return false;
    const double v=j.get<double>();
    if(!std::isfinite(v)||v<lo||v>hi)return false;
    out=static_cast<float>(v);
    return true;
}
inline Result patch(const nlohmann::json& edits,const Hair::HairMaterialParams& old,Hair::HairMaterialParams& out) {
    if(!edits.is_object()||edits.empty())return Result::fail("material_params must be a non-empty object");
    Hair::HairMaterialParams m=old; // untouched fields and texture handles retained
    constexpr double maxFloat=(std::numeric_limits<float>::max)();
    for(auto it=edits.begin();it!=edits.end();++it) {
        const auto& k=it.key(); const auto& v=it.value();
        const auto bad=[&] {return Result::fail("invalid material_params."+k);};
        if(k=="colorMode") {
            float mode;
            if(!v.is_number_integer()||!number(v,0,3,mode))return bad();
            m.colorMode=static_cast<Hair::HairMaterialParams::ColorMode>(static_cast<int>(mode));
        }
        else if(k=="enableRootTipGradient") {
            if(!v.is_boolean())return bad();
            m.enableRootTipGradient=v.get<bool>();
        }
#define FIELD(n,lo,hi) else if(k==#n) {if(!number(v,lo,hi,m.n))return bad();}
        RT_HAIR_SCALARS(FIELD)
#undef FIELD
#define FIELD(n,hi) else if(k==#n) {if(!v.is_array()||v.size()!=3||!number(v[0],0,hi,m.n.x)||!number(v[1],0,hi,m.n.y)||!number(v[2],0,hi,m.n.z))return bad();}
        RT_HAIR_VECTORS(FIELD)
#undef FIELD
        else return Result::fail("unknown material_params field: "+k);
    }
    out=std::move(m);
    return Result::success();
}
#undef RT_HAIR_VECTORS
#undef RT_HAIR_SCALARS
} // namespace rtapi::hair_edit
