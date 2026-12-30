// SAÇ-1: run against the production material patch (no Studio/Player process).
#include "../../RayTrophiStudio/source/src/Api/HairMaterialEdit.h"
#undef main // SDL rewrites main for an application; this fixture is a console executable.
#include <iostream>
#include <stdexcept>
namespace {
void check(bool pass) {if(!pass)throw std::runtime_error("hair material patch check failed");}
}
int main() {
    using nlohmann::json; using namespace rtapi::hair_edit;
    Hair::HairMaterialParams m; auto token=std::make_shared<int>(7);
    m.customAlbedoTexture=std::shared_ptr<Texture>(token,reinterpret_cast<Texture*>(token.get()));
    const auto original=read(m); Hair::HairMaterialParams result;
    const json after={{"colorMode",2},{"roughness",.16},{"radialRoughness",.22},{"specularTint",.1},
        {"tint",0},{"absorptionCoefficient",{1.2,1.8,2.4}},{"randomHue",.018},{"randomValue",.06}};
    check(patch(after,m,result).ok);check(read(result).size()==23);
    check(result.customAlbedoTexture==m.customAlbedoTexture);
    check(result.roughness==.16f&&result.radialRoughness==.22f&&result.absorptionCoefficient.z==2.4f);
    check(read(m)==original);
    for(auto it=original.begin();it!=original.end();++it)if(!after.contains(it.key()))check(read(result).at(it.key())==it.value());
    Hair::HairMaterialParams redo;
    check(patch(original,result,redo).ok&&read(redo)==original&&redo.customAlbedoTexture==m.customAlbedoTexture);
    check(patch(after,redo,redo).ok&&read(redo)==read(result));
    const json stable=read(result);
    const std::vector<json> invalid={
        json::array(),json::object(),{{"unknown",1}},{{"colorMode",2.5}},{{"colorMode",4}},
        {{"roughness",true}},{{"radialRoughness",-1}},{{"spectrum",2},{"roughness",.9}},
        {{"tint",1.1}},{{"color",{1,1}}},{{"absorptionCoefficient",{1,-1,1}}},
        {{"absorptionCoefficient",{1,1,1e100}}},{{"melanin",std::numeric_limits<double>::quiet_NaN()}},
        {{"ior",.8}},{{"cuticleAngle","2"}},{{"enableRootTipGradient",0}},{{"customAlbedoTexture","file"}}
    };
    for(const auto& v:invalid){check(!patch(v,m,result).ok);check(read(result)==stable);}
    std::cout<<"material keys="<<original.size()<<"; invalid atomic cases="<<invalid.size()<<"; exact undo/redo + texture identity PASS\n";
}
