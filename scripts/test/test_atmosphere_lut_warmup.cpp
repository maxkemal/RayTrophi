// HIZ-3: the first world sync, not the image renderer, must own the
// one-per-device compute LUT setup. Real distributed SPIR-V bytes, device spy.
#include "../../RayTrophiStudio/source/src/Backend/AtmosphereLutWarmup.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>
using namespace Backend::AtmosphereLutWarmup;
struct Device {
    bool ready=false, fail=false;
    int calls=0;
    bool hasAtmosphereLUTPipeline()const{return ready;}
    bool createAtmosphereLUTPipeline(const std::vector<uint32_t>& code){
        ++calls;if(code.size()<5||code.front()!=0x07230203u)throw std::runtime_error("bad SPIR-V");
        return ready=!fail;
    }
};
void check(bool ok){if(!ok)throw std::runtime_error("Atmosphere setup contract");}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    const std::string dir=argv[1];
    Device rt,raster;bool triedRt=false,triedRaster=false;
    check(ensure(raster,triedRaster,dir)==Status::Created && raster.calls==1 && triedRaster);
    check(!triedRt && !rt.ready);
    // Cold Material→Rendered world sync must initialize this OTHER VkDevice.
    check(ensure(rt,triedRt,dir)==Status::Created&&triedRt&&rt.calls==1);
    for(int i=0;i<100;++i) {
        check(ensure(rt,triedRt,dir)==Status::Ready);
        check(ensure(raster,triedRaster,dir)==Status::Ready);
    }
    check(rt.calls==1&&raster.calls==1);
    Device missing;bool triedMissing=false;
    check(ensure(missing,triedMissing,dir+"/__not_a_shader_dir__")==Status::Missing);
    check(triedMissing && missing.calls==0);
    check(ensure(missing,triedMissing,dir)==Status::AlreadyAttempted);
    Device failing;failing.fail=true;bool triedFailing=false;
    check(ensure(failing,triedFailing,dir)==Status::Failed && triedFailing);
    check(ensure(failing,triedFailing,dir)==Status::AlreadyAttempted && failing.calls==1);
    std::cout<<"PASS: independent cold RT/raster, shader bytes, 100 warm updates, missing/failed fallback\n";
}
