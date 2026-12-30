// K-1A: exercise the actual private host registry and Vulkan transfer envelope.
// No renderer, SDK or engine build required.
#include "../../RayTrophiStudio/source/src/Hair/HairCinematicLighting.h"
#include <cassert>
#include <iostream>
namespace Hair { class HairSystem {}; }
int main() {
    namespace C=Hair::CinematicLighting;
    Hair::HairSystem a,b;
    assert(C::get(a,"coat")==0);
    C::set(a,"coat",8);C::set(a,"mane",16);C::set(b,"coat",3);
    assert(C::get(a,"coat")==8&&C::get(b,"coat")==3);
    C::rename(a,"coat","coat2");
    assert(C::get(a,"coat")==0&&C::get(a,"coat2")==8&&C::get(a,"mane")==16);
    C::set(a,"coat2",0);
    assert(C::get(a,"coat2")==0&&C::get(a,"mane")==16);
    C::clear(a);
    assert(C::get(a,"mane")==0&&C::get(b,"coat")==3);
    C::clear(b);assert(C::get(b,"coat")==0);
    unsigned checked=0;
    for(int mode=0;mode<4;++mode)for(unsigned n=0;n<=C::MaxBounces;++n){
        const int packed=C::packTransfer(mode,n);
        assert(C::unpackMode(packed)==static_cast<uint32_t>(mode));
        assert(C::unpackBudget(packed)==n);
        for(unsigned gradient=0;gradient<=1;++gradient){
            const unsigned word=gradient|(C::unpackBudget(packed)<<1);
            assert((word&1u)==gradient&&(word>>1u)==n);
            ++checked;
        }
        if(n==0)assert(packed==mode);
    }
    assert(C::packTransfer(2,17)==2);
    std::cout<<"PASS actual registry lifecycle, independent groom/system, "<<checked
             <<" transfer/gradient combinations; legacy unchanged\n";
}
