// Standalone C++20 regression. Include source/include and source/src.
// Test the production slot copy, not a GPU readback or a live root measurement.
#include "Animation/CinematicSkinSnapshot.h"
#include <cstdio>
#include <cstring>
#ifdef main
#undef main  // SDL's application entry point is not used by this console test.
#endif
int main() {
    using namespace CinematicAnatomy::Runtime;
    std::vector<Matrix4x4> compact;
    std::vector<unsigned> slots={3,1,6}; // Deliberately neither dense nor sorted, with unrelated actors between.
    std::vector<Matrix4x4> anim(7,Matrix4x4::identity()),rest=anim;
    for(size_t i=0;i<anim.size();++i) {
        anim[i].m[0][3]=float(i+1)*.199f;
        rest[i].m[1][3]=float(i+1)*.003f; // Identity is not an acceptable substitute.
        rest[i].m[2][3]=-.0025f;
    }
    const auto matches=[&](const auto& global) {
        if(compact.size()!=slots.size()) return false;
        for(size_t i=0;i<slots.size();++i)
            if(std::memcmp(&compact[i],&global[slots[i]],sizeof(Matrix4x4))) return false;
        return true;
    };
    snapshotSkinPalette(slots,anim,compact); if(!matches(anim)) return 1;
    snapshotSkinPalette(slots,rest,compact); if(!matches(rest)||matches(anim)) return 2;
    snapshotSkinPalette(slots,rest,compact); if(!matches(rest)) return 3;
    snapshotSkinPalette(slots,anim,compact); if(!matches(anim)) return 4;
    slots.push_back(99); snapshotSkinPalette(slots,rest,compact); if(!compact.empty()) return 5;
    std::puts("CINEMATIC_REST_PALETTE PASS 5/5");
    return 0;
}
