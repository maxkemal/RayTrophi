#include "Animation/DeferredCpuSkinning.h"
#include <iostream>
int main(){
    unsigned pass=0,count=0;
    for(unsigned bits=0;bits<32;++bits){
        const bool cpu=bits&1,gpu=bits&2,play=bits&4,pose=bits&8,edit=bits&16;
        // The only deferred case is real playable GPU and no CPU/edit demand.
        const bool expected=bits==6;
        if(RigAuthoring::deferAuthoringCpuSkin(cpu,gpu,play,pose,edit)==expected)++pass;
        ++count;
    }
    std::cout<<"HIZ1_CPU_POLICY "<<pass<<"/"<<count<<"\n";
    return pass==count?0:1;
}
