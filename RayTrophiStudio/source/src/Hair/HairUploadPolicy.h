#pragma once
#include <cstdint>
namespace Hair::UploadPolicy {
inline thread_local bool forced=false;
struct ForceRT {bool old=forced;ForceRT(){forced=true;}~ForceRT(){forced=old;}};
inline bool forceRT(){return forced;}
struct Route {
    const void* owner=nullptr;const void* backend=nullptr;
    uint64_t last=0;bool pending=true;
    void defer(){pending=true;}
    bool skipRT(uint64_t frame,bool live)const{return !pending&&frame&&frame==last&&live;}
    void publishRT(uint64_t frame){last=frame;pending=false;}
};
inline Route& state(const void* owner,const void* backend){
    static thread_local Route r;
    if(r.owner!=owner||r.backend!=backend){r={};r.owner=owner;r.backend=backend;}
    return r;
}
}
