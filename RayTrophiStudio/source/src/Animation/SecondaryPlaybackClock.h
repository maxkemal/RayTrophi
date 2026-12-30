#pragma once
#include <algorithm>
#include <cmath>
#include <string_view>
namespace PhysicalAnimation {
struct SecondaryPlaybackClock {
    float dt=0.f;
    bool rebase=false;
    std::string_view clip;
    float phase=0.f;
};
struct AuthoredFrameClock {
    int frame=0; bool valid=false,playing=false;
    // Selected authoring clips sample integer timeline frames, not the controller.
    // Hold on duplicate/paused/edit/seek frames. A normal delayed presentation
    // may skip multiple frames; use its actual elapsed time, up to half a second.
    SecondaryPlaybackClock sample(int next,float fps,bool play,bool changedClip,std::string_view clip,float phase) {
        SecondaryPlaybackClock out{0.f,false,clip,phase};
        const bool timeValid=std::isfinite(fps)&&fps>0.f;
        const auto diff=static_cast<long long>(next)-frame;
        if(!valid||changedClip||!timeValid||diff<0){out.rebase=true;}
        else if(diff>0){
            const auto dt=float(diff)/fps;
            if(play&&playing&&dt<=.5f)out.dt=dt;
            else out.rebase=true;
        }
        // First live sample after an edit/seek is based on the held anchor,
        // never integrated from an unrelated old frame.
        frame=next;playing=play;valid=true;return out;
    }
};
}
