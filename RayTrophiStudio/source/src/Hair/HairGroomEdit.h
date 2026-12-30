#pragma once
// Hair.update in-place style policy. Kept narrow; no public HairSystem ABI change.
#include "Hair/HairSystem.h"
#include <algorithm>

namespace Hair::GroomEdit {
struct Plan {
    bool reseed=false,metadata=false,children=false,shape=false,length=false,radius=false,dynamics=false;
    bool guides() const {return shape||length||radius;}
    bool changed() const {return reseed||metadata||children||guides()||dynamics;}
};
inline Plan plan(const HairGenerationParams& old,const HairGenerationParams& next) {
    Plan p;
#define DIFF(n) (old.n!=next.n)
    p.reseed=DIFF(guideCount)||DIFF(pointsPerStrand)||DIFF(useMeshMap)||(next.useMeshMap&&DIFF(lift));
    p.length=DIFF(length)||DIFF(lengthVariation);
    p.radius=DIFF(rootRadius)||DIFF(tipRadius);
    p.children=DIFF(interpolatedPerGuide)||DIFF(clumpiness)||DIFF(childRadius);
    p.shape=DIFF(curlFrequency)||DIFF(curlRadius)||DIFF(waveFrequency)||DIFF(waveAmplitude)||
        DIFF(frizz)||DIFF(roughness)||DIFF(gravity)||DIFF(forceInfluence);
    p.dynamics=DIFF(useDynamics);
    p.metadata=DIFF(physicsDamping)||DIFF(physicsStiffness)||DIFF(physicsMass)||
        DIFF(useTangentShading)||DIFF(useBSpline)||DIFF(subdivisions)||DIFF(lift);
#undef DIFF
    return p;
}
inline void editGuideDimensions(HairGroom& g,const HairGenerationParams& previous,const Plan& p) {
    for(auto& strand:g.guides) {
        if(p.length) {
            // A deterministic relative adjustment, not a fresh length sample.
            // Keeps the authored path, the map's zero-length strands and the root binding.
            const float u=2.f*std::clamp(strand.randomSeed,0.f,1.f)-1.f;
            const float a=std::max(0.01f,1.f+u*previous.lengthVariation);
            const float b=std::max(0.01f,1.f+u*g.params.lengthVariation);
            const float scale=(g.params.length/std::max(previous.length,1e-6f))*(b/a);
            strand.baseLength*=scale;
            auto scalePath=[scale](std::vector<Vec3>& path){
                if(path.empty())return;
                const Vec3 root=path.front();
                for(size_t i=1;i<path.size();++i)path[i]=root+(path[i]-root)*scale;
            };
            scalePath(strand.groomedPositions);scalePath(strand.restGroomedPositions);scalePath(strand.prevPositions);
            if(!strand.points.empty()) {
                const Vec3 root=strand.points.front().position;
                for(size_t i=1;i<strand.points.size();++i)
                    strand.points[i].position=root+(strand.points[i].position-root)*scale;
            }
        }
        if(p.radius) {
            for(size_t i=0;i<strand.points.size();++i) {
                const float t=strand.points.size()>1?float(i)/float(strand.points.size()-1):0.f;
                strand.points[i].radius=g.params.rootRadius*(1.f-t)+g.params.tipRadius*t;
            }
        }
    }
}
// Same child producer as the engine, with no guide solve. Main-thread groom edit.
void refreshChildren(HairSystem& system,HairGroom& groom);
}
