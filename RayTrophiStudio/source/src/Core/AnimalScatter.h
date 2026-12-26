#pragma once
#include "Fauna/AnimalWorld.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>

namespace AppRuntime {
struct AnimalScatter {
    struct Near { const Fauna::AnimalPose* pose; float distance2; };
    std::array<Near,16> nearest;
    size_t count=0;
    void select(Vec3 eye,std::span<const Fauna::AnimalPose> poses) {
        count=0;
        for (const auto& p:poses) {
            if (p.form==Fauna::AnimalForm::Record || !(p.scale>0)) continue;
            Vec3 d=p.at-eye;
            float d2=d.dot(d);
            if (!std::isfinite(d2) || (count==nearest.size() && d2>=nearest.back().distance2)) continue;
            size_t i=(std::min)(count,nearest.size()-1);
            while (i && nearest[i-1].distance2>d2) {
                nearest[i]=nearest[i-1];
                --i;
            }
            nearest[i]={&p,d2};
            if (count<nearest.size()) ++count;
        }
    }
};

// One reversible contribution per instance. Never undo a newer wind/authoring write.
struct AnimalBends {
    struct Bend { size_t slot; Vec3 base; float x,z,afterX,afterZ; };
    std::vector<Bend> last;
    template<class Group>
    void restore(Group& g) {
        bool dirty=false;
        for (auto& b:last) {
            if (b.slot>=g.instances.size()) continue;
            auto& i=g.instances[b.slot];
            if ((i.position-b.base).length()>1.e-4f) continue;
            if (i.rotation.x!=b.afterX || i.rotation.z!=b.afterZ) continue;
            i.rotation.x=b.x;
            i.rotation.z=b.z;
            dirty=true;
        }
        if (dirty) g.markTransformsDirty();
        last.clear();
    }
    template<class Group>
    void apply(Group& g,size_t slot,Vec3 feet) {
        if (slot>=g.instances.size()) return;
        if (std::any_of(last.begin(),last.end(),[&](auto& b){return b.slot==slot;})) return;
        auto& i=g.instances[slot];
        auto d=i.position-feet;
        float n=std::hypot(d.x,d.z);
        float x=n>1.e-5f?d.x/n:1.f, z=n>1.e-5f?d.z/n:0.f;
        float yaw=i.rotation.y*(3.14159265f/180.f);
        float c=std::cos(yaw),s=std::sin(yaw);
        auto& r=i.rotation;
        last.push_back({slot,i.position,r.x,r.z,r.x+20*(s*x+c*z),r.z-20*(c*x-s*z)});
        r.x=last.back().afterX;
        r.z=last.back().afterZ;
        if (last.size()==1) g.markTransformsDirty();
    }
};
} // namespace AppRuntime
