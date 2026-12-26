#include "AnimalBodies.h"
#include <algorithm>
#include <cmath>

namespace LiveWorld {
using namespace RayTrophiSim::JoltIntegration;

void AnimalBodies::clear(World& world) {
    for (auto& slot:slots_) world.removeBody(slot.body);
    slots_.clear();
    suspended_.clear();
}

JoltBodyHandle AnimalBodies::handle(EntityKey key) const {
    for (auto& s:slots_) if (s.used && s.key==key) return s.body;
    return kInvalidBody;
}

bool AnimalBodies::update(World& world,std::span<const Fauna::AnimalPose> poses,
                          std::span<const Fauna::AnimalSpeciesInfo> species,
                          uint32_t maxFull,float dt,const Player& player,
                          std::span<const Handle> suspendedNPCs) {
    if (!(dt>=0) || !std::isfinite(dt)) return false;
    while (slots_.size()>maxFull) {
        world.removeBody(slots_.back().body);
        slots_.pop_back();
    }
    for (auto& s:slots_) s.used=false;
    auto eligible=[&](const Fauna::AnimalPose& p){
        return p.form==Fauna::AnimalForm::Full && p.species<species.size() && p.key.valid() &&
               p.scale>0 && std::isfinite(p.scale) && std::isfinite(p.at.x) &&
               std::isfinite(p.at.y) && std::isfinite(p.at.z);
    };
    bool ok=true;
    // Retain handles for survivors before reusing the slots of departing animals.
    for (bool retain:{true,false}) for (const auto& pose:poses) {
        if (!eligible(pose)) continue;
        auto* slot=static_cast<Slot*>(nullptr);
        for (auto& s:slots_) if (s.key==pose.key) {slot=&s;break;}
        if ((slot!=nullptr)!=retain || (slot && slot->used)) continue;
        const auto& info=species[pose.species];
        float height=std::clamp(info.shoulder_m*pose.scale,.16f,6.f);
        float radius=std::clamp(info.look.chest_m*pose.scale*.5f,.06f,height*.48f);
        if (!slot) {
            for (auto& s:slots_) if (!s.used && s.radius==radius && s.height==height) {slot=&s;break;}
            if (!slot) for (auto& s:slots_) if (!s.used) {slot=&s;break;}
            if (!slot && slots_.size()>=maxFull) continue;
        }
        Vec3 target=pose.at+Vec3(0,height*.5f,0);
        bool born=!slot || slot->key!=pose.key || slot->radius!=radius || slot->height!=height;
        // Pushing is slower than fleeing. A capsule left behind would be an invisible wall, so
        // one that lost its animal by more than its own size is placed anew, away from the player.
        if (!born && dt>0) {
            Vec3 lag=target-world.getBodyPosition(slot->body);
            born=lag.length()>(std::max)(1.f,2*height);
        }
        if (born) {
            // Never materialize inside the player on a promotion or a scene jump.
            Vec3 away=pose.at-player.feet;
            away.y=0;
            float minDist=radius+player.radius+.03f, dist=away.length();
            if (dist<minDist && pose.at.y<player.feet.y+player.height &&
                pose.at.y+height>player.feet.y)
                target=target+(dist>1e-5f ? away/dist : Vec3(1,0,0))*(minDist-dist);
        }
        if (!slot || slot->radius!=radius || slot->height!=height) {
            JoltBodyDesc desc;
            desc.shape=JoltShapeType::Capsule;
            desc.radius=radius;
            desc.half_height=height*.5f-radius;
            desc.transform=Matrix4x4::translation(target);
            desc.motion_type=JoltMotionType::Kinematic;
            desc.dynamic=false;
            desc.restitution=0;
            if (slot) world.removeBody(slot->body);
            auto id=world.createBody(desc);
            if (id==kInvalidBody) {
                if (slot) *slot={kInvalidBody,{},0,0,true};
                ok=false;
                continue;
            }
            if (!slot) slot=&slots_.emplace_back();
            *slot={id,pose.key,radius,height,true};
        } else if (born) {
            world.setBodyTransform(slot->body,Matrix4x4::translation(target));
        }
        slot->used=true;
        slot->key=pose.key;
        if (!born && dt>0) {
            auto here=world.getBodyPosition(slot->body);
            auto delta=target-here;
            float distance=delta.length();
            // CharacterVirtual may resolve both the contact velocity and one
            // frame of penetration if rigid bodies advance before the player.
            float limit=.49f*std::max(0.f,player.walkSpeed)*dt;
            if (distance>limit) target=here+delta*(limit/distance);
            world.moveKinematic(slot->body,Matrix4x4::translation(target),dt);
        } else {
            world.setBodyLinearVelocity(slot->body,Vec3(0));
        }
    }
    std::erase_if(slots_,[](const Slot& s){return s.body==kInvalidBody;});
    suspended_.clear();
    for (auto id:suspendedNPCs) suspended_.push_back(id);
    for (auto& s:slots_) if (!s.used) {
        s.key={};
        world.setBodyLinearVelocity(s.body,Vec3(0));
        suspended_.push_back(s.body);
    }
    world.syncSuspendedAgents(suspended_);
    return ok;
}
} // namespace LiveWorld
