#pragma once
#include "Fauna/AnimalWorld.h"
#include "../Physics/Jolt/JoltWorld.h"
#include <vector>

namespace LiveWorld {
// One pool per collision world. Clear before JoltWorld::clearBodies/shutdown.
// Caller supplies the NPC suspension list; Jolt replaces the whole set.
class AnimalBodies {
    using World=RayTrophiSim::JoltIntegration::JoltWorld;
    using Handle=RayTrophiSim::JoltIntegration::JoltBodyHandle;
  public:
    AnimalBodies()=default;
    AnimalBodies(const AnimalBodies&)=delete;
    AnimalBodies& operator=(const AnimalBodies&)=delete;
    struct Player {
        Vec3 feet{0,0,0};
        float radius=.3f, height=1.8f, walkSpeed=4;
    };
    bool update(World&,std::span<const Fauna::AnimalPose>,std::span<const Fauna::AnimalSpeciesInfo>,
                uint32_t maxFull,float dt,const Player&,std::span<const Handle> suspendedNPCs={});
    void clear(World&);
    size_t pooled() const { return slots_.size(); }
    Handle handle(EntityKey key) const;
  private:
    struct Slot {
        Handle body;
        EntityKey key;
        float radius,height;
        bool used;
    };
    std::vector<Slot> slots_;
    std::vector<Handle> suspended_;
};
} // namespace LiveWorld
