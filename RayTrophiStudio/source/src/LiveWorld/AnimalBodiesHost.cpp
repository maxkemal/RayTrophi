#include "AnimalBodiesHost.h"
#include "PerfProfile.h"

#include "AnimalBodies.h"
#include "../Fauna/AnimalHost.h"
#include "../Fauna/AnimalSceneFeed.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Core/PlayerCharacterController.h"
#include "Core/RuntimeSimulationClock.h"
#include "LiveWorld/WorldState.h"
#include "RigidBodySystem.h"
#include "scene_data.h"

#include <algorithm>
#include <memory>

namespace LiveWorld {
namespace {

using RayTrophiSim::JoltIntegration::JoltWorld;

struct Host {
    std::unique_ptr<AnimalBodies> pool;
    JoltWorld* world = nullptr; // the pool's world
    bool shared = false;        // owned by `owner`, otherwise by the character controller
    std::weak_ptr<RayTrophiSim::RigidBodySystem> owner;
    std::vector<uint32_t> npc;
};

// Leaked on purpose: the static character controller clears it from its destructor.
Host& host() {
    static Host* state = new Host;
    return *state;
}

// An expired owner took its world with it: the handles are dropped untouched.
void release(Host& h) {
    if (h.pool && h.world && (!h.shared || !h.owner.expired())) h.pool->clear(*h.world);
    h.pool.reset();
    h.world = nullptr;
    h.shared = false;
    h.owner.reset();
}

} // namespace

void setNpcSuspendedBodies(std::vector<uint32_t> handles) { host().npc = std::move(handles); }

void clearAnimalBodies() {
    release(host());
    host().npc.clear();
}

void tickAnimalBodies(SceneData& scene, double dt) {
    Host& h = host();
    const auto& controller = AppRuntime::characterController();
    const auto& rigid = scene.rigid_body_system;
    JoltWorld* shared = rigid ? rigid->sharedWorld() : nullptr;
    if (shared && !shared->isInitialized()) shared = nullptr;
    JoltWorld* world = controller.ready() ? controller.collisionWorld() : nullptr;
    if (world && !world->isInitialized()) world = nullptr;
    const bool isShared = world && world == shared;
    const bool wanted = world && Fauna::animalsEnabled();

    if (h.pool && (!wanted || h.world != world || h.shared != isShared ||
                   (h.shared && h.owner.lock() != rigid) || worldState().clock.jumped)) {
        release(h);
    }
    if (!wanted) {
        if (shared) shared->syncSuspendedAgents(h.npc);
        return;
    }
    RTPERF_FRAME_SCOPE("fauna.animals.full");
    if (!h.pool) {
        h.pool = std::make_unique<AnimalBodies>();
        h.world = world;
        h.shared = isShared;
        if (isShared) h.owner = rigid;
    }

    // The rigid solver steps the shared world only while it has bodies of its own.
    const bool solverSteps = isShared && rigid->enabled() && !scene.rigid_bodies.empty();
    float step = static_cast<float>(dt);
    // A kinematic velocity lasts a whole physics step, which may be longer than the frame.
    if (solverSteps && step > 0.0f) {
        step = (std::max)(step, AppRuntime::simulationClock().liveStepSeconds());
    }
    const auto& config = controller.config();
    const AnimalBodies::Player player{controller.position(), config.capsule_radius,
                                      controller.currentCapsuleHeight(), config.move_speed};
    static const std::vector<uint32_t> none;
    h.pool->update(*world, Fauna::animalPoses(), Fauna::animalSpecies(),
                   Fauna::animalSettings().max_full, step, player, isShared ? h.npc : none);
    if (!solverSteps && step > 0.0f) world->update(step);
    if (!isShared && shared) shared->syncSuspendedAgents(h.npc);
}

} // namespace LiveWorld
