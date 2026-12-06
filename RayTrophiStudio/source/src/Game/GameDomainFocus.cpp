// Registers the game layer's player position as a focus point of the engine's
// simulation domain scheduler. The scheduler is game-agnostic; this is the
// only place that connects it to the third-person controller.
#include "Core/PlayerThirdPersonController.h"
#include "Physics/SimDomainScheduler.h"

namespace {
struct DomainFocusRegistration {
    DomainFocusRegistration() {
        RayTrophiSim::DomainScheduler::registerFocusProvider(
            "player", [](Vec3& out_position) {
                const auto& controller = AppRuntime::thirdPersonController();
                if (!controller.ready()) return false;
                out_position = controller.position();
                return true;
            });
    }
};
const DomainFocusRegistration g_domainFocusRegistration;
} // namespace
