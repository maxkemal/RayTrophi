#pragma once

// Persistent name-based joint definitions for RigidBodySystem, plus the live Jolt
// handles and sensor-event buffer. Kept out of RigidBodySystem.h so that header
// only carries a forward declaration.

#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "RigidBodySystem.h"
#include "JoltWorld.h"

namespace RayTrophiSim {

class RigidConstraintSet {
public:
    using HandleLookup = std::function<bool(const std::string& source_name,
                                            JoltIntegration::JoltBodyHandle& out)>;

    const std::vector<RigidConstraintSpec>& specs() const { return specs_; }
    const RigidConstraintSpec* find(const std::string& id) const;

    // Returns false if the id is empty or already used.
    bool add(const RigidConstraintSpec& spec, std::string& error);
    // Removes the definition and its live constraint (if any).
    bool remove(const std::string& id, JoltIntegration::JoltWorld* world);
    // Stores the motor request in the definition and applies it live when possible.
    bool setMotor(const std::string& id, JoltIntegration::JoltMotorMode mode, float target,
                  JoltIntegration::JoltWorld* world, std::string& error);
    bool value(const std::string& id, const JoltIntegration::JoltWorld* world, float& out) const;

    // Create live constraints for every definition that has none (or whose Jolt
    // constraint died with a body). Unresolvable body names warn once per id.
    void rebuild(JoltIntegration::JoltWorld& world, const HandleLookup& lookup);
    // Drop live handles WITHOUT touching Jolt (the world bodies/constraints are gone).
    void forgetLive() { live_.clear(); }
    // Remove live constraints attached to `node` (call BEFORE the body is destroyed).
    void dropLiveForNode(const std::string& node, JoltIntegration::JoltWorld* world);

    std::vector<RigidSensorEvent> sensor_events;
    bool sensor_enabled = false;

private:
    std::vector<RigidConstraintSpec> specs_;
    std::unordered_map<std::string, JoltIntegration::JoltConstraintHandle> live_;
    std::unordered_set<std::string> warned_;
};

} // namespace RayTrophiSim
