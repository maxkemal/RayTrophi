#pragma once

#include "Water/WaterQuery.h"
#include "Water/WaterWorld.h"
#include "Vec3.h"

#include <cstdint>
#include <vector>

namespace Water {

// A single buoyancy sample point attached to a rigid body (pontoon / hull cell).
struct WaterBuoyancyPoint {
    Vec3 worldPos = Vec3(0.0f);
    Vec3 pointVelocity = Vec3(0.0f); // linear + omega x r at worldPos
    float sampleRadius = 0.5f;       // vertical thickness used for smooth submersion
    float displacedVolume = 0.25f;   // m^3 when fully submerged
    float dragArea = 0.5f;           // effective cross-section area (m^2)
    bool wasSubmerged = false;       // previous tick state for splash/event edge detection
};

// Dynamic impulse written into the 2D Shallow Water (water_swe_step.comp) field.
struct WaterWakeImpulse {
    Vec3 worldPos = Vec3(0.0f);
    float radiusMeters = 0.6f;
    float strength = 0.0f; // positive raises crest, negative pushes trough
};

struct WaterSplashEvent {
    Vec3 worldPos = Vec3(0.0f);
    float impactSpeed = 0.0f;
    float intensity = 0.0f;
    uint64_t bodyId = 0;
};

struct WaterBuoyancyResult {
    bool valid = false;
    bool layoutMismatch = false;
    bool anySubmerged = false;
    float submergedFraction = 0.0f;
    Vec3 totalForce = Vec3(0.0f);
    Vec3 totalTorque = Vec3(0.0f); // torque around bodyCenterOfMass
    Vec3 averageFlowVelocity = Vec3(0.0f);
    std::vector<bool> nextSubmergedStates;
    std::vector<WaterWakeImpulse> wakeImpulses;
    std::vector<WaterSplashEvent> splashEvents;
};

struct WaterBuoyancyParams {
    float fluidDensity = 1000.0f;   // kg/m^3 (freshwater ~1000, seawater ~1025)
    float gravity = 9.81f;          // m/s^2
    float linearDragCoeff = 0.85f;
    float quadraticDragCoeff = 0.45f;
    float splashSpeedThreshold = 1.6f;
    float maxForcePerPoint = 250000.0f;
    uint64_t expectedLayoutVersion = 0;
};

// Evaluates multi-point Archimedean buoyancy, river current drag, dynamic wake
// impulses (for water_swe_step.comp), and high-speed entry splash events.
WaterBuoyancyResult evaluateBodyBuoyancy(const WaterWorld& world,
                                         const Vec3& bodyCenterOfMass,
                                         const std::vector<WaterBuoyancyPoint>& points,
                                         const WaterBuoyancyParams& params = {});

// Publishes any wake impulses and splash events produced by evaluateBodyBuoyancy
// into the thread-safe WaterInteractionQueue for GPU SWE/VFX/Audio consumers.
void publishBuoyancyEvents(const WaterBuoyancyResult& result);

} // namespace Water
