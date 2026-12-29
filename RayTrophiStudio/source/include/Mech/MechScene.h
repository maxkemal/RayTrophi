#pragma once
#include "Mech/MechRig.h"
#include "Mech/MechVehicleJolt.h"
#include <memory>

struct SceneData;
namespace RayTrophiSim::JoltIntegration {
class JoltWorld;
}

class SpotLight;

namespace Mech {
struct Instance {
    Definition rig;
    Channels channels;
    State state;
    std::string mode = "kinematic";
    bool driver = false;
    uint8_t inputDrivenMask = 0;
    Matrix4x4 raw = Matrix4x4::identity(), applied = Matrix4x4::identity();
    std::map<std::string, Matrix4x4> bind;
    std::map<std::string, Matrix4x4> lastWritten;
    bool hasInterpPose = false;
    Matrix4x4 prevBodyWorld = Matrix4x4::identity();
    Matrix4x4 currBodyWorld = Matrix4x4::identity();
    std::map<std::string, Matrix4x4> prevPartWorld;
    std::map<std::string, Matrix4x4> currPartWorld;
    std::map<std::string, bool> visibility;
    std::vector<float> lastLightEmission;
    std::vector<std::shared_ptr<SpotLight>> activeSpotLights;
    double blinkClock = 0.0;
    std::shared_ptr<VehicleJolt> vehicle;
};
using Instances = std::map<std::string, Instance>;

void clearDriverChannels(Instance& item);
void setDriverVehicle(SceneData& scene, const std::string& name, bool enabled);
bool resetVehicle(SceneData& scene, const std::string& name,
                  const Vec3* position, const double* yawDeg);

Instances& instances(SceneData& scene);
void setPhysicsWorld(SceneData& scene, RayTrophiSim::JoltIntegration::JoltWorld* world);
void clearVehiclesForWorld(RayTrophiSim::JoltIntegration::JoltWorld* world);
bool hasActiveVehicles(const SceneData& scene);
bool bindRig(SceneData& scene, Instance& item, std::string& error);
void restore(SceneData& scene, Instance& item);
bool tickBeforePhysics(SceneData& scene, double dt);
bool tickAfterPhysics(SceneData& scene, double dt);
bool tick(SceneData& scene, double dt);
void setLastPhysicsStepCount(int steps);
bool applyInterpolatedVisuals(SceneData& scene, float interpAlpha);
bool updateChaseCamera(SceneData& scene, float realDt, float interpAlpha, bool playtestActive);
Json chaseCameraSaveJson();
void chaseCameraLoadJson(const Json& data);
// Materials whose emission a light changed since the last call. The host uploads just these slots;
// raising g_materials_dirty would re-upload the whole table and is ignored in raster views.
std::vector<uint16_t> takeChangedMaterials();
Json saveScene(SceneData& scene);
void loadScene(SceneData& scene, const Json& data);
}
