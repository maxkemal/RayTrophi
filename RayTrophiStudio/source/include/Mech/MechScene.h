#pragma once
#include "Mech/MechRig.h"
#include "Mech/MechVehicleJolt.h"
#include <memory>

struct SceneData;
namespace RayTrophiSim::JoltIntegration {
class JoltWorld;
}

namespace Mech {
struct Instance {
    Definition rig;
    Channels channels;
    State state;
    std::string mode = "kinematic";
    Matrix4x4 raw = Matrix4x4::identity(), applied = Matrix4x4::identity();
    std::map<std::string, Matrix4x4> bind;
    std::map<std::string, bool> visibility;
    std::shared_ptr<VehicleJolt> vehicle;
};
using Instances = std::map<std::string, Instance>;

Instances& instances(SceneData& scene);
void setPhysicsWorld(SceneData& scene, RayTrophiSim::JoltIntegration::JoltWorld* world);
void clearVehiclesForWorld(RayTrophiSim::JoltIntegration::JoltWorld* world);
bool hasActiveVehicles(const SceneData& scene);
bool bindRig(SceneData& scene, Instance& item, std::string& error);
void restore(SceneData& scene, Instance& item);
bool tickBeforePhysics(SceneData& scene, double dt);
bool tickAfterPhysics(SceneData& scene, double dt);
bool tick(SceneData& scene, double dt);
Json saveScene(SceneData& scene);
void loadScene(SceneData& scene, const Json& data);
}
