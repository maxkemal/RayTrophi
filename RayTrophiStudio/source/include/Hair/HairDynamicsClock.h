#pragma once
// Narrow renderer/scene boundary, not a field on the widely included HairSystem.
#include <vector>
class Matrix4x4;
struct SceneData;
namespace Hair {class HairSystem;
void publishGuideDynamics(HairSystem&,const SceneData&,const std::vector<Matrix4x4>&,double simSeconds,bool running,bool skinnedReady=true);
}
