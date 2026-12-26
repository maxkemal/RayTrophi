#include "Camera.h"
#include "scene_data.h"
namespace LiveWorld {
Vec3 eventViewer(const SceneData& scene) {
    return scene.camera ? scene.camera->lookfrom : Vec3(0);
}
}
