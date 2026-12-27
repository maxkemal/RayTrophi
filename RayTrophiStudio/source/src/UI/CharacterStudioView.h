#pragma once
#include "Api/RtApiResult.h"
#include <memory>
#include <string>
#include <vector>

class Hittable;
struct SceneData;
struct UIContext;
class Ray;

namespace rtapi {
Result characterStudioView(const std::string& character);
}

namespace CharacterStudio {
using Objects = std::vector<std::shared_ptr<Hittable>>;
#ifdef RT_PLAYER
inline constexpr bool isolated() { return false; }
#else
bool isolated();
bool filter(const Objects& objects, Objects& visible);
bool pick(UIContext& ctx, const Ray& ray);
void maintain(bool panelOpen);
#endif

template <typename Preset>
Preset lighting(Preset scene) {
    return isolated() ? Preset::Classic : scene;
}
}
