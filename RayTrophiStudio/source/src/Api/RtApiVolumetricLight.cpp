#include "Api/RtApiVolumetricLight.h"
#include "RtApiInternal.h"
#include "Atmosphere/VolumetricLightSettings.h"
#include "ProjectManager.h"
#include "Viewport/ShadowDirtyReasons.h"
#include "Viewport/VolumetricLight.h"
#include "globals.h"

namespace rtapi {
using Json = nlohmann::json;

Result worldLightVolumeGet(Json& out) {
    if (!g_ctx) return notBound();
    out = atmosphere::volumetricLightToJson(atmosphere::volumetricLight());
    const Backend::VolumetricLightStatus s = Backend::VolumetricLight::global().status();
    out["drawn"] = s.drawn;
    out["reason"] = s.reason;
    out["available"] = s.available;
    out["sun_shadow"] = s.sun_shadow;
    out["cascades"] = s.cascades;
    out["cloud_shadow"] = s.cloud_shadow;
    out["dispatches"] = s.dispatches;
    out["range_m"] = 250.0;
    // Air beyond this is lit but casts no visible shaft.
    out["shadow_distance_m"] = RayFusion::shadowCascadeTuning().sun_shadow_distance_m;
    return Result::success();
}

Result worldLightVolumeSet(const Json& patch, Json& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto next = atmosphere::volumetricLight();
    std::string error;
    if (!atmosphere::volumetricLightFromJson(patch, next, error))
        return Result::fail("world.light_volume: " + error);
    atmosphere::setVolumetricLight(next);
    g_viewport_world_dirty = true; // redraw; the path tracer does not read this
    ProjectManager::getInstance().markModified();
    return worldLightVolumeGet(out);
}
} // namespace rtapi
