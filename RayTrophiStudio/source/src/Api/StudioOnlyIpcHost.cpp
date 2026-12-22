// Studio-only IPC namespaces: Player link alternative.
//
// PLAYER BUILD ONLY. RtIpc.cpp walks one central chain of per-namespace
// dispatchers. A namespace whose implementation is bound to Studio UI state
// (template hub/session) is not compiled into the Player; its dispatcher is
// defined here and reports "not mine", so the request falls through to the
// existing unknown-method error. Fail-closed, same contract as an unlisted
// method. Studio links the real dispatchers and lists this file as None.
// Plan: docs/dev/RAYTROPHI_PLAYER_PLAN.md (Faz 3c).

#include "RtIpcTemplates.h"
#include "RtIpcVegetation.h"
#include "RtIpcModelGen.h"
#include "RtIpcMeshBoolean.h"
#include "RtIpcWear.h"
#include "Api/RtApiWear.h"
#include "RtIpcPropertyKeys.h"

// template.* : TemplateSession / TemplateHubUI are Studio UI services.
bool dispatchTemplateIpc(const std::string& /*method*/,
                         const nlohmann::json& /*params*/,
                         const RtIpcTemplateEnqueue& /*enqueue*/,
                         nlohmann::json& /*out_result*/) {
    return false;
}

// vegetation.* : the plant generator writes library assets, a Studio authoring step.
bool dispatchVegetationIpc(const std::string& /*method*/,
                           const nlohmann::json& /*params*/,
                           const RtIpcVegetationEnqueue& /*enqueue*/,
                           nlohmann::json& /*output*/) {
    return false;
}

// model.* : compiling text into meshes is a Studio authoring step.
bool dispatchModelGenIpc(const std::string& /*method*/,
                         const nlohmann::json& /*params*/,
                         const RtIpcModelGenEnqueue& /*enqueue*/,
                         nlohmann::json& /*output*/) {
    return false;
}

// mesh.boolean : needs Manifold, which only Studio builds.
bool dispatchMeshBooleanIpc(const std::string& /*method*/,
                            const nlohmann::json& /*params*/,
                            const RtIpcMeshBooleanEnqueue& /*enqueue*/,
                            nlohmann::json& /*output*/) {
    return false;
}

// wear.* : ages meshes with Manifold and the atlas library; the Player only shows the result.
bool dispatchWearIpc(const std::string& /*method*/,
                     const nlohmann::json& /*params*/,
                     const RtIpcWearEnqueue& /*enqueue*/,
                     nlohmann::json& /*output*/) {
    return false;
}

rtapi::Result rtapi::wearMask(const std::string&, int, const std::string&, uint32_t, int, std::vector<uint8_t>&) {
    return Result::fail("shape masks are made in Studio");
}

// anim.*_property_key(s) : timeline authoring; needs the Studio-only V3 water manager.
bool dispatchPropertyKeysIpc(const std::string& /*method*/,
                             const nlohmann::json& /*params*/,
                             const RtIpcPropertyKeysEnqueue& /*enqueue*/,
                             nlohmann::json& /*output*/) {
    return false;
}
