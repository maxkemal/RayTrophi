#include "RtPythonBoneAttachment.h"

#include "Api/RtApiBoneAttachment.h"
#include "RtPyCommon.h"

#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

py::object toPython(const nlohmann::json& value) {
    return py::module_::import("json").attr("loads")(value.dump());
}

} // namespace

namespace rtpy {

void registerBoneAttachmentBindings(py::module_& anim) {
    anim.def(
        "attach_to_bone",
        [](const std::string& objectName,
           const std::string& character,
           const std::string& boneName,
           const std::vector<float>& offset,
           const std::vector<float>& rotationDeg,
           const std::vector<float>& scale,
           bool enabled,
           bool keepWorldPose) {
            nlohmann::json params = {
                {"object_name", objectName},
                {"character", character},
                {"bone_name", boneName},
                {"offset", offset},
                {"rotation_deg", rotationDeg},
                {"scale", scale},
                {"enabled", enabled},
                {"keep_world_pose", keepWorldPose}
            };
            nlohmann::json output;
            requireResult(rtapi::boneAttachmentCommand("attach", params, output));
            return toPython(output);
        },
        py::arg("object_name"),
        py::arg("character"),
        py::arg("bone_name"),
        py::arg("offset") = std::vector<float>{0.0f, 0.0f, 0.0f},
        py::arg("rotation_deg") = std::vector<float>{0.0f, 0.0f, 0.0f},
        py::arg("scale") = std::vector<float>{1.0f, 1.0f, 1.0f},
        py::arg("enabled") = true,
        py::arg("keep_world_pose") = false);

    anim.def(
        "detach_from_bone",
        [](const std::string& objectName) {
            nlohmann::json params = {{"object_name", objectName}};
            nlohmann::json output;
            requireResult(rtapi::boneAttachmentCommand("detach", params, output));
            return toPython(output);
        },
        py::arg("object_name"));

    anim.def(
        "list_bone_attachments",
        [](const std::string& character) {
            nlohmann::json params = nlohmann::json::object();
            if (!character.empty()) {
                params["character"] = character;
            }
            nlohmann::json output;
            requireResult(rtapi::boneAttachmentCommand("list", params, output));
            return toPython(output);
        },
        py::arg("character") = "");

    anim.def(
        "clear_bone_attachments",
        [](const std::string& character) {
            nlohmann::json params = nlohmann::json::object();
            if (!character.empty()) {
                params["character"] = character;
            }
            nlohmann::json output;
            requireResult(rtapi::boneAttachmentCommand("clear", params, output));
            return toPython(output);
        },
        py::arg("character") = "");
}

} // namespace rtpy
