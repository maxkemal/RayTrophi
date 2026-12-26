/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          Api/RtPyScene.cpp
* Author:        Kemal Demirtas
* Date:          July 2026
* License:       MIT
* =========================================================================
*
* Python bindings for the scene-core surface: rt.select (new), rt.material
* (asset management added, parameter get/set moved here) and rt.lights
* (parameters added, existing functions moved here).
*
* Split out of RtPython.cpp, which was already at its size budget. The `rt`
* module object is passed in from PYBIND11_EMBEDDED_MODULE — submodules can be
* defined from any translation unit as long as it happens during that one call.
*/

#include "RtPyCommon.h"
#include "RtApiInternal.h"
#include "Core/RuntimeProjectHost.h"
#include "Api/RtApiPlayerOperator.h"

#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "Api/RtApiScene.h"
#include "Api/RtApiMaterial.h"

namespace py = pybind11;

namespace rtpy {
namespace {

py::dict lightToDict(const rtapi::LightInfo& info) {
    py::dict item;
    item["index"] = info.index;
    item["name"] = info.name;
    item["type"] = info.type;
    item["position"] = vec3ToPython(info.position);
    item["direction"] = vec3ToPython(info.direction);
    item["color"] = vec3ToPython(info.color);
    item["intensity"] = info.intensity;
    item["radius"] = info.radius;
    item["spot_angle"] = info.spot_angle;
    item["spot_falloff"] = info.spot_falloff;
    item["width"] = info.width;
    item["height"] = info.height;
    item["visible"] = info.visible;
    item["cast_shadows"] = info.cast_shadows;
    item["distance_falloff"] = info.distance_falloff;
    item["influence_range"] = info.influence_range;
    item["influence_range_auto"] = info.influence_range_auto;
    item["influence_range_effective"] = info.influence_range_effective;
    item["influence_box_enabled"] = info.influence_box_enabled;
    item["influence_box_min"] = vec3ToPython(info.influence_box_min);
    item["influence_box_max"] = vec3ToPython(info.influence_box_max);
    return item;
}

py::dict materialToDict(const rtapi::MaterialInfo& info) {
    py::dict item;
    item["id"] = info.id;
    item["name"] = info.name;
    item["type"] = info.type;
    return item;
}

} // namespace

void registerSceneBindings(py::module_& module) {
    auto player = module.def_submodule("player", "Player presentation controls");
    player.def("runtime_status", [] {
        if (!rtapi::g_ctx) {
            throw std::runtime_error("No bound runtime context");
        }
        const auto status = AppRuntime::runtimeStatus(*rtapi::g_ctx);
        return py::module_::import("json").attr("loads")(status.dump());
    }, "Read Player scene status and any startup failure diagnostics.");
    player.def("operator", [](const std::string& operation, const py::dict& config) {
        const auto codec = py::module_::import("json");
        const auto encoded = py::cast<std::string>(codec.attr("dumps")(config));
        const auto request = nlohmann::json::parse(encoded, nullptr, false);
        if (request.is_discarded()) {
            throw py::value_error("operator config must be JSON-compatible");
        }
        nlohmann::json output;
        requireResult(rtapi::playerOperator(operation, request, output));
        return codec.attr("loads")(output.dump());
    }, py::arg("operation") = "status", py::arg("config") = py::dict());
    player.def("display", [] {
        nlohmann::json output;
        requireResult(AppRuntime::runtimeDisplayStatus(output));
        return py::module_::import("json").attr("loads")(output.dump());
    });
    player.def("set_display", [](const py::dict& settings) {
        const auto encoded = py::cast<std::string>(
            py::module_::import("json").attr("dumps")(settings));
        const auto params = nlohmann::json::parse(encoded, nullptr, false);
        if (params.is_discarded()) {
            throw py::value_error("display settings must be JSON-compatible");
        }
        requireResult(AppRuntime::setRuntimeDisplay(params));
        nlohmann::json output;
        requireResult(AppRuntime::runtimeDisplayStatus(output));
        return py::module_::import("json").attr("loads")(output.dump());
    }, py::arg("settings"));
    player.def("set_body_overlay", [](bool enabled) {
        requireResult(AppRuntime::setRuntimeDisplay({{"body_overlay", enabled}}));
    }, py::arg("enabled").noconvert());
    player.def("set_video_card", [](bool enabled) {
        requireResult(AppRuntime::setRuntimeDisplay({{"video_card", enabled}}));
    }, py::arg("enabled").noconvert());

    // -----------------------------------------------------------------------
    // rt.select — most editor operations are selection-driven. Not undoable.
    // -----------------------------------------------------------------------
    py::module_ select = module.def_submodule(
        "select", "Scene selection (drives the editor's selection-based operations)");

    select.def("list", [] {
        py::list result;
        for (const rtapi::SelectionItem& item : rtapi::listSelection()) {
            py::dict entry;
            entry["type"] = item.type;
            entry["name"] = item.name;
            entry["index"] = item.index;
            entry["primary"] = item.primary;
            result.append(std::move(entry));
        }
        return result;
    }, "Currently selected items; 'primary' marks the one the gizmo follows.");

    select.def("object", [](const std::string& name, bool additive) {
        requireResult(rtapi::selectObject(name, additive));
    }, py::arg("name"), py::arg("additive") = false);

    select.def("deselect", [](const std::string& name) {
        requireResult(rtapi::deselectObject(name));
    }, py::arg("name"));

    select.def("light", [](int index, bool additive) {
        requireResult(rtapi::selectLight(index, additive));
    }, py::arg("index"), py::arg("additive") = false);

    select.def("all", [] {
        int count = 0;
        requireResult(rtapi::selectAllObjects(count));
        return count;
    }, "Selects every non-deleted flat mesh; returns how many were selected.");

    select.def("clear", [] { requireResult(rtapi::clearSelection()); });

    // -----------------------------------------------------------------------
    // rt.material — get/set edit parameters through an OBJECT; the asset calls
    // manage the materials themselves.
    // -----------------------------------------------------------------------
    py::module_ materials = module.def_submodule(
        "material", "Material parameters and material asset management");

    materials.def("get", [](const std::string& object_name, const std::string& param) -> py::object {
        rtapi::MaterialParamValue value;
        requireResult(rtapi::getMaterialParam(object_name, param, value));
        if (value.is_color) return vec3ToPython(value.color);
        return py::float_(value.scalar);
    }, py::arg("object_name"), py::arg("param"));

    materials.def("set", [](const std::string& object_name, const std::string& param,
                            const py::handle& value) {
        if (PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr())) {
            requireResult(rtapi::setMaterialParam(object_name, param, py::cast<float>(value)));
        } else {
            requireResult(rtapi::setMaterialParam(object_name, param, vec3FromPython(value)));
        }
    }, py::arg("object_name"), py::arg("param"), py::arg("value"));

    materials.def("list", [] {
        py::list result;
        for (const rtapi::MaterialInfo& info : rtapi::listMaterials())
            result.append(materialToDict(info));
        return result;
    }, "Every registered material asset.");

    materials.def("info", [](const std::string& name) {
        rtapi::MaterialInfo info;
        requireResult(rtapi::getMaterial(name, info));
        return materialToDict(info);
    }, py::arg("name"));

    materials.def("create", [](const std::string& type, const std::string& name,
                               const std::string& clone_from) {
        std::string created;
        requireResult(rtapi::createMaterial(type, name, created, clone_from));
        return created;
    }, py::arg("type") = std::string("principled"), py::arg("name") = std::string(),
       py::arg("clone_from") = std::string(),
       "Creates a material asset. Returns the registered name, which may differ "
       "from the requested one when that name was taken.");

    materials.def("of_object", [](const std::string& object_name) {
        return rtapi::objectMaterials(object_name);
    }, py::arg("object_name"), "Material names used by an object.");

    materials.def("assign", [](const std::string& object_name, const std::string& material_name,
                               const std::string& source_material_name) {
        requireResult(rtapi::assignMaterial(object_name, material_name, source_material_name));
    }, py::arg("object_name"), py::arg("material_name"),
       py::arg("source_material_name") = std::string(),
       "Replaces all slots, or only the named source material when specified.");

    materials.def("set_texture", [](const std::string& material_name, const std::string& slot,
                                    const std::string& filepath) {
        requireResult(rtapi::setMaterialTexture(material_name, slot, filepath));
    }, py::arg("material_name"), py::arg("slot"), py::arg("filepath"),
       "Slots: base_color|roughness|metallic|normal|emission|opacity|specular|"
       "transmission|height (Principled BSDF only).");

    materials.def("clear_texture", [](const std::string& material_name, const std::string& slot) {
        requireResult(rtapi::clearMaterialTexture(material_name, slot));
    }, py::arg("material_name"), py::arg("slot"));

    materials.def("memory", []() {
        nlohmann::json output;
        requireResult(rtapi::materialMemory(output));
        return py::module_::import("json").attr("loads")(output.dump());
    });
    materials.def("purge_unused", [](bool dry_run) {
        nlohmann::json output;
        requireResult(rtapi::purgeUnusedMaterials(dry_run, output));
        return py::module_::import("json").attr("loads")(output.dump());
    }, py::arg("dry_run") = true);
    materials.def("textures", [](const std::string& material_name) {
        py::list result;
        for (const auto& binding : rtapi::materialTextureSlots(material_name)) {
            py::dict entry;
            entry["slot"] = binding.slot;
            entry["texture"] = binding.texture;
            result.append(std::move(entry));
        }
        return result;
    }, py::arg("material_name"),
       "Populated texture slots as {slot, texture}. 'texture' is the texture's "
       "identity (file path, or an 'embedded_...' cache key) — two materials "
       "reporting the same one are sharing a single decoded image.");

    // get/set above edit through an OBJECT (every material that object's flat
    // meshes reference gets the same value). get_param/set_param edit exactly
    // one material ASSET, by name — the primitive a script needs when an
    // object carries several different materials (a carafe's glass body +
    // brass cap + rubber foot on one flat mesh) and only one of them should
    // change. Same param vocabulary as get/set.
    materials.def("get_param", [](const std::string& material_name, const std::string& param) -> py::object {
        rtapi::MaterialParamValue value;
        requireResult(rtapi::getMaterialParamByName(material_name, param, value));
        if (value.is_color) return vec3ToPython(value.color);
        return py::float_(value.scalar);
    }, py::arg("material_name"), py::arg("param"));

    materials.def("set_param", [](const std::string& material_name, const std::string& param,
                                  const py::handle& value) {
        if (PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr())) {
            requireResult(rtapi::setMaterialParamByName(material_name, param, py::cast<float>(value)));
        } else {
            requireResult(rtapi::setMaterialParamByName(material_name, param, vec3FromPython(value)));
        }
    }, py::arg("material_name"), py::arg("param"), py::arg("value"));

    // -----------------------------------------------------------------------
    // rt.lights — indexed into scene.lights; undoable.
    // -----------------------------------------------------------------------
    py::module_ lights = module.def_submodule("lights", "Scene light operations");

    lights.def("list", [] {
        py::list result;
        for (const rtapi::LightInfo& info : rtapi::listLights())
            result.append(lightToDict(info));
        return result;
    });

    lights.def("get", [](int index) {
        rtapi::LightInfo info;
        requireResult(rtapi::getLight(index, info));
        return lightToDict(info);
    }, py::arg("index"));

    lights.def("add", [](const std::string& type, const py::handle& position) {
        std::string name;
        requireResult(rtapi::addLight(type, vec3FromPython(position), name));
        return name;
    }, py::arg("type"), py::arg("position"));

    lights.def("delete", [](int index) { requireResult(rtapi::deleteLight(index)); },
               py::arg("index"));

    lights.def("set_position", [](int index, const py::handle& position) {
        requireResult(rtapi::setLightPosition(index, vec3FromPython(position)));
    }, py::arg("index"), py::arg("position"));

    lights.def("set_direction", [](int index, const py::handle& direction) {
        requireResult(rtapi::setLightDirection(index, vec3FromPython(direction)));
    }, py::arg("index"), py::arg("direction"),
       "Directional and spot lights only.");

    lights.def("set_color", [](int index, const py::handle& color) {
        requireResult(rtapi::setLightColor(index, vec3FromPython(color)));
    }, py::arg("index"), py::arg("color"));

    lights.def("set_intensity", [](int index, float intensity) {
        requireResult(rtapi::setLightIntensity(index, intensity));
    }, py::arg("index"), py::arg("intensity"));

    lights.def("set_visible", [](int index, bool visible) {
        requireResult(rtapi::setLightVisible(index, visible));
    }, py::arg("index"), py::arg("visible"));

    lights.def("set_cast_shadows", [](int index, bool cast_shadows) {
        requireResult(rtapi::setLightCastShadows(index, cast_shadows));
    }, py::arg("index"), py::arg("cast_shadows"));

    lights.def("set_distance_falloff", [](int index, float distance_falloff) {
        requireResult(rtapi::setLightDistanceFalloff(index, distance_falloff));
    }, py::arg("index"), py::arg("distance_falloff"));

    lights.def("set_influence", [](int index, py::object range, py::object box_enabled,
                                   py::object box_min, py::object box_max) {
        rtapi::LightInfluenceEdit edit;
        if (!range.is_none()) { edit.has_range = true; edit.range = range.cast<float>(); }
        if (!box_enabled.is_none()) { edit.has_box_enabled = true; edit.box_enabled = box_enabled.cast<bool>(); }
        if (!box_min.is_none()) { edit.has_box_min = true; edit.box_min = vec3FromPython(box_min); }
        if (!box_max.is_none()) { edit.has_box_max = true; edit.box_max = vec3FromPython(box_max); }
        requireResult(rtapi::setLightInfluence(index, edit));
        rtapi::LightInfo info;
        requireResult(rtapi::getLight(index, info));
        return lightToDict(info);
    }, py::arg("index"), py::arg("range") = py::none(), py::arg("box_enabled") = py::none(),
       py::arg("box_min") = py::none(), py::arg("box_max") = py::none(),
       "Realtime influence bound. range >= 0 (0 = auto); an enabled box needs "
       "max > min on every axis. Returns the light as lights.get does.");

    lights.def("rename", [](int index, const std::string& name) {
        requireResult(rtapi::renameLight(index, name));
    }, py::arg("index"), py::arg("name"));

    lights.def("set_param", [](int index, const std::string& param, float value) {
        requireResult(rtapi::setLightParam(index, param, value));
    }, py::arg("index"), py::arg("param"), py::arg("value"),
       "radius | spot_angle | spot_falloff | width | height | intensity | influence_range");
}

} // namespace rtpy
