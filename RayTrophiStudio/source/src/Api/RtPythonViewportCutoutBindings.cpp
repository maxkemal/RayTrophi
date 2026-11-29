// Studio-only Python transport. Shared services and IPC live in the original module.
#include "Api/RtApiPresentationTier.h"
#include "Api/RtApi.h"
#include "RtViewportCutoutBindings.h"
#include "Api/RtApiViewportCutout.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <optional>
#include <stdexcept>

using nlohmann::json;
namespace py = pybind11;

void registerViewportCutoutPython(pybind11::module_& viewport) {
    viewport.def("get_presentation_status", [] {
        nlohmann::json value;
        const auto status = rtapi::getPresentationStatus(value);
        if (!status.ok) {
            throw pybind11::value_error(status.error);
        }
        return pybind11::module_::import("json").attr("loads")(value.dump());
    });
    viewport.def("set_presentation_tier", [](const std::string& tier) {
        nlohmann::json value;
        const auto status = rtapi::setPresentationTier(tier, value);
        if (!status.ok) {
            throw pybind11::value_error(status.error);
        }
        return pybind11::module_::import("json").attr("loads")(value.dump());
    }, pybind11::arg("tier"));
    viewport.def("set_skinned_as_policy", [](pybind11::object minScreenPx,
                                             pybind11::object maxDeferFrames) {
        std::optional<double> px;
        std::optional<int64_t> frames;
        if (!minScreenPx.is_none()) {
            if (pybind11::isinstance<pybind11::bool_>(minScreenPx) ||
                !(pybind11::isinstance<pybind11::float_>(minScreenPx) ||
                  pybind11::isinstance<pybind11::int_>(minScreenPx)))
                throw pybind11::type_error("min_screen_px must be a number");
            px = minScreenPx.cast<double>();
        }
        if (!maxDeferFrames.is_none()) {
            if (pybind11::isinstance<pybind11::bool_>(maxDeferFrames) ||
                !pybind11::isinstance<pybind11::int_>(maxDeferFrames))
                throw pybind11::type_error("max_defer_frames must be an integer");
            frames = maxDeferFrames.cast<int64_t>();
        }
        nlohmann::json value;
        const auto status = rtapi::setSkinnedAsPolicy(px, frames, value);
        if (!status.ok) {
            throw pybind11::value_error(status.error);
        }
        return pybind11::module_::import("json").attr("loads")(value.dump());
    }, pybind11::arg("min_screen_px") = pybind11::none(),
       pybind11::arg("max_defer_frames") = pybind11::none());

    viewport.def("automatic_cutout", &rtapi::viewportAutomaticCutout);
    viewport.def(
        "set_automatic_cutout",
        [](pybind11::object value) {
            if (!pybind11::isinstance<pybind11::bool_>(value))
                throw pybind11::type_error("enabled must be a boolean");
            const auto r = rtapi::setViewportAutomaticCutout(value.cast<bool>());
            if (!r.ok)
                throw std::runtime_error(r.error);
        },
        pybind11::arg("enabled"));
}
