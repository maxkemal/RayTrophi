#ifndef RT_PLAYER
#include "RtPythonAssetLibrary.h"
#include "Api/RtApiAssetLibrary.h"
#include "Api/RtApiInternal.h"

#include <stdexcept>

namespace py = pybind11;

namespace rtpy {
namespace {
using Json = nlohmann::json;

Json arguments(const py::dict& fields) {
    auto text = py::module_::import("json").attr("dumps")(fields, py::arg("allow_nan") = false);
    return Json::parse(text.cast<std::string>());
}

py::object result(const rtapi::Result& r, const Json& out) {
    if (!r.ok) {
        throw std::runtime_error(r.error);
    }
    return py::module_::import("json").attr("loads")(out.dump());
}
} // namespace

void registerAssetLibraryBindings(py::module_& asset) {
    asset.def("sources", []() {
        Json out;
        return result(rtapi::assetSources(out), out);
    }, "List available asset library sources (simready, megascans).");

    asset.def("jobs", []() {
        Json out;
        return result(rtapi::assetJobs(out), out);
    }, "List active and recent asset download/import jobs.");

    asset.def("credits", []() {
        Json out;
        return result(rtapi::assetCredits(out), out);
    }, "List attribution credits for library assets placed in the scene.");

    const auto bindCall = [](py::module_& where, const char* name,
                             rtapi::Result (*fn)(const Json&, Json&), const char* doc) {
        where.def(name, [fn](py::kwargs fields) {
            Json out;
            return result(fn(arguments(fields), out), out);
        }, doc);
    };

    bindCall(asset, "search", rtapi::assetSearch,
             "Search assets: source, text, category, offset, limit (max 200).");
    bindCall(asset, "info", rtapi::assetInfo,
             "Get metadata for one asset: source, id.");
    bindCall(asset, "fetch", rtapi::assetFetch,
             "Download a remote asset package in the background: source, id.");
    bindCall(asset, "cancel", rtapi::assetCancel,
             "Cancel an in-flight download job: job.");
    bindCall(asset, "settings", rtapi::assetSettings,
             "Get or update user asset library settings: megascans_root, cache_limit_gb.");

    asset.def("add", [](py::kwargs fields) {
        if (!rtapi::g_ctx) {
            throw std::runtime_error("Studio UI context is unavailable");
        }
        Json out;
        return result(rtapi::assetAdd(*rtapi::g_ctx, arguments(fields), out), out);
    }, "Add an asset to the scene (downloads first if needed): source, id, position, name, variant.");
}
} // namespace rtpy
#endif
