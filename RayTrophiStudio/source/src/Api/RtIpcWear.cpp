#include "RtIpcWear.h"

#include "Api/RtApiWear.h"

#include <initializer_list>
#include <memory>
#include <utility>

namespace {

using json = nlohmann::json;

json reply(const rtapi::Result& r, json out) {
    if (r.ok) return out;
    if (!out.is_object()) out = json::object();
    out["__error"] = r.error;
    out["code"] = out.contains("field") ? "invalid_parameter" : "wear_failed";
    return out;
}

// A misspelled setting would otherwise be ignored and look like one that has no effect.
bool fields(const json& params, std::initializer_list<const char*> known, json& output) {
    for (const auto& item : params.items()) {
        std::string all;
        bool found = false;
        for (const char* k : known) {
            found |= item.key() == k;
            all += (all.empty() ? "" : ", ") + std::string(k);
        }
        if (found) continue;
        output = reply(rtapi::Result::fail("unknown parameter \"" + item.key() + "\" | " + all), {{"field", item.key()}});
        return false;
    }
    return true;
}

std::string objectOf(const json& params) {
    return params.contains("object") && params["object"].is_string() ? params["object"].get<std::string>() : std::string();
}

} // namespace

bool dispatchWearIpc(const std::string& method, const json& params, const RtIpcWearEnqueue& enqueue, json& output) {
    if (method == "wear.apply") {
        if (!fields(params, {"object", "preset", "amount", "seed", "edges", "scratches", "rust", "dirt", "dust", "stains", "chips", "dents", "relief", "size",
                             "resolution", "separate_layers", "overwrite"}, output))
            return true;
        const auto job = std::make_shared<std::shared_ptr<rtapi::WearJob>>();
        json request(params);
        output = enqueue([request, job](UIContext&) {
            json out;
            const rtapi::Result r = rtapi::wearPrepare(request, *job, out);
            return reply(r, std::move(out));
        });
        if (output.contains("__error")) return true;
        if (const rtapi::Result r = rtapi::wearCompute(**job); !r.ok) {
            output = reply(r, json::object());
            return true;
        }
        output = enqueue([job](UIContext&) {
            json out;
            const rtapi::Result r = rtapi::wearCommit(**job, out);
            return reply(r, std::move(out));
        });
        return true;
    }
    if (method == "wear.presets") {
        if (!fields(params, {}, output)) return true;
        json out;
        const rtapi::Result r = rtapi::wearPresets(out);
        output = reply(r, std::move(out));
        return true;
    }
    if (method == "wear.get") {
        if (!fields(params, {"object"}, output)) return true;
        const std::string object = objectOf(params);
        output = enqueue([object](UIContext&) {
            json out;
            const rtapi::Result r = rtapi::wearGet(object, out);
            return reply(r, std::move(out));
        });
        return true;
    }
    if (method == "wear.clear") {
        if (!fields(params, {"object", "overwrite"}, output)) return true;
        const std::string object = objectOf(params);
        const bool overwrite = params.contains("overwrite") && params["overwrite"].is_boolean() && params["overwrite"].get<bool>();
        output = enqueue([object, overwrite](UIContext&) {
            json out;
            const rtapi::Result r = rtapi::wearClear(object, overwrite, out);
            return reply(r, std::move(out));
        });
        return true;
    }
    return false;
}
