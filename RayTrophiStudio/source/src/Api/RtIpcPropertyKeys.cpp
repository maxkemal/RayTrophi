#include "RtIpcPropertyKeys.h"

#include "Api/RtApiAnimation.h"

#include <limits>

namespace {

using json = nlohmann::json;

json invalid(const std::string& field, const std::string& text) {
    return {{"__error", field + ": " + text}, {"code", "invalid_parameter"}, {"field", field}};
}

// Every read is checked first: json built without exceptions ends the
// application on a value of the wrong type.
bool readText(const json& params, const char* key, bool required, std::string& value, json& error) {
    const auto it = params.find(key);
    if (it == params.end() || it->is_null()) {
        if (required) error = invalid(key, "is required");
        return !required;
    }
    if (!it->is_string()) { error = invalid(key, "expected text"); return false; }
    value = it->get<std::string>();
    return true;
}

bool readFrame(const json& params, int& frame, json& error) {
    const auto it = params.find("frame");
    if (it == params.end() || !it->is_number()) { error = invalid("frame", "expected a whole number"); return false; }
    const double value = it->get<double>();
    if (!(value >= 0.0 && value <= static_cast<double>(std::numeric_limits<int>::max())) ||
        value != static_cast<double>(static_cast<int>(value))) {
        error = invalid("frame", "expected a whole number >= 0");
        return false;
    }
    frame = static_cast<int>(value);
    return true;
}

bool readRequest(const json& params, rtapi::PropertyKeyRequest& request, json& error) {
    if (!readText(params, "kind", true, request.kind, error) ||
        !readText(params, "target", false, request.target, error) ||
        !readFrame(params, request.frame, error))
        return false;
    if (const auto it = params.find("properties"); it != params.end() && !it->is_null()) {
        if (!it->is_array()) { error = invalid("properties", "expected a list of names"); return false; }
        for (const json& name : *it) {
            if (!name.is_string()) { error = invalid("properties", "expected a list of names"); return false; }
            request.properties.push_back(name.get<std::string>());
        }
    }
    return true;
}

bool readValues(const json& params, std::vector<rtapi::PropertyKeyValue>& values, json& error) {
    const auto it = params.find("values");
    if (it == params.end() || it->is_null()) return true;
    if (!it->is_object()) { error = invalid("values", "expected {property: number | [x, y, z]}"); return false; }
    for (auto entry = it->begin(); entry != it->end(); ++entry) {
        rtapi::PropertyKeyValue value;
        value.property = entry.key();
        const json& v = entry.value();
        const auto add = [&value](const json& number) {
            if (number.is_boolean()) value.value.push_back(number.get<bool>() ? 1.0f : 0.0f);
            else if (number.is_number()) value.value.push_back(number.get<float>());
            else return false;
            return true;
        };
        bool ok = true;
        if (v.is_array()) { for (const json& number : v) ok = ok && add(number); }
        else ok = add(v);
        if (!ok) { error = invalid("values." + value.property, "expected a number or [x, y, z]"); return false; }
        values.push_back(std::move(value));
    }
    return true;
}

json keyJson(const rtapi::PropertyKeyInfo& info) {
    json out = {{"kind", info.kind}, {"track", info.track}, {"frame", info.frame}};
    if (info.kind == "terrain") {
        out["width"] = info.width;
        out["height"] = info.height;
        out["height_min"] = info.height_min;
        out["height_max"] = info.height_max;
        out["height_mean"] = info.height_mean;
        out["bytes"] = info.bytes;
        return out;
    }
    if (info.kind == "material") out["material"] = info.material;
    json values = json::object();
    for (const rtapi::PropertyKeyValue& v : info.values) {
        if (v.value.size() == 1) values[v.property] = v.value[0];
        else values[v.property] = v.value;
    }
    out["values"] = std::move(values);
    if (!info.clouds_json.empty()) out["clouds"] = json::parse(info.clouds_json, nullptr, false);
    return out;
}

json failure(const rtapi::Result& result) { return {{"__error", result.error}}; }

} // namespace

bool dispatchPropertyKeysIpc(const std::string& method, const nlohmann::json& params,
                             const RtIpcPropertyKeysEnqueue& enqueue, nlohmann::json& output) {
    if (method == "anim.list_keyable") {
        output = enqueue([](UIContext&) {
            std::vector<rtapi::KeyableInfo> kinds;
            if (const rtapi::Result r = rtapi::listKeyable(kinds); !r.ok) return failure(r);
            json out = json::object();
            for (const rtapi::KeyableInfo& kind : kinds) {
                json properties = json::array();
                for (const rtapi::KeyablePropertyInfo& p : kind.properties)
                    properties.push_back({{"name", p.name}, {"group", p.group}, {"components", p.components},
                                          {"accepts_value", p.accepts_value}});
                out[kind.kind] = {{"targets", kind.targets}, {"properties", std::move(properties)}};
            }
            return out;
        });
        return true;
    }
    if (method == "anim.insert_property_key") {
        rtapi::PropertyKeyRequest request;
        if (!readRequest(params, request, output) || !readText(params, "material", false, request.material, output) ||
            !readValues(params, request.values, output))
            return true;
        output = enqueue([request](UIContext&) {
            rtapi::PropertyKeyInfo info;
            if (const rtapi::Result r = rtapi::insertPropertyKey(request, info); !r.ok) return failure(r);
            return keyJson(info);
        });
        return true;
    }
    if (method == "anim.remove_property_key") {
        rtapi::PropertyKeyRequest request;
        if (!readRequest(params, request, output)) return true;
        output = enqueue([request](UIContext&) {
            bool remaining = false;
            if (const rtapi::Result r = rtapi::removePropertyKey(request, remaining); !r.ok) return failure(r);
            return json{{"ok", true}, {"remaining", remaining}};
        });
        return true;
    }
    if (method == "anim.list_property_keys") {
        std::string kind, target;
        if (!readText(params, "kind", true, kind, output) || !readText(params, "target", false, target, output))
            return true;
        output = enqueue([kind, target](UIContext&) {
            std::vector<rtapi::PropertyKeyInfo> keys;
            if (const rtapi::Result r = rtapi::listPropertyKeys(kind, target, keys); !r.ok) return failure(r);
            json out = json::array();
            for (const rtapi::PropertyKeyInfo& key : keys) out.push_back(keyJson(key));
            return json{{"keys", std::move(out)}};
        });
        return true;
    }
    return false;
}
