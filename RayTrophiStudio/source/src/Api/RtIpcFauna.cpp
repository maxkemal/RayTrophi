#include "RtIpcFauna.h"
#include "Api/RtApiFauna.h"

using Json = nlohmann::json;

bool dispatchFaunaIpc(const std::string& method, const Json& params,
                      const RtIpcFaunaEnqueue& enqueue, Json& output) {
    using Read = rtapi::Result (*)(Json&);
    using Call = rtapi::Result (*)(const Json&, Json&);
    Read read = nullptr;
    Call call = nullptr;
    if (method == "fauna.species") read = rtapi::faunaSpecies;
    else if (method == "fauna.get") read = rtapi::faunaGet;
    else if (method == "fauna.status") read = rtapi::faunaStatus;
    else if (method == "fauna.set") call = rtapi::faunaSet;
    else if (method == "fauna.sample") call = rtapi::faunaSample;
    else if (method == "fauna.disturb") call = [](const Json& p, Json& out) {
        out = Json::object();
        return rtapi::faunaDisturb(p);
    };
    else return false;

    output = enqueue([read, call, p = params.is_null() ? Json::object() : params](UIContext&) -> Json {
        Json out;
        if (read && (!p.is_object() || !p.empty()))
            return {{"code","fauna_failed"},{"__error", p.is_object() ? p.begin().key() + ": unknown field" : "params: expected object"}};
        auto r = read ? read(out) : call(p, out);
        if (!r.ok) return {{"code","fauna_failed"},{"__error",r.error}};
        return out;
    });
    return true;
}
