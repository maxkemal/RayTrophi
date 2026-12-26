#include "RtIpcWorldTime.h"
#include "Api/RtApiWorldTime.h"
using Json=nlohmann::json;
bool dispatchWorldTimeIpc(const std::string& method,const Json& params,
                          const RtIpcWorldTimeEnqueue& enqueue,Json& output) {
    // One literal comparison per method: the descriptor generator and the audit read them.
    if (method == "world.time.get") {
        output=enqueue([params](UIContext&)->Json {
            if (!params.is_null() && (!params.is_object() || !params.empty()))
                return {{"__error",params.is_object()?params.begin().key()+": unknown field":"params: expected object"}};
            Json out;
            auto r=rtapi::worldTimeGet(out);
            if (!r.ok) return {{"__error",r.error},{"code","world_time_failed"}};
            return out;
        });
        return true;
    }
    if (method == "world.time.set") {
        output=enqueue([params](UIContext&)->Json {
            Json out;
            auto r=rtapi::worldTimeSet(params,out);
            if (!r.ok) return {{"__error",r.error},{"code","world_time_failed"}};
            return out;
        });
        return true;
    }
    return false;
}
