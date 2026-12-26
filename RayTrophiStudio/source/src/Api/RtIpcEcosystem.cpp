#include "RtIpcEcosystem.h"
#include "Api/RtApiEcosystem.h"
using Json=nlohmann::json;

bool dispatchEcosystemIpc(const std::string& method,const Json& params,
                          const RtIpcEcosystemEnqueue& enqueue,Json& output) {
    // Every method is compared with ==: the descriptor generator reads these lines.
    rtapi::Result (*call)(const Json&,Json&)=nullptr;
    if (method=="ecosystem.preview") call=rtapi::ecosystemPreview;
    else if (method=="ecosystem.apply") call=rtapi::ecosystemApply;
    else if (method=="ecosystem.why") call=rtapi::ecosystemWhy;
    else return false;
    output=enqueue([params,call](UIContext&)->Json {
        Json out;
        auto result=call(params,out);
        if (!result.ok) return {{"code","ecosystem_failed"},{"__error",result.error}};
        return out;
    });
    return true;
}
