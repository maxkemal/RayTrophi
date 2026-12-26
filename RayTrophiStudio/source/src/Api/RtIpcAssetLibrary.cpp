#ifndef RT_PLAYER
#include "RtIpcAssetLibrary.h"
#include "Api/RtApiAssetLibrary.h"

using Json = nlohmann::json;

bool dispatchAssetLibraryIpc(const std::string& method,
                             const Json& params,
                             const RtIpcAssetLibraryEnqueue& enqueue,
                             Json& output) {
    enum class Kind { None, Read, Call, Add };
    Kind kind = Kind::None;
    rtapi::Result (*readFn)(Json&) = nullptr;
    rtapi::Result (*callFn)(const Json&, Json&) = nullptr;

    if (method == "asset.sources") {
        kind = Kind::Read;
        readFn = rtapi::assetSources;
    } else if (method == "asset.jobs") {
        kind = Kind::Read;
        readFn = rtapi::assetJobs;
    } else if (method == "asset.credits") {
        kind = Kind::Read;
        readFn = rtapi::assetCredits;
    } else if (method == "asset.search") {
        kind = Kind::Call;
        callFn = rtapi::assetSearch;
    } else if (method == "asset.info") {
        kind = Kind::Call;
        callFn = rtapi::assetInfo;
    } else if (method == "asset.fetch") {
        kind = Kind::Call;
        callFn = rtapi::assetFetch;
    } else if (method == "asset.cancel") {
        kind = Kind::Call;
        callFn = rtapi::assetCancel;
    } else if (method == "asset.settings") {
        kind = Kind::Call;
        callFn = rtapi::assetSettings;
    } else if (method == "asset.add") {
        kind = Kind::Add;
    } else {
        return false;
    }

    const Json payload = params.is_null() ? Json::object() : params;
    output = enqueue([kind, readFn, callFn, payload](UIContext& ctx) -> Json {
        if (kind == Kind::Read) {
            if (!payload.is_object() || !payload.empty()) {
                return {{"code", "asset_failed"},
                        {"__error", payload.is_object()
                                        ? payload.begin().key() + ": unknown field"
                                        : "params: expected object"}};
            }
            Json out;
            const auto r = readFn(out);
            if (!r.ok) {
                return {{"code", "asset_failed"}, {"__error", r.error}};
            }
            return out;
        }
        if (!payload.is_object()) {
            return {{"code", "asset_failed"}, {"__error", "params: expected object"}};
        }
        Json out;
        const auto r = (kind == Kind::Add) ? rtapi::assetAdd(ctx, payload, out)
                                           : callFn(payload, out);
        if (!r.ok) {
            return {{"code", "asset_failed"}, {"__error", r.error}};
        }
        return out;
    });
    return true;
}
#endif
