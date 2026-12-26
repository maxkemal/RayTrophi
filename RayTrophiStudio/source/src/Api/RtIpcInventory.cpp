#include "RtIpcInventory.h"
#include "Api/RtApiInventory.h"

bool dispatchInventoryIpc(const std::string& method, const nlohmann::json& params,
                          const RtIpcInventoryEnqueue& enqueue, nlohmann::json& output) {
    using Json = nlohmann::json;
    const char* op = nullptr;
    if (method == "inventory.get") op = "get";
    else if (method == "inventory.status") op = "status";
    else if (method == "inventory.configure") op = "configure";
    else if (method == "inventory.add") op = "add";
    else if (method == "inventory.remove") op = "remove";
    else if (method == "inventory.transfer") op = "transfer";
    else if (method == "inventory.load_definitions") op = "load_definitions";
    else if (method == "inventory.pickup") op = "pickup";
    else if (method == "inventory.drop") op = "drop";
    else return false;
    output = enqueue([op, request = params.is_null() ? Json::object() : params](UIContext&) mutable {
        if (!request.is_object()) return Json{{"__error", "params: expected object"}};
        request["op"] = op;
        Json out;
        auto result = rtapi::inventory(request, out);
        if (!result.ok) {
            if (!out.is_object()) out = Json::object();
            out["__error"] = result.error;
        }
        return out;
    });
    return true;
}
