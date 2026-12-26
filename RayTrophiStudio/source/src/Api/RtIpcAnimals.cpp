#include "RtIpcAnimals.h"
#include "Api/RtApiFauna.h"
#include "../Fauna/BirdSceneFeed.h"
#include "../Fauna/FishSceneFeed.h"

using Json = nlohmann::json;

bool dispatchAnimalsIpc(const std::string& method, const Json& params,
                        const RtIpcAnimalsEnqueue& enqueue, Json& output) {
    using Read = rtapi::Result (*)(Json&);
    using Call = rtapi::Result (*)(const Json&, Json&);
    Read read = nullptr;
    Call call = nullptr;
    if (method == "fauna.animals.get") read = rtapi::faunaAnimalsGet;
    else if (method == "fauna.animals.status") read = rtapi::faunaAnimalsStatus;
    else if (method == "fauna.animals.set") call = rtapi::faunaAnimalsSet;
    else if (method == "fauna.animals.around") call = rtapi::faunaAnimalsAround;
    else if (method == "fauna.around") call = rtapi::faunaAround;
    else if (method == "fauna.birds.get") read = Fauna::birdGet;
    else if (method == "fauna.birds.status") read = Fauna::birdStatus;
    else if (method == "fauna.birds.set") call = Fauna::birdSet;
    else if (method == "fauna.birds.around") call = Fauna::birdAround;
    else if (method == "fauna.fish.get") read = Fauna::fishGet;
    else if (method == "fauna.fish.status") read = Fauna::fishStatus;
    else if (method == "fauna.fish.set") call = Fauna::fishSet;
    else if (method == "fauna.fish.around") call = Fauna::fishAround;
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
