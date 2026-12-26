#include "RtIpcHairCards.h"

#include "Api/RtApiHairCards.h"

using Json = nlohmann::json;

bool dispatchHairCardsIpc(const std::string& method, const Json& params,
                          const RtIpcWorldTimeEnqueue& enqueue, Json& output) {
    if (method == "hair.bake_cards") {
        rtapi::HairCardsRequest request;
        std::string wrong;
        // Reading another JSON type would end the application, so every field is checked first.
        const auto text = [&](const char* key, std::string& value) {
            if (!params.contains(key) || params[key].is_null()) return;
            if (params[key].is_string()) value = params[key].get<std::string>();
            else wrong = std::string(key) + ": expected text";
        };
        const auto whole = [&](const char* key, int& value) {
            if (!params.contains(key) || params[key].is_null()) return;
            const auto& v = params[key];
            if (v.is_number_integer() && v.get<double>() >= 1 && v.get<double>() <= 1000000) value = v.get<int>();
            else wrong = std::string(key) + ": expected a whole number above 0";
        };
        const auto number = [&](const char* key, float& value) {
            if (!params.contains(key) || params[key].is_null()) return;
            if (params[key].is_number()) value = params[key].get<float>();
            else wrong = std::string(key) + ": expected a number";
        };
        text("name", request.groom);
        text("object", request.object);
        whole("cards", request.cards);
        whole("segments", request.segments);
        whole("tiles", request.tiles);
        whole("tile_width", request.tile_width);
        number("width_scale", request.width_scale);
        number("variation", request.variation);
        if (params.contains("hide_groom")) {
            if (params["hide_groom"].is_boolean()) request.hide_groom = params["hide_groom"].get<bool>();
            else wrong = "hide_groom: expected true or false";
        }
        if (wrong.empty() && request.groom.empty()) wrong = "missing required parameter: name";
        if (!wrong.empty()) {
            output = {{"__error", wrong}, {"code", "invalid_parameter"}};
            return true;
        }
        output = enqueue([request](UIContext&) -> Json {
            Json out;
            const auto r = rtapi::bakeHairCards(request, out);
            if (!r.ok) return {{"__error", r.error}, {"code", "hair_cards_failed"}};
            return out;
        });
        return true;
    }
    return false;
}
