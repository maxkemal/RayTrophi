#include "RtIpcHairCards.h"

#include "Api/RtApiGameFur.h"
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
        if (params.contains("undercoat")) {
            if (params["undercoat"].is_boolean()) request.undercoat = params["undercoat"].get<bool>();
            else wrong = "undercoat: expected true or false";
        }
        if (params.contains("lods")) {
            if (params["lods"].is_boolean()) request.lods = params["lods"].get<bool>();
            else wrong = "lods: expected true or false";
        }
        if (params.contains("lod_cards") && !params["lod_cards"].is_null()) {
            if (params["lod_cards"].is_array()) {
                for (const auto& item : params["lod_cards"]) {
                    if (item.is_number_integer() && item.get<double>() >= 1 && item.get<double>() <= 20000)
                        request.lod_cards.push_back(item.get<int>());
                    else { wrong = "lod_cards: expected integers in 1..20000"; break; }
                }
            } else wrong = "lod_cards: expected array of integers";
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
    if (method == "hair.bake_game_fur") {
        rtapi::GameFurRequest request;
        std::string wrong;
        if (params.contains("character")) {
            if (params["character"].is_string()) request.character = params["character"].get<std::string>();
            else wrong = "character: expected string";
        }
        if (wrong.empty() && params.contains("quality")) {
            if (params["quality"].is_string()) request.quality = params["quality"].get<std::string>();
            else wrong = "quality: expected string ('light' or 'cinematic_light')";
        }
        if (wrong.empty() && params.contains("resolution")) {
            if (params["resolution"].is_number_integer()) request.resolution = params["resolution"].get<int>();
            else wrong = "resolution: expected integer";
        }
        if (wrong.empty() && params.contains("lods")) {
            if (params["lods"].is_boolean()) request.lods = params["lods"].get<bool>();
            else wrong = "lods: expected boolean";
        }
        if (wrong.empty() && params.contains("hide_groom")) {
            if (params["hide_groom"].is_boolean()) request.hide_groom = params["hide_groom"].get<bool>();
            else wrong = "hide_groom: expected boolean";
        }
        if (wrong.empty() && request.character.empty()) wrong = "missing required parameter: character";
        if (!wrong.empty()) {
            output = {{"__error", wrong}, {"code", "invalid_parameter"}};
            return true;
        }
        output = enqueue([request](UIContext&) -> Json {
            Json out;
            const auto r = rtapi::bakeGameFur(request, out);
            if (!r.ok) return {{"__error", r.error}, {"code", "game_fur_failed"}};
            return out;
        });
        return true;
    }
    return false;
}
