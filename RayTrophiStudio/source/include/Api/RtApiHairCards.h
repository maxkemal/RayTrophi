#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"

#include <string>
#include <vector>

namespace rtapi {
// Bakes a groom into a game-ready card mesh (Hair/HairCards.h) and adds it to the scene. The new
// object is an ordinary textured mesh: it keeps the scalp's bone weights, casts shadows, ray
// traces, can be sculpted and painted, and is saved with the project. One undo step.
struct HairCardsRequest {
    std::string groom;
    std::string object;        // "" = "<scalp>_HairCards"; must not exist yet
    int cards = 600;
    int segments = 6;
    int tiles = 8;
    int tile_width = 64;
    float width_scale = 1.15f;
    float variation = 0.2f;
    bool hide_groom = true;    // the strands stay in the project for the next bake
    bool undercoat = false;    // forced true automatically when groom uses mesh fur map
    bool lods = false;         // when true (and lod_cards empty), bakes {8800, 3000, 1500}
    std::vector<int> lod_cards;
};
Result bakeHairCards(const HairCardsRequest& request, nlohmann::json& out);
} // namespace rtapi
