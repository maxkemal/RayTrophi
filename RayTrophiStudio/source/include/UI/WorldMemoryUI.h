#pragma once

#include "json.hpp"

// Stateless authoring panel for LiveWorld spawned objects and the change ledger.
// Uses only Api/RtApiWorldEntities.h. Caller owns both the API reply cache and the
// unsent input fields; closing the panel makes zero API calls.
namespace AppRuntime {

struct WorldMemoryInputs {
    char source_hex[32] = {};
    int cell[2] = {0, 0};
    int candidate = 0;
    int kind = 0; // 0 = removed, 1 = depleted
    double restore_seconds = 0.0; // <= 0 means permanent (field omitted)
};

void drawWorldMemoryUI(bool open, double now, nlohmann::json& replies, WorldMemoryInputs& inputs);

} // namespace AppRuntime
