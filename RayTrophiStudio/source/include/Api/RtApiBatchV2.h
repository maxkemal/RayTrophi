#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"
#include <string>

namespace rtapi {


Result runAtomicBatch(const nlohmann::json& calls, nlohmann::json& output,
                      bool include_transaction = false, const std::string& ai_title = {});

struct AiTurnSummary {
    std::string transaction_id;
    nlohmann::json summary;
};

const AiTurnSummary& latestAiTurn();
bool canUndoAiTurn(const std::string& transaction_id);

} // namespace rtapi
