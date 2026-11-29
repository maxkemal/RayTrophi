#pragma once

#include "json.hpp"

namespace rtapi {

struct Result;

Result runAtomicBatch(const nlohmann::json& calls, nlohmann::json& output,
                      bool include_transaction = false);

} // namespace rtapi
