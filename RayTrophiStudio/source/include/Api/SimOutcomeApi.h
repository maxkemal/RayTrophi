#pragma once

#include "json.hpp"
#include <string>

namespace rtapi {

bool simDomainCommitOutcome(const nlohmann::json& params, nlohmann::json& out, std::string& error);
bool simDomainSnapshot(const std::string& operation,
                       const std::string& domain,
                       const std::string& path,
                       nlohmann::json& out,
                       std::string& error);

} // namespace rtapi
