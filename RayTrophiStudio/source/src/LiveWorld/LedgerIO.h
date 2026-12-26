#pragma once
#include "json.hpp"
#include <string>

namespace LiveWorld {
// Both functions take the enclosing project or progress document.
// Call on the simulation thread. A missing section denotes an old document.
void encodeLedger(nlohmann::json& document);
bool decodeLedger(const nlohmann::json& document, std::string& error);
} // namespace LiveWorld
