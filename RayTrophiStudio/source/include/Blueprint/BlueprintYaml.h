#pragma once

#include "json.hpp"

#include <string>
#include <string_view>

namespace Blueprint {

// Parses a strict, documented YAML SUBSET (see docs/dev/WORLD_BLUEPRINT.md,
// "YAML authoring") into JSON. Returns true on success. On failure `out` is
// left unchanged and `error` holds "YAML line L:C: message".
//
// The parser never throws and never calls nlohmann accessors that can abort,
// so it is safe in the TU that builds without C++ exception handling. The
// result feeds the unchanged JSON pipeline (compileDocument, patchDocument,
// expandPrefab).
//
// Limits: input <= 1 MiB, nesting depth <= 32, <= 2,000,000 nodes.
bool parseYamlSubset(std::string_view text, nlohmann::json& out, std::string& error);

} // namespace Blueprint
