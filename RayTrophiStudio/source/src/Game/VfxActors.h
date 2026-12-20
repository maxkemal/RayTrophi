#pragma once

#include "json.hpp"
#include <string>

namespace Game::VfxActors {
using Json = nlohmann::json;
const Json& catalog();
const Json& document();
float extent(const Json& actor);
const std::string& selection();
bool select(const std::string& id, std::string& error);
bool apply(const Json& document, std::string& error);
bool refresh(const Json& presets, std::string& error);
void reset();
void save(Json& fragment);
void load(const Json& design, std::string& error);
bool command(const std::string& operation, const Json& config, std::string& error);
} // namespace Game::VfxActors
