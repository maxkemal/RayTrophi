#pragma once
#include "json.hpp"
#include <string>

namespace CharacterStudio {
inline constexpr int tab = 19;
void requestOpen();
void request(const std::string& species);
bool takeRequest();
void drawRail();
void drawDocks(unsigned right, unsigned bottom);
nlohmann::json panelStateJson();
}
