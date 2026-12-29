#pragma once
#include "json.hpp"
#include <string>

struct UIContext;

namespace CharacterStudio {
inline constexpr int tab = 19;
void requestOpen();
void request(const std::string& species);
bool takeRequest();
void drawRail(UIContext& ctx);
void drawDocks(UIContext& ctx, unsigned right, unsigned bottom);
bool setStage(const std::string& stage, const std::string& step);
nlohmann::json panelStateJson();
}
