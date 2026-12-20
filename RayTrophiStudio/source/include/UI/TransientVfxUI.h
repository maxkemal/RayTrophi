#pragma once
#include <string>
#include <vector>

namespace TransientVfxUI {

bool draw(std::string& text, bool focusCurves = false, const std::string& actorId = {});
bool add(std::vector<std::string>& actions);

} // namespace TransientVfxUI
