#pragma once

#include "json.hpp"
#include <string>

union SDL_Event;

namespace Game {

nlohmann::json authoredInputMap();
bool validateInputMap(const nlohmann::json &document, nlohmann::json &normalized,
                      std::string &error);
bool setAuthoredInputMap(const nlohmann::json &document, std::string &error);
nlohmann::json inputMapStatus();

void initInputMapControllers();
void shutdownInputMapControllers();
void updateInputMapControllers(const SDL_Event &event);
void releaseInputMapActions();
void setInputMapClock(double game_time);
bool enqueueMappedKeyTap(const std::string &key, std::string &error);
bool isMappedKeyTap(const SDL_Event &event);
// Returns true for claimed touches so the camera/controller need not reuse them.
bool routeMappedInput(const SDL_Event &event, bool blocked);

} // namespace Game
