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
bool isInputActionActive(const std::string &action);
bool hasInputActionBinding(const std::string &action);
bool isScancodeDown(const char *sdlKeyName);
void setInputMapClock(double game_time);
bool enqueueMappedKeyTap(const std::string &key, std::string &error);
bool isMappedKeyTap(const SDL_Event &event);
// Returns true for claimed touches so the camera/controller need not reuse them.
bool routeMappedInput(const SDL_Event &event, bool blocked);

// Raw state of the first open game controller, for engine controllers that read sticks
// directly (character move/look). Axes are -1..1, SDL orientation (+y = down); no deadzone.
struct GamepadSnapshot {
    bool connected = false;
    float left_x = 0.0f, left_y = 0.0f, right_x = 0.0f, right_y = 0.0f;
    bool a = false, b = false, x = false, left_stick = false;
    float left_trigger = 0.0f, right_trigger = 0.0f;   // 0..1
};
GamepadSnapshot primaryGamepad();

} // namespace Game
