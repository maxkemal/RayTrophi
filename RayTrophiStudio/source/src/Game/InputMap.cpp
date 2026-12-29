#include "Game/InputMap.h"

#include "Core/PlayerInputBindings.h"
#include "Game/GameEvents.h"
#include <SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

namespace Game {
namespace {

using json = nlohmann::json;
enum class Device { Keyboard, Gamepad, Axis, Touch };

struct Binding {
    Device device = Device::Keyboard;
    int control = 0;
    int direction = 1;
    float threshold = 0.5f;
    std::array<float, 4> rect{};
    std::string action;
};

// Device, controller/touch device, key/button/finger, axis direction.
using Source = std::tuple<Device, Sint64, Sint64, int>;
json authored;
json last_mapped_key_down;
std::vector<Binding> bindings;
std::map<Source, std::string> held;
std::map<std::string, unsigned> active;
std::set<Source> blocked_axes;
std::map<SDL_JoystickID, SDL_GameController *> controllers;
double last_game_time = 0.0;
Uint32 mapped_tap_event = 0;
std::mutex input_mutex;

bool actionIdValid(const std::string &id) {
    if (id.empty() || id.size() > 64 || id.front() < 'a' || id.front() > 'z') {
        return false;
    }
    for (char ch : id) {
        if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
              ch == '_' || ch == '.' || ch == '-')) {
            return false;
        }
    }
    return true;
}

bool readControl(const json &input, const char *key, std::string &control) {
    if (!input.contains(key) || !input[key].is_string()) {
        return false;
    }
    control = input[key].get<std::string>();
    return !control.empty() && control.size() <= 64 && control.find('\0') == std::string::npos;
}

bool parseBinding(const json &input, Binding &binding, json &normalized) {
    std::string type;
    std::string control;
    if (!input.is_object() || !readControl(input, "device", type)) {
        return false;
    }
    normalized = {{"device", type}};
    if (type == "keyboard" && input.size() == 2 && readControl(input, "key", control)) {
        const auto key = SDL_GetScancodeFromName(control.c_str());
        if (!AppRuntime::isPlayerInputScancode(key)) {
            return false;
        }
        binding.device = Device::Keyboard;
        binding.control = key;
        normalized["key"] = SDL_GetScancodeName(key);
        return true;
    }
    if (type == "gamepad" && input.size() == 2 && readControl(input, "button", control)) {
        const auto button = SDL_GameControllerGetButtonFromString(control.c_str());
        if (button == SDL_CONTROLLER_BUTTON_INVALID) {
            return false;
        }
        binding.device = Device::Gamepad;
        binding.control = button;
        normalized["button"] = SDL_GameControllerGetStringForButton(button);
        return true;
    }
    if (type == "gamepad_axis" && input.size() == 4 && readControl(input, "axis", control) &&
        input.contains("direction") && input["direction"].is_number() &&
        input.contains("threshold") && input["threshold"].is_number()) {
        const auto axis = SDL_GameControllerGetAxisFromString(control.c_str());
        const auto direction = input["direction"].get<double>();
        const auto threshold = input["threshold"].get<double>();
        if (axis == SDL_CONTROLLER_AXIS_INVALID || (direction != -1 && direction != 1) ||
            (direction == -1 && axis >= SDL_CONTROLLER_AXIS_TRIGGERLEFT) ||
            !std::isfinite(threshold) || threshold < 0.15 || threshold > 0.95) {
            return false;
        }
        binding.device = Device::Axis;
        binding.control = axis;
        binding.direction = static_cast<int>(direction);
        binding.threshold = static_cast<float>(threshold);
        normalized["axis"] = SDL_GameControllerGetStringForAxis(axis);
        normalized["direction"] = binding.direction;
        normalized["threshold"] = threshold;
        return true;
    }
    if (type != "touch" || input.size() != 2 || !input.contains("rect") ||
        !input["rect"].is_array() || input["rect"].size() != 4) {
        return false;
    }
    for (size_t index = 0; index < 4; ++index) {
        const auto &value = input["rect"][index];
        if (!value.is_number()) {
            return false;
        }
        const double number = value.get<double>();
        if (!std::isfinite(number) || number < 0.0 || number > 1.0) {
            return false;
        }
        binding.rect[index] = static_cast<float>(number);
    }
    const auto [x, y, w, h] = binding.rect;
    if (w <= 0 || h <= 0 || x + w > 1.f || y + h > 1.f) {
        return false;
    }
    binding.device = Device::Touch;
    normalized["rect"] = input["rect"];
    return true;
}

bool conflicts(const Binding &a, const Binding &b) {
    if (a.device != b.device) {
        return false;
    }
    if (a.device != Device::Touch) {
        return a.control == b.control && a.direction == b.direction;
    }
    const auto [ax, ay, aw, ah] = a.rect;
    const auto [bx, by, bw, bh] = b.rect;
    return ax < bx + bw && bx < ax + aw && ay < by + bh && by < ay + ah;
}

bool parseMap(const json &document, json &normalized, std::vector<Binding> &parsed,
              std::string &error) {
    if (!document.is_array() || document.size() > 64) {
        error = "Input Map requires an actions array with at most 64 actions";
        return false;
    }
    std::set<std::string> ids;
    normalized = json::array();
    for (const auto &action : document) {
        std::string id;
        if (!action.is_object() || action.size() != 2 || !readControl(action, "id", id) ||
            !actionIdValid(id) || !ids.insert(id).second) {
            error = "Each action needs a unique id starting with a lowercase letter";
            return false;
        }
        if (!action.contains("bindings") || !action["bindings"].is_array() ||
            action["bindings"].size() > 8) {
            error = id + ": expected an array with up to 8 bindings";
            return false;
        }
        json output_bindings = json::array();
        for (const auto &input : action["bindings"]) {
            Binding binding;
            binding.action = id;
            json output;
            if (!parseBinding(input, binding, output)) {
                error = id + " binding " + std::to_string(output_bindings.size() + 1) +
                        ": invalid control, axis threshold or touch rectangle";
                return false;
            }
            for (const auto &other : parsed) {
                if (conflicts(binding, other)) {
                    error = id + ": binding conflicts with " + other.action;
                    return false;
                }
            }
            parsed.push_back(std::move(binding));
            output_bindings.push_back(std::move(output));
        }
        normalized.push_back({{"id", id}, {"bindings", std::move(output_bindings)}});
    }
    return true;
}

void emit(const std::string &action, bool down) {
    Event event;
    event.type = down ? "input.pressed" : "input.released";
    event.target = action;
    event.value = down ? 1.f : 0.f;
    event.time_s = last_game_time;
    postEvent(std::move(event));
}

void press(const Source &source, const Binding &binding) {
    if (held.emplace(source, binding.action).second && active[binding.action]++ == 0) {
        emit(binding.action, true);
    }
}

bool release(const Source &source) {
    const auto found = held.find(source);
    if (found == held.end()) {
        return false;
    }
    const auto count = active.find(found->second);
    if (--count->second == 0) {
        emit(count->first, false);
        active.erase(count);
    }
    held.erase(found);
    return true;
}

void openController(int index) {
    if (!SDL_IsGameController(index)) {
        return;
    }
    const auto id = SDL_JoystickGetDeviceInstanceID(index);
    if (id < 0 || controllers.contains(id)) {
        return;
    }
    if (auto *controller = SDL_GameControllerOpen(index)) {
        controllers.emplace(id, controller);
    }
}

void releaseAll() {
    for (const auto &[action, count] : active) {
        emit(action, false);
    }
    for (const auto &[source, action] : held) {
        if (std::get<0>(source) == Device::Axis) {
            blocked_axes.insert(source);
        }
    }
    active.clear();
    held.clear();
}

} // namespace

json authoredInputMap() {
    const std::lock_guard lock(input_mutex);
    return authored;
}

bool validateInputMap(const json &document, json &normalized, std::string &error) {
    std::vector<Binding> parsed;
    return parseMap(document, normalized, parsed, error);
}

bool setAuthoredInputMap(const json &document, std::string &error) {
    std::vector<Binding> parsed;
    json normalized;
    if (!document.is_null() && !parseMap(document, normalized, parsed, error)) {
        return false;
    }
    const std::lock_guard lock(input_mutex);
    authored = std::move(normalized);
    bindings = std::move(parsed);
    last_mapped_key_down = nullptr;
    held.clear();
    active.clear();
    blocked_axes.clear();
    return true;
}

json inputMapStatus() {
    const std::lock_guard lock(input_mutex);
    json actions = json::array();
    for (const auto &[id, count] : active) {
        actions.push_back(id);
    }
    return {{"actions", authored.is_null() ? json::array() : authored},
            {"active", std::move(actions)}, {"gamepads", controllers.size()},
            {"last_mapped_key_down", last_mapped_key_down}};
}

void initInputMapControllers() {
    const std::lock_guard lock(input_mutex);
#ifdef RT_PLAYER
    const auto event_type = SDL_RegisterEvents(1);
    if (event_type != static_cast<Uint32>(-1)) {
        mapped_tap_event = event_type;
    }
#endif
    if (SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER) == 0) {
        for (int index = 0; index < SDL_NumJoysticks(); ++index) {
            openController(index);
        }
    }
}

void shutdownInputMapControllers() {
    const std::lock_guard lock(input_mutex);
    for (const auto &[id, controller] : controllers) {
        SDL_GameControllerClose(controller);
    }
    controllers.clear();
}

void updateInputMapControllers(const SDL_Event &event) {
    if (event.type != SDL_CONTROLLERDEVICEADDED &&
        event.type != SDL_CONTROLLERDEVICEREMOVED) {
        return;
    }
    const std::lock_guard lock(input_mutex);
    if (event.type == SDL_CONTROLLERDEVICEADDED) {
        openController(event.cdevice.which);
    } else if (event.type == SDL_CONTROLLERDEVICEREMOVED) {
        const auto id = event.cdevice.which;
        for (auto it = held.begin(); it != held.end();) {
            const auto key = it++->first;
            const auto [device, instance, control, direction] = key;
            if ((device == Device::Gamepad || device == Device::Axis) && instance == id) {
                release(key);
            }
        }
        std::erase_if(blocked_axes, [id](const Source &source) {
            return std::get<1>(source) == id;
        });
        if (const auto found = controllers.find(id); found != controllers.end()) {
            SDL_GameControllerClose(found->second);
            controllers.erase(found);
        }
    }
}

void releaseInputMapActions() {
    const std::lock_guard lock(input_mutex);
    releaseAll();
}

bool isInputActionActive(const std::string &action) {
    const std::lock_guard lock(input_mutex);
    const auto it = active.find(action);
    return it != active.end() && it->second > 0;
}

bool hasInputActionBinding(const std::string &action) {
    const std::lock_guard lock(input_mutex);
    for (const auto &binding : bindings) {
        if (binding.action == action) {
            return true;
        }
    }
    return false;
}

bool isScancodeDown(const char *sdlKeyName) {
    if (!sdlKeyName || sdlKeyName[0] == '\0') {
        return false;
    }
    if (SDL_IsTextInputActive()) {
        return false;
    }
    const SDL_Scancode code = SDL_GetScancodeFromName(sdlKeyName);
    if (code == SDL_SCANCODE_UNKNOWN) {
        return false;
    }
    int count = 0;
    const Uint8 *state = SDL_GetKeyboardState(&count);
    return state && static_cast<int>(code) < count && state[code] != 0;
}

void setInputMapClock(double game_time) {
    const std::lock_guard lock(input_mutex);
    last_game_time = game_time;
}

bool isMappedKeyTap(const SDL_Event &event) {
    return mapped_tap_event != 0 && event.type == mapped_tap_event;
}

bool enqueueMappedKeyTap(const std::string &key, std::string &error) {
    const std::lock_guard lock(input_mutex);
    if (key.empty() || key.size() > 64 || key.find('\0') != std::string::npos) {
        error = "expected a physical SDL key name";
        return false;
    }
    const auto code = SDL_GetScancodeFromName(key.c_str());
    const auto bound = std::find_if(bindings.begin(), bindings.end(),
        [code](const Binding &binding) {
            return binding.device == Device::Keyboard && binding.control == code;
        });
    if (bound == bindings.end()) {
        error = "key is not bound in the current Input Map: " + key;
        return false;
    }
    if (mapped_tap_event == 0) {
        error = "Player input event queue is unavailable";
        return false;
    }
    SDL_Event event{};
    event.type = mapped_tap_event;
    event.user.code = code;
    if (SDL_PushEvent(&event) != 1) {
        error = "could not enqueue mapped key tap";
        return false;
    }
    return true;
}

bool routeMappedInput(const SDL_Event &event, bool blocked) {
    const std::lock_guard lock(input_mutex);
    if ((event.type == SDL_WINDOWEVENT && event.window.event == SDL_WINDOWEVENT_FOCUS_LOST) ||
        event.type == SDL_APP_WILLENTERBACKGROUND) {
        releaseAll();
        return false;
    }
    if (bindings.empty()) {
        return false;
    }
    if (event.type == SDL_CONTROLLERAXISMOTION) {
        for (const auto &binding : bindings) {
            if (binding.device != Device::Axis || binding.control != event.caxis.axis) {
                continue;
            }
            const Source source{Device::Axis, event.caxis.which, event.caxis.axis, binding.direction};
            const float value = binding.direction * event.caxis.value / 32768.f;
            if (value < binding.threshold - 0.08f) {
                blocked_axes.erase(source);
                release(source);
            } else if (value >= binding.threshold) {
                if (blocked) {
                    blocked_axes.insert(source);
                    release(source);
                } else if (!blocked_axes.contains(source)) {
                    press(source, binding);
                }
            }
        }
        return false;
    }
    if (event.type == SDL_FINGERDOWN || event.type == SDL_FINGERUP ||
        event.type == SDL_FINGERMOTION) {
        const Source source{Device::Touch, event.tfinger.touchId, event.tfinger.fingerId, 0};
        if (event.type == SDL_FINGERUP) {
            return release(source);
        }
        if (event.type == SDL_FINGERMOTION) {
            return held.contains(source);
        }
        if (!blocked) {
            for (const auto &binding : bindings) {
                const auto [x, y, w, h] = binding.rect;
                if (binding.device == Device::Touch && event.tfinger.x >= x &&
                    event.tfinger.x < x + w && event.tfinger.y >= y && event.tfinger.y < y + h) {
                    press(source, binding);
                    return true;
                }
            }
        }
        return false;
    }
    const bool tap = isMappedKeyTap(event);
    const bool keyboard = tap || event.type == SDL_KEYDOWN || event.type == SDL_KEYUP;
    const bool gamepad = event.type == SDL_CONTROLLERBUTTONDOWN ||
                         event.type == SDL_CONTROLLERBUTTONUP;
    if (!keyboard && !gamepad) {
        return false;
    }
    const Device device = keyboard ? Device::Keyboard : Device::Gamepad;
    const int control = tap ? event.user.code :
        keyboard ? static_cast<int>(event.key.keysym.scancode) : event.cbutton.button;
    const Source source{device, gamepad ? event.cbutton.which : tap ? -1 : 0, control, 1};
    if (event.type == SDL_KEYUP || event.type == SDL_CONTROLLERBUTTONUP) {
        release(source);
    } else if (tap || !keyboard || !event.key.repeat) {
        for (const auto &binding : bindings) {
            if (binding.device == device && binding.control == control) {
                if (keyboard) {
                    last_mapped_key_down = {
                        {"key", SDL_GetScancodeName(static_cast<SDL_Scancode>(control))},
                        {"action", binding.action}, {"blocked", blocked}, {"synthetic", tap}};
                }
                if (!blocked) {
                    press(source, binding);
                    if (tap) {
                        release(source);
                    }
                }
                break;
            }
        }
    }
    return tap;
}

GamepadSnapshot primaryGamepad() {
    const std::lock_guard lock(input_mutex);
    GamepadSnapshot out;
    if (controllers.empty()) {
        return out;
    }
    SDL_GameController *pad = controllers.begin()->second;
    if (!pad || !SDL_GameControllerGetAttached(pad)) {
        return out;
    }
    const auto axis = [pad](SDL_GameControllerAxis which) {
        return std::clamp(static_cast<float>(SDL_GameControllerGetAxis(pad, which)) / 32767.0f,
                          -1.0f, 1.0f);
    };
    out.connected = true;
    out.left_x = axis(SDL_CONTROLLER_AXIS_LEFTX);
    out.left_y = axis(SDL_CONTROLLER_AXIS_LEFTY);
    out.right_x = axis(SDL_CONTROLLER_AXIS_RIGHTX);
    out.right_y = axis(SDL_CONTROLLER_AXIS_RIGHTY);
    out.a = SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_A) != 0;
    out.b = SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_B) != 0;
    out.x = SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_X) != 0;
    out.left_stick = SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_LEFTSTICK) != 0;
    out.left_trigger = std::clamp(axis(SDL_CONTROLLER_AXIS_TRIGGERLEFT), 0.0f, 1.0f);
    out.right_trigger = std::clamp(axis(SDL_CONTROLLER_AXIS_TRIGGERRIGHT), 0.0f, 1.0f);
    return out;
}

} // namespace Game
