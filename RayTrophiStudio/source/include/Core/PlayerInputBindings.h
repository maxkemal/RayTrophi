#pragma once

#include "json.hpp"

#include <SDL.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace AppRuntime {

enum class PlayerInputAction { Forward, Back, Left, Right, Sprint, Interact, Jump, Crouch, Count };

inline constexpr std::array<const char*, static_cast<size_t>(PlayerInputAction::Count)>
    playerInputActionNames{"forward", "back", "left", "right", "sprint", "interact", "jump",
                           "crouch"};

struct PlayerInputBindings {
    std::array<std::vector<SDL_Scancode>, playerInputActionNames.size()> keys{{
        {SDL_SCANCODE_W},
        {SDL_SCANCODE_S},
        {SDL_SCANCODE_A},
        {SDL_SCANCODE_D},
        {SDL_SCANCODE_LSHIFT, SDL_SCANCODE_RSHIFT},
        {SDL_SCANCODE_E},
        {SDL_SCANCODE_SPACE},
        {SDL_SCANCODE_C},
    }};
    Uint8 interact_mouse_button = SDL_BUTTON_LEFT;
    Uint8 look_mouse_button = SDL_BUTTON_RIGHT;
};

inline constexpr std::array<const char*, 4> playerInteractionMouseNames{
    "none", "left", "middle", "right"};
static_assert(SDL_BUTTON_LEFT == 1 && SDL_BUTTON_MIDDLE == 2 && SDL_BUTTON_RIGHT == 3);

inline bool isPlayerInputScancode(SDL_Scancode code) {
    if (code <= SDL_SCANCODE_UNKNOWN || code >= SDL_NUM_SCANCODES ||
        (code >= SDL_SCANCODE_F1 && code <= SDL_SCANCODE_F12)) {
        return false;
    }
    switch (code) {
    case SDL_SCANCODE_ESCAPE:
    case SDL_SCANCODE_LCTRL:
    case SDL_SCANCODE_RCTRL:
    case SDL_SCANCODE_LALT:
    case SDL_SCANCODE_RALT:
    case SDL_SCANCODE_LGUI:
    case SDL_SCANCODE_RGUI:
        return false;
    default:
        return SDL_GetScancodeName(code)[0] != '\0';
    }
}

inline PlayerInputBindings parsePlayerInputBindings(const nlohmann::json& value) {
    if (!value.is_object()) {
        throw std::invalid_argument("input_bindings must be an object");
    }
    PlayerInputBindings bindings;
    std::array<bool, playerInputActionNames.size()> explicit_action{};
    for (auto field = value.begin(); field != value.end(); ++field) {
        const auto& name = field.key();
        if (name == "interact_mouse" || name == "look_mouse") {
            if (!field->is_string()) {
                throw std::invalid_argument(name + " must be left, right, middle or none");
            }
            const auto& button = field->get_ref<const std::string&>();
            const auto found = std::find(playerInteractionMouseNames.begin(),
                                         playerInteractionMouseNames.end(), button);
            if (found == playerInteractionMouseNames.end()) {
                throw std::invalid_argument(name + " must be left, right, middle or none");
            }
            auto& button_binding = name == "interact_mouse"
                ? bindings.interact_mouse_button : bindings.look_mouse_button;
            button_binding = static_cast<Uint8>(found - playerInteractionMouseNames.begin());
            continue;
        }
        const auto found = std::find(playerInputActionNames.begin(),
                                     playerInputActionNames.end(), name);
        if (found == playerInputActionNames.end()) {
            throw std::invalid_argument("unknown player input action: " + name);
        }
        if (!field->is_array() || field->size() > SDL_NUM_SCANCODES) {
            throw std::invalid_argument("player input action requires an array of key names: " +
                                        name);
        }
        explicit_action[found - playerInputActionNames.begin()] = true;
        auto& keys = bindings.keys[found - playerInputActionNames.begin()];
        keys.clear();
        for (const auto& entry : *field) {
            if (!entry.is_string()) {
                throw std::invalid_argument("expected a physical key name for: " + name);
            }
            const auto& key = entry.get_ref<const std::string&>();
            if (key.empty() || key.find('\0') != std::string::npos) {
                throw std::invalid_argument("invalid physical key name for: " + name);
            }
            const auto code = SDL_GetScancodeFromName(key.c_str());
            if (code == SDL_SCANCODE_UNKNOWN) {
                throw std::invalid_argument("unknown physical key for " + name + ": " + key);
            }
            if (!isPlayerInputScancode(code)) {
                throw std::invalid_argument("reserved or unsupported physical key for " +
                                            name + ": " + key);
            }
            keys.push_back(code);
        }
    }
    if (bindings.interact_mouse_button != 0 &&
        bindings.interact_mouse_button == bindings.look_mouse_button) {
        throw std::invalid_argument("interact_mouse and look_mouse cannot share a mouse button");
    }

    // A profile saved before an action existed (jump/crouch, 2026-12-08) keeps its
    // explicit keys; the new action's default yields any key the profile already uses.
    std::array<bool, SDL_NUM_SCANCODES> explicit_used{};
    for (size_t i = 0; i < bindings.keys.size(); ++i) {
        if (explicit_action[i]) {
            for (const auto code : bindings.keys[i]) {
                explicit_used[code] = true;
            }
        }
    }
    for (size_t i = 0; i < bindings.keys.size(); ++i) {
        if (!explicit_action[i]) {
            auto& keys = bindings.keys[i];
            keys.erase(std::remove_if(keys.begin(), keys.end(),
                                      [&](SDL_Scancode code) { return explicit_used[code]; }),
                       keys.end());
        }
    }

    std::array<bool, SDL_NUM_SCANCODES> used{};
    for (const auto& keys : bindings.keys) {
        for (const auto code : keys) {
            if (used[code]) {
                throw std::invalid_argument(
                    std::string("physical key bound more than once: ") + SDL_GetScancodeName(code));
            }
            used[code] = true;
        }
    }
    return bindings;
}

inline nlohmann::json playerInputBindingsJson(const PlayerInputBindings& bindings) {
    nlohmann::json value = nlohmann::json::object();
    for (size_t i = 0; i < bindings.keys.size(); ++i) {
        auto keys = nlohmann::json::array();
        for (const auto code : bindings.keys[i]) {
            keys.push_back(SDL_GetScancodeName(code));
        }
        value[playerInputActionNames[i]] = std::move(keys);
    }
    value["interact_mouse"] = playerInteractionMouseNames.at(bindings.interact_mouse_button);
    value["look_mouse"] = playerInteractionMouseNames.at(bindings.look_mouse_button);
    return value;
}

} // namespace AppRuntime
