#pragma once

#include "Game/GameBlackboard.h"

#include <string>

namespace AppRuntime::FireMode {

inline bool validVariable(const std::string& name) {
    return name.empty() || Game::Blackboard::isValidName(name);
}

inline bool automatic(bool fallback, const std::string& name) {
    if (name.empty()) {
        return fallback;
    }
    const auto value = Game::blackboard().get("scene", name);
    if (value) {
        if (const auto selected = std::get_if<bool>(&*value)) {
            return *selected;
        }
    }
    return fallback;
}

} // namespace AppRuntime::FireMode
