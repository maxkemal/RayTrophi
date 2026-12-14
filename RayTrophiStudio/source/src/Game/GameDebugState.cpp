#include "Game/GameDebugState.h"

#include "Game/GameBlackboard.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace Game {
namespace {

constexpr std::array<const char *, 6> kLayerNames = {"hazards",     "interactions", "npcs",
                                                     "checkpoints", "triggers",     "nav"};
constexpr std::size_t kMaxWatch = 64;

struct DebugState {
    std::mutex mutex;
    bool enabled = false;
    std::array<bool, kLayerNames.size()> layers{true, true, true, true, false, false};
    std::vector<std::string> watch;
};

DebugState &state() {
    static DebugState value;
    return value;
}

int layerIndex(const std::string &name) {
    for (std::size_t i = 0; i < kLayerNames.size(); ++i) {
        if (name == kLayerNames[i]) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// "scope:name" with a valid Blackboard scope and name.
bool validWatchEntry(const std::string &entry) {
    const auto colon = entry.find(':');
    if (colon == std::string::npos) {
        return false;
    }
    return Blackboard::isValidScope(entry.substr(0, colon)) &&
           Blackboard::isValidName(entry.substr(colon + 1));
}

} // namespace

bool debugOverlayEnabled() {
    std::lock_guard<std::mutex> lock(state().mutex);
    return state().enabled;
}

bool debugLayerEnabled(const char *layer) {
    const int index = layerIndex(layer ? layer : "");
    if (index < 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state().mutex);
    return state().layers[static_cast<std::size_t>(index)];
}

std::vector<std::string> debugWatchList() {
    std::lock_guard<std::mutex> lock(state().mutex);
    return state().watch;
}

nlohmann::json debugStateStatus() {
    std::lock_guard<std::mutex> lock(state().mutex);
    nlohmann::json layers = nlohmann::json::object();
    for (std::size_t i = 0; i < kLayerNames.size(); ++i) {
        layers[kLayerNames[i]] = state().layers[i];
    }
    return {{"enabled", state().enabled}, {"layers", std::move(layers)}, {"watch", state().watch}};
}

bool debugStateApply(const nlohmann::json &config, std::string &error) {
    bool enabled;
    std::array<bool, kLayerNames.size()> layers;
    std::vector<std::string> watch;
    {
        std::lock_guard<std::mutex> lock(state().mutex);
        enabled = state().enabled;
        layers = state().layers;
        watch = state().watch;
    }
    if (const auto it = config.find("enabled"); it != config.end()) {
        if (!it->is_boolean()) {
            error = "game.debug_overlay enabled must be a boolean";
            return false;
        }
        enabled = it->get<bool>();
    }
    if (const auto it = config.find("layers"); it != config.end()) {
        if (it->is_array()) {
            layers.fill(false);
            for (const auto &entry : *it) {
                const int index = entry.is_string() ? layerIndex(entry.get<std::string>()) : -1;
                if (index < 0) {
                    error = "game.debug_overlay unknown layer (hazards, interactions, npcs, "
                            "checkpoints, triggers, nav)";
                    return false;
                }
                layers[static_cast<std::size_t>(index)] = true;
            }
        } else if (it->is_object()) {
            for (auto entry = it->begin(); entry != it->end(); ++entry) {
                const int index = layerIndex(entry.key());
                if (index < 0 || !entry.value().is_boolean()) {
                    error = "game.debug_overlay layers entries must be known layer: boolean";
                    return false;
                }
                layers[static_cast<std::size_t>(index)] = entry.value().get<bool>();
            }
        } else {
            error = "game.debug_overlay layers must be an array of names or an object of booleans";
            return false;
        }
    }
    if (const auto it = config.find("watch"); it != config.end()) {
        if (!it->is_array() || it->size() > kMaxWatch) {
            error = "game.debug_overlay watch must be an array of up to 64 scope:name strings";
            return false;
        }
        watch.clear();
        for (const auto &entry : *it) {
            if (!entry.is_string() || !validWatchEntry(entry.get<std::string>())) {
                error = "game.debug_overlay watch entries must be scope:name";
                return false;
            }
            const std::string text = entry.get<std::string>();
            if (std::find(watch.begin(), watch.end(), text) == watch.end()) {
                watch.push_back(text);
            }
        }
    }
    std::lock_guard<std::mutex> lock(state().mutex);
    state().enabled = enabled;
    state().layers = layers;
    state().watch = std::move(watch);
    return true;
}

} // namespace Game
