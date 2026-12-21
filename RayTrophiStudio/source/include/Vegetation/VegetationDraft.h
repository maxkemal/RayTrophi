#pragma once

#include "json.hpp"
#include <cstdint>
#include <deque>
#include <string>
#include <utility>

namespace Vegetation {

// Main-thread scratch recipe. Scene identity and its revision never travel with a snapshot.
class Draft {
    using Json = nlohmann::json;
    struct Snapshot {
        std::string species;
        Json parameters;
    };
    std::deque<Snapshot> past;
    std::deque<Snapshot> future;
    Json values = Json::object();
    std::string gesture;

public:
    std::string species;
    uint64_t revision = 0;
    bool busy = false;
    bool focused = false;
    bool meshView = false;

    void setMeshView(bool enabled) {
        if (meshView != enabled) {
            meshView = enabled;
            finishGesture();
            ++revision;
        }
    }

    void setFocused(bool enabled) {
        if (focused != enabled) {
            focused = enabled;
            finishGesture();
            ++revision;
        }
    }

    const Json& parameters() const { return values; }
    size_t undoCount() const { return past.size(); }
    size_t redoCount() const { return future.size(); }

    void begin(const std::string& name, Json overrides) {
        species = name;
        values = std::move(overrides);
        past.clear();
        future.clear();
        gesture.clear();
        ++revision;
    }

    void finishGesture() {
        gesture.clear();
    }

    void replace(Json next, const std::string& field = {}) {
        replaceRecipe(species, std::move(next), field);
    }

    void replaceRecipe(std::string name, Json next, const std::string& field = {}) {
        if (species == name && values == next) {
            return;
        }
        if (species != name || field.empty() || field != gesture) {
            past.push_back({species, std::move(values)});
            if (past.size() > 60) {
                past.pop_front();
            }
        }
        gesture = field;
        species = std::move(name);
        values = std::move(next);
        future.clear();
        ++revision;
        if (!past.empty() && past.back().species == species && past.back().parameters == values) {
            past.pop_back();
            gesture.clear();
        }
    }

    bool step(bool redo) {
        auto& from = redo ? future : past;
        auto& to = redo ? past : future;
        if (from.empty()) {
            return false;
        }
        to.push_back({species, std::move(values)});
        species = std::move(from.back().species);
        values = std::move(from.back().parameters);
        from.pop_back();
        gesture.clear();
        ++revision;
        return true;
    }
};

Draft& editorDraft();

} // namespace Vegetation
