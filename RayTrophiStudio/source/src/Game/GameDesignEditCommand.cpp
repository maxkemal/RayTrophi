#include "Game/GameDesignEditCommand.h"

#include "Game/GameDesign.h"
#include "Game/GameRuntime.h"
#include "SceneHistory.h"
#include "globals.h"

namespace Game {

using json = nlohmann::json;

GameDesignEditCommand::GameDesignEditCommand(std::string label, json before, json after,
                                             ApplyFn apply)
    : label_(std::move(label)), before_(std::move(before)), after_(std::move(after)),
      apply_(std::move(apply)) {}

void GameDesignEditCommand::run(const json &state, const char *direction) {
    std::string error;
    bool ok = false;
    try {
        ok = apply_ && apply_(state, error);
    } catch (const std::exception &ex) {
        error = ex.what();
    }
    if (!ok) {
        SCENE_LOG_WARN("[GameDesign] " + std::string(direction) + " of '" + label_ +
                       "' failed: " + error);
    }
}

void GameDesignEditCommand::execute(UIContext &) { run(after_, "redo"); }
void GameDesignEditCommand::undo(UIContext &) { run(before_, "undo"); }

void recordDesignEdit(SceneHistory *history, std::string label, json before, json after,
                      GameDesignEditCommand::ApplyFn apply) {
    if (!history || before == after) {
        return;
    }
    history->record(std::make_unique<GameDesignEditCommand>(
        std::move(label), std::move(before), std::move(after), std::move(apply)));
}

namespace {
// Empty authored documents are written back as null: the setAuthored* writers
// treat null as "clear", which is the only way to remove entries.
json orNullIfEmpty(const json &doc) {
    return doc.is_null() || doc.empty() ? json(nullptr) : doc;
}
} // namespace

void recordHudEdit(SceneHistory *history, const std::string &label, const json &before,
                   const json &after) {
    recordDesignEdit(history, label, before, after,
                     [](const json &state, std::string &error) {
                         return setAuthoredHud(orNullIfEmpty(state), error);
                     });
}

void recordRulesV2Edit(SceneHistory *history, const std::string &label, const json &before,
                       const json &after) {
    recordDesignEdit(history, label, before, after,
                     [](const json &state, std::string &error) {
                         return setAuthoredRulesV2(orNullIfEmpty(state), error);
                     });
}

void recordComponentsEdit(SceneHistory *history, const std::string &label, const json &before,
                          const json &after) {
    recordDesignEdit(history, label, before, after,
                     [](const json &state, std::string &error) {
                         if (playtestActive()) {
                             error = "stop Playtest before undoing component edits";
                             return false;
                         }
                         return setAuthoredComponents(orNullIfEmpty(state), error);
                     });
}

void recordVariablesEdit(SceneHistory *history, const std::string &label, const json &before,
                         const json &after) {
    recordDesignEdit(history, label, before, after,
                     [](const json &state, std::string &error) {
                         return setAuthoredVariables(orNullIfEmpty(state), error);
                     });
}

} // namespace Game
