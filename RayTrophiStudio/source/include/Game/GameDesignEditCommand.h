#pragma once

#include "SceneCommand.h"
#include "json.hpp"

#include <functional>
#include <string>

class SceneHistory;

namespace Game {

// Undo/redo entry for an AUTHORED game-design edit (HUD, Rules v2, components,
// variables). The edit has already been applied when the entry is recorded
// (see recordDesignEdit), so history->record() is used instead of
// executeAndRecord(); execute() only runs on redo. Both directions write the
// WHOLE authored document through `apply`, which makes them idempotent: running
// execute() on an already-applied state is a no-op rewrite, not a double edit.
class GameDesignEditCommand final : public SceneCommand {
public:
    using ApplyFn = std::function<bool(const nlohmann::json &, std::string &)>;

    GameDesignEditCommand(std::string label, nlohmann::json before, nlohmann::json after,
                          ApplyFn apply);

    void execute(UIContext &ctx) override;
    void undo(UIContext &ctx) override;
    Type getType() const override { return Type::Generic; }
    std::string getDescription() const override { return label_; }

private:
    void run(const nlohmann::json &state, const char *direction);

    std::string label_;
    nlohmann::json before_;
    nlohmann::json after_;
    ApplyFn apply_;
};

// Record an already-applied authored edit. No-op when history is null (Player)
// or when before == after. Runtime-only changes (blackboard var.set, toasts,
// component ticks) must never be passed here -- only authored documents.
void recordDesignEdit(SceneHistory *history, std::string label, nlohmann::json before,
                      nlohmann::json after, GameDesignEditCommand::ApplyFn apply);

// Per-document wrappers: they bind the matching setAuthored* writer.
void recordHudEdit(SceneHistory *history, const std::string &label,
                   const nlohmann::json &before, const nlohmann::json &after);
void recordRulesV2Edit(SceneHistory *history, const std::string &label,
                       const nlohmann::json &before, const nlohmann::json &after);
void recordComponentsEdit(SceneHistory *history, const std::string &label,
                          const nlohmann::json &before, const nlohmann::json &after);
void recordVariablesEdit(SceneHistory *history, const std::string &label,
                         const nlohmann::json &before, const nlohmann::json &after);

} // namespace Game
