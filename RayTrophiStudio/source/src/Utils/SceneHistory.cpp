#include "SceneHistory.h"
#include "globals.h"  // For SCENE_LOG_INFO
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <random>
#include <stdexcept>

namespace {

std::string nextTransactionId() {
    static const std::string session = [] {
        std::random_device random;
        return std::to_string(random()) + "-" + std::to_string(random()) + "-";
    }();
    static std::atomic<std::uint64_t> next{1};
    return session + std::to_string(next.fetch_add(1, std::memory_order_relaxed));
}

class AtomicHistoryCommand final : public SceneCommand {
public:
    explicit AtomicHistoryCommand(size_t capacity) : id(nextTransactionId()) {
        commands.reserve(capacity);
    }

    void execute(UIContext& ctx) override {
        for (const auto& command : commands) {
            command->execute(ctx);
        }
    }

    void undo(UIContext& ctx) override {
        std::exception_ptr failure;
        for (auto it = commands.rbegin(); it != commands.rend(); ++it) {
            try {
                (*it)->undo(ctx);
            } catch (...) {
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
    }

    Type getType() const override {
        return isHeavyGeometry() ? Type::Heavy : Type::Generic;
    }

    bool isHeavyGeometry() const override {
        return std::any_of(commands.begin(), commands.end(), [](const auto& command) {
            return command->isHeavyGeometry() || command->getType() == Type::Heavy;
        });
    }

    size_t getTriangleCount() const override {
        size_t count = 0;
        for (const auto& command : commands) {
            count += command->getTriangleCount();
        }
        return count;
    }

    std::string getDescription() const override {
        return "Atomic scene batch";
    }

    const std::string id;
    std::vector<std::unique_ptr<SceneCommand>> commands;
};

} // namespace

bool SceneHistory::runAtomic(UIContext& ctx, size_t maxCommands,
                             const std::function<bool()>& operation, std::string* transactionId) {
    if (captured_) {
        throw std::logic_error("nested SceneHistory transactions are not supported");
    }
    auto group = std::make_unique<AtomicHistoryCommand>(maxCommands);
    std::string issued;
    if (transactionId) {
        transactionId->clear();
        issued = group->id;
    }
    // Reserve the history slot before any scene mutation. Until commit its
    // null entry is private to this synchronous scope.
    undo_stack_.emplace_back();
    captured_ = &group->commands;

    bool success;
    try {
        success = operation();
    } catch (...) {
        captured_ = nullptr;
        undo_stack_.pop_back();
        group->undo(ctx);
        throw;
    }
    captured_ = nullptr;

    if (!success || group->commands.empty()) {
        undo_stack_.pop_back();
        if (!success) {
            group->undo(ctx);
        }
        return success;
    }

    undo_stack_.back() = std::move(group);
    redo_stack_.clear();
    pruneUndo();
    if (transactionId) {
        *transactionId = std::move(issued);
    }
    return true;
}

bool SceneHistory::isLatestTransaction(const std::string& id) const {
    if (captured_ || id.empty() || undo_stack_.empty()) {
        return false;
    }
    const auto* latest = dynamic_cast<const AtomicHistoryCommand*>(undo_stack_.back().get());
    return latest && latest->id == id;
}

void SceneHistory::executeAndRecord(UIContext& ctx, std::unique_ptr<SceneCommand> command) {
    if (captured_) {
        // Arm undo before execution so exceptions after publication can roll back.
        auto* pending = command.get();
        captured_->push_back(std::move(command));
        pending->execute(ctx);
        return;
    }
    command->execute(ctx);
    record(std::move(command));
}

void SceneHistory::record(std::unique_ptr<SceneCommand> command) {
    if (!command) {
        SCENE_LOG_WARN("History: Ignored null command.");
        return;
    }

    if (captured_) {
        captured_->push_back(std::move(command));
        return;
    }
    undo_stack_.push_back(std::move(command));
    redo_stack_.clear();
    pruneUndo();
}

void SceneHistory::pruneUndo() {
    // Limit Configuration
    size_t limit_heavy = 5;      // Delete, Duplicate
    for (const auto& cmd : undo_stack_) {
        if (cmd->isHeavyGeometry()) {
            size_t tris = cmd->getTriangleCount();
            if (tris > 4000000) {
                limit_heavy = (std::min)(limit_heavy, (size_t)1);
            } else if (tris > 1000000) {
                limit_heavy = (std::min)(limit_heavy, (size_t)2);
            }
        }
    }
    const size_t LIMIT_HEAVY = limit_heavy;
    const size_t LIMIT_TRANSFORM = 20; // Move, Rotate, Scale
    const size_t LIMIT_GLOBAL = (max_history_ > 0) ? max_history_ : 50; // Safety cap
    
    // 1. Enforce Type Specific Limits
    {
        size_t count_heavy = 0;
        size_t count_transform = 0;
        
        // Count existing commands
        for (const auto& cmd : undo_stack_) {
            if (cmd->getType() == SceneCommand::Type::Heavy) count_heavy++;
            else if (cmd->getType() == SceneCommand::Type::Transform) count_transform++;
        }
        
        // Prune if needed (Linear scan and remove oldest matches)
        if (count_heavy > LIMIT_HEAVY) {
            for (auto it = undo_stack_.begin(); it != undo_stack_.end(); ) {
                if ((*it)->getType() == SceneCommand::Type::Heavy) {
                    it = undo_stack_.erase(it); // Remove OLDER heavy command
                    count_heavy--;
                    if (count_heavy <= LIMIT_HEAVY) break;
                } else {
                    ++it;
                }
            }
        }
        
        if (count_transform > LIMIT_TRANSFORM) {
            for (auto it = undo_stack_.begin(); it != undo_stack_.end(); ) {
                if ((*it)->getType() == SceneCommand::Type::Transform) {
                    it = undo_stack_.erase(it); // Remove OLDER transform command
                    count_transform--;
                    if (count_transform <= LIMIT_TRANSFORM) break;
                } else {
                    ++it;
                }
            }
        }
    }

    // 2. Enforce Global Limit (FIFO)
    while (undo_stack_.size() > LIMIT_GLOBAL) {
        undo_stack_.pop_front();
    }
}

bool SceneHistory::undo(UIContext& ctx, bool* outHandledUiCacheSync) {
    if (outHandledUiCacheSync) *outHandledUiCacheSync = false;
    if (undo_stack_.empty()) {
        return false;
    }
    
    // Pop command from undo stack
    auto command = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    
    // Execute undo
    SCENE_LOG_INFO("History: Undo - " + command->getDescription());
    command->undo(ctx);
    if (outHandledUiCacheSync) *outHandledUiCacheSync = command->handlesUiCacheSync();
    
    // Push to redo stack
    redo_stack_.push_back(std::move(command));
    
    return true;
}

bool SceneHistory::redo(UIContext& ctx, bool* outHandledUiCacheSync) {
    if (outHandledUiCacheSync) *outHandledUiCacheSync = false;
    if (redo_stack_.empty()) {
        return false;
    }
    
    // Pop command from redo stack
    auto command = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    
    // Execute command again
    SCENE_LOG_INFO("History: Redo - " + command->getDescription());
    command->execute(ctx);
    if (outHandledUiCacheSync) *outHandledUiCacheSync = command->handlesUiCacheSync();
    
    // Push back to undo stack
    undo_stack_.push_back(std::move(command));
    
    return true;
}

std::string SceneHistory::getUndoDescription() const {
    if (undo_stack_.empty()) {
        return "";
    }
    return undo_stack_.back()->getDescription();
}

std::string SceneHistory::getRedoDescription() const {
    if (redo_stack_.empty()) {
        return "";
    }
    return redo_stack_.back()->getDescription();
}

void SceneHistory::clear() {
    undo_stack_.clear();
    redo_stack_.clear();
    SCENE_LOG_INFO("History: Cleared");
}
