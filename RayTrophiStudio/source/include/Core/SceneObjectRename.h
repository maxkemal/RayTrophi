#pragma once
#include "Api/RtApiResult.h"

#include "SceneCommand.h"

#include <string>
#include <utility>
#include <vector>

struct SceneData;
struct UIContext;

namespace Core {

// Decodes literal \uXXXX JSON Unicode escapes (e.g. "par\u00e7as\u0131") to UTF-8.
std::string decodeJsonUnicodeEscapes(const std::string &input);

// Validates a requested scene object rename without mutating state.
bool validateObjectRename(const SceneData &scene, const std::string &old_name,
                          const std::string &new_name, std::string &out_trimmed,
                          std::string &out_error);

// Applies an object rename directly to canonical flat TriangleMesh/Spline/facade
// storage, selection state, model node hierarchy, object groups, lock/solo state,
// and surface caches.
bool applyObjectRenameRaw(UIContext &ctx, const std::string &old_name,
                          const std::string &new_name, std::string &out_error);

class RenameObjectCommand final : public SceneCommand {
  public:
    RenameObjectCommand(std::string old_name, std::string new_name);

    void execute(UIContext &ctx) override;
    void undo(UIContext &ctx) override;

    Type getType() const override { return Type::Generic; }
    std::string getDescription() const override {
        return "Rename " + old_name_ + " -> " + new_name_;
    }

  private:
    std::string old_name_;
    std::string new_name_;
};

struct BatchRenameOptions {
    std::string find_text;
    std::string replace_text;
    std::string prefix;
    std::string suffix;
    bool decode_unicode_escapes = false;
    bool add_numbering = false;
    int number_start = 1;
};

struct BatchRenamePair {
    std::string old_name;
    std::string new_name;
};

// Computes collision-free target names for a batch rename without mutating the scene.
bool previewBatchRename(const SceneData &scene, const std::vector<std::string> &names,
                        const BatchRenameOptions &options,
                        std::vector<BatchRenamePair> &out_pairs, std::string &out_error);

class BatchRenameCommand final : public SceneCommand {
  public:
    explicit BatchRenameCommand(std::vector<BatchRenamePair> pairs);

    void execute(UIContext &ctx) override;
    void undo(UIContext &ctx) override;

    Type getType() const override { return Type::Generic; }
    std::string getDescription() const override {
        return "Batch Rename (" + std::to_string(pairs_.size()) + " objects)";
    }

  private:
    std::vector<BatchRenamePair> pairs_;
};

} // namespace Core

namespace rtapi {
Result batchRenameObjects(const std::vector<std::string> &names,
                          const Core::BatchRenameOptions &options,
                          std::vector<Core::BatchRenamePair> &out_renamed);
} // namespace rtapi
