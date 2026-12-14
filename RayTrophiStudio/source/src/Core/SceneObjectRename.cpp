#include "Core/SceneObjectRename.h"

#include "Api/RtApiInternal.h"
#include "Core/SceneOutlinerState.h"
#include "MeshEdit/SplineObject.h"
#include "SceneSelection.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "UIContext.h"
#include "scene_data.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include "Backend/ObjectRayVisibility.h"

#include <memory>
#include <unordered_set>
#include <utility>
#include "Api/RtApiScene.h"
#include "Api/RtApiCore.h"

namespace Core {
namespace {

std::string trimWhitespace(const std::string &value) {
    size_t start = 0;
    while (start < value.size() &&
           std::isspace(static_cast<unsigned char>(value[start])) != 0) {
        ++start;
    }
    size_t end = value.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(start, end - start);
}

int hexValue(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

void appendUtf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

void collectAllSceneObjectNames(const SceneData &scene, std::unordered_set<std::string> &out) {
    for (const auto &obj : scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (!tm->nodeName.empty() && !scene.isEditorPendingDeleteObjectName(tm->nodeName)) {
                out.insert(tm->nodeName);
            }
        } else if (auto sp = std::dynamic_pointer_cast<MeshEdit::SplineObject>(obj)) {
            if (!sp->nodeName.empty() && !scene.isEditorPendingDeleteObjectName(sp->nodeName)) {
                out.insert(sp->nodeName);
            }
        } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            const std::string &n = tri->getNodeName();
            if (!n.empty() && !scene.isEditorPendingDeleteObjectName(n)) {
                out.insert(n);
            }
        }
    }
}

bool sceneHasObjectName(const SceneData &scene, const std::string &name) {
    if (name.empty() || scene.isEditorPendingDeleteObjectName(name)) {
        return false;
    }
    for (const auto &obj : scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName == name) {
                return true;
            }
        } else if (auto sp = std::dynamic_pointer_cast<MeshEdit::SplineObject>(obj)) {
            if (sp->nodeName == name) {
                return true;
            }
        } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            if (tri->getNodeName() == name) {
                return true;
            }
        }
    }
    return false;
}

std::string replaceAll(std::string text, const std::string &from, const std::string &to) {
    if (from.empty()) {
        return text;
    }
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
    return text;
}

} // namespace

std::string decodeJsonUnicodeEscapes(const std::string &input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '\\' && i + 5 < input.size() && input[i + 1] == 'u') {
            const int h0 = hexValue(input[i + 2]);
            const int h1 = hexValue(input[i + 3]);
            const int h2 = hexValue(input[i + 4]);
            const int h3 = hexValue(input[i + 5]);
            if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                const uint32_t cp =
                    (static_cast<uint32_t>(h0) << 12) | (static_cast<uint32_t>(h1) << 8) |
                    (static_cast<uint32_t>(h2) << 4) | static_cast<uint32_t>(h3);
                appendUtf8(out, cp);
                i += 5;
                continue;
            }
        }
        out.push_back(input[i]);
    }
    return out;
}

bool validateObjectRename(const SceneData &scene, const std::string &old_name,
                          const std::string &new_name, std::string &out_trimmed,
                          std::string &out_error) {
    out_trimmed = trimWhitespace(new_name);
    out_error.clear();

    if (old_name.empty() || !sceneHasObjectName(scene, old_name)) {
        out_error = "Object not found: " + old_name;
        return false;
    }
    if (out_trimmed.empty()) {
        out_error = "New object name cannot be empty.";
        return false;
    }
    if (out_trimmed == old_name) {
        return true;
    }
    if (sceneHasObjectName(scene, out_trimmed)) {
        out_error = "An object named \"" + out_trimmed + "\" already exists.";
        return false;
    }
    return true;
}

bool applyObjectRenameRaw(UIContext &ctx, const std::string &old_name,
                          const std::string &new_name, std::string &out_error) {
    if (old_name == new_name) {
        return true;
    }

    SceneData &scene = ctx.scene;
    bool renamed_any = false;
    for (const auto &obj : scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName == old_name) {
                tm->nodeName = new_name;
                renamed_any = true;
            }
        } else if (auto sp = std::dynamic_pointer_cast<MeshEdit::SplineObject>(obj)) {
            if (sp->nodeName == old_name) {
                sp->nodeName = new_name;
                renamed_any = true;
            }
        } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            if (tri->getNodeName() == old_name) {
                tri->setNodeName(new_name);
                renamed_any = true;
            }
        }
    }
    if (!renamed_any) {
        out_error = "Object not found: " + old_name;
        return false;
    }

    for (auto &mctx : scene.importedModelContexts) {
        for (auto &node : mctx.nodeHierarchy.nodes) {
            if (node.uniqueName == old_name) {
                node.uniqueName = new_name;
            }
            if (node.name == old_name) {
                node.name = new_name;
            }
        }
    }

    for (auto &group : scene.object_groups) {
        for (auto &member : group.member_names) {
            if (member == old_name) {
                member = new_name;
            }
        }
    }

    auto &sel = ctx.selection;
    if (sel.selected.type == SelectableType::Object && sel.selected.name == old_name) {
        sel.selected.name = new_name;
    }
    for (auto &item : sel.multi_selection) {
        if (item.type == SelectableType::Object && item.name == old_name) {
            item.name = new_name;
        }
    }

    renameLockedObject(scene, old_name, new_name);
    // Camera/shadow flags are keyed by name: they follow the object. The
    // rebuild scheduled below re-derives the instance masks under the new name.
    if (const RayVisibility::Flags flags = RayVisibility::get(old_name); !flags.isDefault()) {
        RayVisibility::set(old_name, {});
        RayVisibility::set(new_name, flags);
    }
    scene.invalidateSurfaceMeshCache(old_name);
    scene.invalidateSurfaceMeshCache(new_name);
    scene.requestUiMeshCacheRebuild();
    scheduleSceneMutationRebuilds(ctx, false);
    return true;
}

RenameObjectCommand::RenameObjectCommand(std::string old_name, std::string new_name)
    : old_name_(std::move(old_name)), new_name_(std::move(new_name)) {}

void RenameObjectCommand::execute(UIContext &ctx) {
    std::string error;
    applyObjectRenameRaw(ctx, old_name_, new_name_, error);
}

void RenameObjectCommand::undo(UIContext &ctx) {
    std::string error;
    applyObjectRenameRaw(ctx, new_name_, old_name_, error);
}

bool previewBatchRename(const SceneData &scene, const std::vector<std::string> &names,
                        const BatchRenameOptions &options,
                        std::vector<BatchRenamePair> &out_pairs, std::string &out_error) {
    out_pairs.clear();
    out_error.clear();
    if (names.empty()) {
        out_error = "No objects selected for batch rename.";
        return false;
    }

    std::unordered_set<std::string> occupied;
    collectAllSceneObjectNames(scene, occupied);

    std::vector<std::string> unique_sources;
    std::unordered_set<std::string> seen_sources;
    for (const auto &n : names) {
        if (!n.empty() && seen_sources.insert(n).second) {
            if (occupied.find(n) == occupied.end()) {
                out_error = "Object not found: " + n;
                return false;
            }
            unique_sources.push_back(n);
        }
    }
    for (const auto &src : unique_sources) {
        occupied.erase(src);
    }

    int counter = options.number_start;
    for (const auto &src : unique_sources) {
        std::string next = src;
        if (options.decode_unicode_escapes) {
            next = decodeJsonUnicodeEscapes(next);
        }
        if (!options.find_text.empty()) {
            next = replaceAll(next, options.find_text, options.replace_text);
        }
        next = options.prefix + next + options.suffix;
        if (options.add_numbering) {
            char num_buf[24];
            std::snprintf(num_buf, sizeof(num_buf), "_%02d", counter++);
            next += num_buf;
        }
        next = trimWhitespace(next);
        if (next.empty()) {
            out_error = "Batch rename produced an empty name for: " + src;
            return false;
        }
        std::string candidate = next;
        int disambig = 1;
        while (occupied.find(candidate) != occupied.end()) {
            candidate = next + "_" + std::to_string(disambig++);
        }
        occupied.insert(candidate);
        if (candidate != src) {
            out_pairs.push_back({src, candidate});
        }
    }
    return true;
}

BatchRenameCommand::BatchRenameCommand(std::vector<BatchRenamePair> pairs)
    : pairs_(std::move(pairs)) {}

void BatchRenameCommand::execute(UIContext &ctx) {
    // Two-phase rename via unique temporary names so cyclic swaps (A->B, B->A) never collide.
    std::string error;
    std::vector<std::string> temps(pairs_.size());
    for (size_t i = 0; i < pairs_.size(); ++i) {
        temps[i] = "__rt_tmp_rename_" + std::to_string(i) + "_" + pairs_[i].old_name;
        applyObjectRenameRaw(ctx, pairs_[i].old_name, temps[i], error);
    }
    for (size_t i = 0; i < pairs_.size(); ++i) {
        applyObjectRenameRaw(ctx, temps[i], pairs_[i].new_name, error);
    }
}

void BatchRenameCommand::undo(UIContext &ctx) {
    std::string error;
    std::vector<std::string> temps(pairs_.size());
    for (size_t i = 0; i < pairs_.size(); ++i) {
        temps[i] = "__rt_tmp_undo_" + std::to_string(i) + "_" + pairs_[i].new_name;
        applyObjectRenameRaw(ctx, pairs_[i].new_name, temps[i], error);
    }
    for (size_t i = 0; i < pairs_.size(); ++i) {
        applyObjectRenameRaw(ctx, temps[i], pairs_[i].old_name, error);
    }
}

} // namespace Core

namespace rtapi {

Result renameObject(const std::string &old_name, const std::string &new_name,
                    std::string &out_new_name) {
    out_new_name.clear();
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!g_history) {
        return Result::fail("rtapi has no SceneHistory bound");
    }

    std::string trimmed;
    std::string error;
    if (!Core::validateObjectRename(g_ctx->scene, old_name, new_name, trimmed, error)) {
        return Result::fail(error);
    }
    out_new_name = trimmed;
    if (trimmed == old_name) {
        return Result::success();
    }

    auto cmd = std::make_unique<Core::RenameObjectCommand>(old_name, trimmed);
    cmd->execute(*g_ctx);
    g_history->record(std::move(cmd));
    return Result::success();
}

Result batchRenameObjects(const std::vector<std::string> &names,
                          const Core::BatchRenameOptions &options,
                          std::vector<Core::BatchRenamePair> &out_renamed) {
    out_renamed.clear();
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!g_history) {
        return Result::fail("rtapi has no SceneHistory bound");
    }

    std::string error;
    if (!Core::previewBatchRename(g_ctx->scene, names, options, out_renamed, error)) {
        return Result::fail(error);
    }
    if (out_renamed.empty()) {
        return Result::success();
    }

    auto cmd = std::make_unique<Core::BatchRenameCommand>(out_renamed);
    cmd->execute(*g_ctx);
    g_history->record(std::move(cmd));
    return Result::success();
}

} // namespace rtapi
