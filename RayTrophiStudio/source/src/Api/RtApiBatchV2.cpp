#include "Api/RtApiBatchV2.h"
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiSceneAuthoring.h"
#include "Api/RtApiInternal.h"
#include "ProjectManager.h"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include "Api/RtApiScene.h"
#include "Api/RtApiCore.h"

namespace {

using json = nlohmann::json;
constexpr size_t MaxCalls = 512;
constexpr size_t MaxResultBytes = 8 * 1024 * 1024;
rtapi::AiTurnSummary lastAiTurn;

bool isDigit(char value) {
    return value >= '0' && value <= '9';
}

size_t parseIndex(std::string_view token) {
    size_t index = 0;
    const auto end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, index);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument("invalid batch result index");
    }
    return index;
}

json resolveReference(std::string_view text, const json& previous) {
    auto next = text.find('.');
    const auto step = parseIndex(text.substr(1, next == text.npos ? next : next - 1));
    if (step == 0 || step > previous.size()) {
        throw std::invalid_argument("batch reference must name an earlier step");
    }

    const auto* value = &previous[step - 1]["result"];
    while (next != text.npos) {
        text.remove_prefix(next + 1);
        next = text.find('.');
        const auto field = text.substr(0, next);
        if (field.empty()) {
            throw std::invalid_argument("empty batch result field");
        }
        if (value->is_array()) {
            value = &value->at(parseIndex(field));
        } else if (value->is_object()) {
            value = &value->at(std::string(field));
        } else {
            throw std::invalid_argument("batch reference cannot traverse a scalar");
        }
    }
    if (value->is_structured()) {
        throw std::invalid_argument("batch result references must resolve to a scalar");
    }
    return *value;
}

void resolveParameters(json& value, const json& previous, size_t depth) {
    if (depth > 32) {
        throw std::invalid_argument("batch parameter nesting exceeds 32 levels");
    }
    if (value.is_string()) {
        const auto& text = value.get_ref<const std::string&>();
        if (text.size() >= 2 && text[0] == '$' && isDigit(text[1])) {
            value = resolveReference(text, previous);
        }
    } else if (value.is_structured()) {
        for (auto& child : value) {
            resolveParameters(child, previous, depth + 1);
        }
    }
}

bool supported(const std::string& method) {
    // Only scene additions with an armed undo and side-effect-free reads belong here.
    return method == "blueprint.apply" || method == "prefab.instantiate" ||
           method == "scene.add_primitive" || method == "scene.create_mesh" ||
           method == "scene.object_exists";
}

rtapi::Result runCall(const std::string& method, const json& params, json& result) {
    if (method == "scene.create_mesh") {
        return rtapi::createSceneMesh(params, result);
    }
    if (method == "blueprint.apply") {
        return rtapi::applyBlueprint(params.at("document"), result);
    }
    if (method == "prefab.instantiate") {
        return rtapi::instantiatePrefab(params.value("prefab", json(nullptr)),
                                        params.value("id", json(nullptr)),
                                        params.value("arguments", json::object()), result);
    }
    if (method == "scene.object_exists") {
        result = rtapi::objectExists(params.at("name").get<std::string>());
        return rtapi::Result::success();
    }
    const auto type = params.at("type").get<std::string>();
    const auto name = params.value("name", std::string{});
    const auto size = params.value("size", 1.0f);
    if (!std::isfinite(size)) {
        return rtapi::Result::fail("primitive size must be finite");
    }
    std::string created;
    const auto status = rtapi::addPrimitive(type, name, size, created);
    if (status.ok) {
        result = {{"name", std::move(created)}};
    }
    return status;
}

} // namespace

namespace rtapi {

const AiTurnSummary& latestAiTurn() {
    return lastAiTurn;
}

bool canUndoAiTurn(const std::string& transaction_id) {
    return g_history && g_history->isLatestTransaction(transaction_id);
}

Result undoTransaction(const std::string& transaction_id) {
    if (!canUndoAiTurn(transaction_id)) {
        return Result::fail("transaction is not the latest undo entry");
    }
    return undo();
}

Result runAtomicBatch(const json& calls, json& output, bool include_transaction,
                      const std::string& ai_title) {
    if (!g_ctx || !g_history) {
        return Result::fail("rtapi is not bound to SceneHistory");
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!calls.is_array() || calls.empty() || calls.size() > MaxCalls) {
        return Result::fail("batch v2 requires between 1 and 512 calls");
    }
    if (ai_title.size() > 160 || ai_title.find_first_of("\r\n\t") != std::string::npos) {
        return Result::fail("ai_title must fit on one line and at most 160 UTF-8 bytes");
    }
    const bool aiTurn = !ai_title.empty();
    include_transaction = include_transaction || aiTurn;

    size_t step = 0;
    for (const auto& call : calls) {
        ++step;
        if (!call.is_object() || !call.contains("method") || !call["method"].is_string() ||
            (call.contains("params") && !call["params"].is_object())) {
            return Result::fail("batch v2 step " + std::to_string(step) + ": invalid call");
        }
        if (!supported(call["method"].get_ref<const std::string&>())) {
            return Result::fail("batch v2 step " + std::to_string(step) + ": unsupported method");
        }
    }

    auto& project = ProjectManager::getInstance().getProjectData();
    const bool wasModified = project.is_modified;
    std::string error;
    json results = json::array();
    results.get_ref<json::array_t&>().reserve(calls.size());
    size_t resultBytes = 2;
    std::string transactionId;
    json receipt;
    AiTurnSummary turn;
    step = 0;
    try {
        if (aiTurn) {
            json counts = json::object();
            for (const auto& call : calls) {
                const auto& method = call["method"].get_ref<const std::string&>();
                counts[method] = counts.value(method, 0) + 1;
            }
            turn.summary = {{"title", ai_title}, {"calls_by_method", std::move(counts)}};
        }
        const bool ok = g_history->runAtomic(*g_ctx, calls.size(), [&] {
            for (const auto& call : calls) {
                ++step;
                auto params = call.value("params", json::object());
                resolveParameters(params, results, 0);
                json result;
                const auto status = runCall(call["method"].get_ref<const std::string&>(),
                                            params, result);
                if (!status.ok) {
                    error = status.error;
                    return false;
                }
                json entry = {{"result", std::move(result)}};
                resultBytes += entry.dump().size() + 1;
                if (resultBytes > MaxResultBytes) {
                    error = "batch result exceeds 8 MiB";
                    return false;
                }
                results.push_back(std::move(entry));
            }
            if (include_transaction) {
                receipt = {{"results", std::move(results)}, {"transaction_id", ""}};
                if (aiTurn) {
                    receipt["ai_summary"] = turn.summary;
                    receipt.at("transaction_id").get_ref<std::string&>().reserve(64);
                }
            }
            return true;
        }, include_transaction ? &transactionId : nullptr);
        if (ok) {
            if (include_transaction) {
                auto& id = receipt.at("transaction_id");
                if (transactionId.empty()) {
                    id = nullptr;
                    receipt.erase("ai_summary");
                } else if (aiTurn) {
                    id.get_ref<std::string&>().assign(transactionId);
                    turn.transaction_id = std::move(transactionId);
                    lastAiTurn = std::move(turn);
                } else {
                    id.get_ref<std::string&>().swap(transactionId);
                }
                output = std::move(receipt);
            } else {
                output = std::move(results);
            }
            return Result::success();
        }
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unexpected exception";
    }
    project.is_modified = wasModified;
    return Result::fail("batch v2 step " + std::to_string(step) + ": " + error);
}

} // namespace rtapi
