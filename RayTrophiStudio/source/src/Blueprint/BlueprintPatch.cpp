#include "Blueprint/WorldBlueprint.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// RFC 6902 applied by hand on purpose. This TU builds without C++ exception
// handling, so every nlohmann throw (json_pointer parsing, at(), patch_inplace
// on a missing path or a failed "test") expands to abort(): an invalid patch
// sent over IPC used to kill Studio instead of being refused. Every lookup here
// is checked first and failures are reported as std::invalid_argument, which
// the IPC dispatcher turns into an error reply.
namespace Blueprint {
namespace {

using json = nlohmann::json;
using Tokens = std::vector<std::string>;

constexpr size_t MaxOperations = 128;
constexpr size_t MaxDepth = 16;
constexpr size_t MaxNodes = 16000000;
constexpr size_t MaxTextBytes = 16 * 1024 * 1024;
constexpr size_t MaxPointerBytes = 4096;

struct Budget {
    size_t nodes = MaxNodes;
    size_t text = MaxTextBytes;
};

[[noreturn]] void refuse(const std::string& message) {
    throw std::invalid_argument("WorldBlueprint patch: " + message);
}

void consumeText(Budget& budget, size_t size) {
    if (size > budget.text) {
        refuse("text limit exceeded");
    }
    budget.text -= size;
}

void measure(const json& value, size_t depth, Budget& budget) {
    if (depth > MaxDepth || budget.nodes == 0) {
        refuse("depth or value limit exceeded");
    }
    --budget.nodes;
    if (value.is_string()) {
        consumeText(budget, value.get_ref<const std::string&>().size());
    } else if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            consumeText(budget, it.key().size());
            measure(it.value(), depth + 1, budget);
        }
    } else if (value.is_array()) {
        for (const auto& item : value) {
            measure(item, depth + 1, budget);
        }
    }
}

const std::string& stringMember(const json& operation, const char* key) {
    const auto it = operation.find(key);
    if (it == operation.end() || !it->is_string()) {
        refuse(std::string("operation requires string member '") + key + "'");
    }
    return it->get_ref<const std::string&>();
}

const json& valueMember(const json& operation) {
    const auto it = operation.find("value");
    if (it == operation.end()) {
        refuse("operation requires member 'value'");
    }
    return *it;
}

std::string pointerText(const Tokens& tokens) {
    std::string text;
    for (const auto& token : tokens) {
        text += '/';
        for (const char c : token) {
            if (c == '~') text += "~0";
            else if (c == '/') text += "~1";
            else text += c;
        }
    }
    return text;
}

Tokens parsePointer(const json& operation, const char* key) {
    const auto& path = stringMember(operation, key);
    if (path.size() > MaxPointerBytes) {
        refuse("pointer limit exceeded");
    }
    Tokens tokens;
    if (path.empty()) {
        return tokens;
    }
    if (path.front() != '/') {
        refuse("pointer must be empty or start with '/': " + path);
    }
    std::string token;
    for (size_t i = 1; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/') {
            tokens.push_back(std::move(token));
            token.clear();
            if (tokens.size() > MaxDepth) {
                refuse("pointer limit exceeded");
            }
            continue;
        }
        if (path[i] == '~') {
            const char next = i + 1 < path.size() ? path[i + 1] : '\0';
            if (next != '0' && next != '1') {
                refuse("invalid '~' escape in pointer: " + path);
            }
            token += next == '0' ? '~' : '/';
            ++i;
            continue;
        }
        token += path[i];
    }
    return tokens;
}

// Strict RFC 6901 array index: digits only, no leading zero except "0".
bool arrayIndex(const std::string& token, size_t& index) {
    if (token.empty() || token.size() > 9 || (token.size() > 1 && token[0] == '0')) {
        return false;
    }
    size_t value = 0;
    for (const char c : token) {
        if (c < '0' || c > '9') return false;
        value = value * 10 + static_cast<size_t>(c - '0');
    }
    index = value;
    return true;
}

// Walks the first `count` tokens. nullptr means the location does not exist.
json* resolve(json& document, const Tokens& tokens, size_t count) {
    json* node = &document;
    for (size_t i = 0; i < count; ++i) {
        const auto& token = tokens[i];
        if (node->is_object()) {
            const auto it = node->find(token);
            if (it == node->end()) return nullptr;
            node = &*it;
        } else if (node->is_array()) {
            size_t index = 0;
            if (!arrayIndex(token, index) || index >= node->size()) return nullptr;
            node = &(*node)[index];
        } else {
            return nullptr;
        }
    }
    return node;
}

json& existing(json& document, const Tokens& tokens) {
    json* node = resolve(document, tokens, tokens.size());
    if (!node) {
        refuse("path does not exist: " + pointerText(tokens));
    }
    return *node;
}

json& parentOf(json& document, const Tokens& tokens) {
    json* parent = resolve(document, tokens, tokens.size() - 1);
    if (!parent || !parent->is_structured()) {
        refuse("parent must be an existing object or array: " + pointerText(tokens));
    }
    return *parent;
}

void add(json& document, const Tokens& path, json value) {
    if (path.empty()) {
        document = std::move(value);
        return;
    }
    json& parent = parentOf(document, path);
    const auto& last = path.back();
    if (parent.is_object()) {
        parent[last] = std::move(value);
        return;
    }
    if (last == "-") {
        parent.push_back(std::move(value));
        return;
    }
    size_t index = 0;
    if (!arrayIndex(last, index) || index > parent.size()) {
        refuse("array index out of range: " + pointerText(path));
    }
    parent.insert(parent.begin() + static_cast<std::ptrdiff_t>(index), std::move(value));
}

json remove(json& document, const Tokens& path) {
    if (path.empty()) {
        refuse("cannot remove the document root");
    }
    json& parent = parentOf(document, path);
    const auto& last = path.back();
    if (parent.is_object()) {
        const auto it = parent.find(last);
        if (it == parent.end()) {
            refuse("path does not exist: " + pointerText(path));
        }
        json taken = std::move(*it);
        parent.erase(it);
        return taken;
    }
    size_t index = 0;
    if (!arrayIndex(last, index) || index >= parent.size()) {
        refuse("array index out of range: " + pointerText(path));
    }
    json taken = std::move(parent[index]);
    parent.erase(parent.begin() + static_cast<std::ptrdiff_t>(index));
    return taken;
}

bool isPrefix(const Tokens& prefix, const Tokens& path) {
    if (prefix.size() >= path.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (prefix[i] != path[i]) return false;
    }
    return true;
}

void applyOperation(json& document, const json& operation, Budget& budget) {
    if (!operation.is_object()) {
        refuse("each operation must be an object");
    }
    const auto& op = stringMember(operation, "op");
    const auto path = parsePointer(operation, "path");
    if (op == "add") {
        const auto& value = valueMember(operation);
        measure(value, path.size(), budget);
        add(document, path, value);
    } else if (op == "replace") {
        const auto& value = valueMember(operation);
        measure(value, path.size(), budget);
        existing(document, path) = value;
    } else if (op == "remove") {
        remove(document, path);
    } else if (op == "test") {
        if (existing(document, path) != valueMember(operation)) {
            refuse("test failed at " + pointerText(path));
        }
    } else if (op == "copy" || op == "move") {
        const auto from = parsePointer(operation, "from");
        const json& source = existing(document, from);
        if (op == "copy") {
            measure(source, path.size(), budget);
            add(document, path, source);
            return;
        }
        if (from == path) {
            return;
        }
        if (isPrefix(from, path)) {
            refuse("cannot move into a child path");
        }
        Budget moveBudget;
        measure(source, path.size(), moveBudget);
        json moved = remove(document, from);
        add(document, path, std::move(moved));
    } else {
        refuse("unknown operation: " + op);
    }
}

} // namespace

json patchDocument(const json& document, const json& operations) {
    if (!operations.is_array() || operations.size() > MaxOperations) {
        throw std::invalid_argument("WorldBlueprint patch requires an array of at most 128 operations");
    }
    Budget budget;
    measure(document, 0, budget);
    // Count operation payloads before copying any into the detached document.
    Budget operationBudget;
    measure(operations, 0, operationBudget);
    json result = document;
    for (const auto& operation : operations) {
        applyOperation(result, operation, budget);
    }
    compileDocument(result);
    return result;
}

} // namespace Blueprint
