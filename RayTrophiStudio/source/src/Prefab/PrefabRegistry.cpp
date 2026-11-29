#include "Prefab/PrefabRegistry.h"

#include <stdexcept>
#include <string>
#include <unordered_map>

namespace Blueprint {
namespace {

using json = nlohmann::json;

[[noreturn]] void invalid(const std::string& message) {
    throw std::invalid_argument("Invalid prefab: " + message);
}

bool validParameterName(const std::string& name) {
    if (name.empty()) return false;
    for (const char character : name) {
        if (character == '{' || character == '}') return false;
    }
    return true;
}

void validateShape(const json& prefab, const json& arguments,
                   std::unordered_map<std::string, json>& values) {
    if (!prefab.is_object()) invalid("root must be an object");
    if (!prefab.contains("parameters") || !prefab["parameters"].is_object()) {
        invalid("parameters must be an object");
    }
    if (!prefab.contains("blueprint") || !prefab["blueprint"].is_object()) {
        invalid("blueprint must be an object");
    }
    const json& blueprint = prefab["blueprint"];
    if (!blueprint.contains("version") || !blueprint["version"].is_number_integer() ||
        blueprint["version"] != 1) {
        invalid("blueprint.version must be integer 1");
    }
    if (!blueprint.contains("meshes") || !blueprint["meshes"].is_array()) {
        invalid("blueprint.meshes must be an array");
    }
    if (blueprint.contains("components") && !blueprint["components"].is_array()) {
        invalid("blueprint.components must be an array");
    }
    for (const json& mesh : blueprint["meshes"]) {
        if (!mesh.is_object()) invalid("each blueprint.meshes entry must be an object");
    }
    if (!arguments.is_object()) invalid("arguments must be an object");

    const json& parameters = prefab["parameters"];
    for (auto it = parameters.begin(); it != parameters.end(); ++it) {
        if (!validParameterName(it.key())) invalid("parameter name is invalid: " + it.key());
        if (it.value().is_structured()) invalid("defaults must be scalar: " + it.key());
        values.emplace(it.key(), it.value());
    }
    for (auto it = arguments.begin(); it != arguments.end(); ++it) {
        if (!validParameterName(it.key())) invalid("argument name is invalid: " + it.key());
        if (!parameters.contains(it.key())) invalid("unknown argument: " + it.key());
        if (it.value().is_structured()) invalid("arguments must be scalar: " + it.key());
        values[it.key()] = it.value();
    }
}

json expandValue(const json& value, const std::unordered_map<std::string, json>& values,
                 unsigned depth, size_t& stringBudget) {
    if (depth > 32) {
        invalid("blueprint nesting exceeds 32 levels");
    }
    if (value.is_array()) {
        json result = json::array();
        auto& children = result.get_ref<json::array_t&>();
        children.reserve(value.size());
        for (const auto& child : value) {
            children.push_back(expandValue(child, values, depth + 1, stringBudget));
        }
        return result;
    }
    if (!value.is_object()) {
        return value;
    }
    if (value.contains("$param")) {
        const auto& reference = value["$param"];
        if (value.size() != 1 || !reference.is_string()) {
            invalid("parameter reference must be an object containing only a string $param");
        }
        const auto& name = reference.get_ref<const std::string&>();
        const auto found = values.find(name);
        if (found == values.end()) {
            invalid("missing value for parameter: " + name);
        }
        if (found->second.is_string()) {
            const auto length = found->second.get_ref<const std::string&>().size();
            if (length > stringBudget) {
                invalid("expanded parameter strings exceed 1 MiB");
            }
            stringBudget -= length;
        }
        return found->second;
    }

    json result = json::object();
    for (auto it = value.begin(); it != value.end(); ++it) {
        result[it.key()] = expandValue(it.value(), values, depth + 1, stringBudget);
    }
    return result;
}

} // namespace

json expandPrefab(const json& prefab, const json& arguments) {
    std::unordered_map<std::string, json> values;
    validateShape(prefab, arguments, values);

    size_t stringBudget = 1024 * 1024;
    return expandValue(prefab["blueprint"], values, 0, stringBudget);
}

} // namespace Blueprint
