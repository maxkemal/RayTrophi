#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcPropertyKeysEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

// anim.list_keyable and anim.*_property_key(s); false when the method is another one.
bool dispatchPropertyKeysIpc(const std::string& method, const nlohmann::json& params,
                             const RtIpcPropertyKeysEnqueue& enqueue, nlohmann::json& output);
