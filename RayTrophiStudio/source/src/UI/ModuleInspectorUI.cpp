#include "UI/ModuleInspectorUI.h"

#include "Api/RtApi.h"
#include "Api/RtApiGame.h"
#include "MaterialManager.h"
#include "UI/AuthoringKit.h"
#include "json.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <utility>

namespace ModuleInspectorUI {
namespace {

using json = nlohmann::json;

struct Draft {
    json base;
    json values;
    std::string error;
};

std::map<std::string, Draft> drafts;
json status;
std::uint64_t scene_generation = 0;
double next_refresh = 0.0;

void apply(const std::string &id, Draft &draft) {
    // Re-read on Apply so an IPC edit or undo since the last refresh is visible.
    json latest;
    const auto read = rtapi::gameSessionCommand("module_inspector.status", json::object(), latest);
    if (!read.ok) {
        draft.error = read.error;
        return;
    }
    for (const auto &module : latest.at("modules")) {
        if (module.at("id").get_ref<const std::string &>() != id ||
            !module.at("available").get<bool>()) {
            continue;
        }
        if (module.at("values") != draft.base) {
            draft.error = "Settings changed since editing began. Discard the draft and retry.";
            next_refresh = 0.0;
            return;
        }
        json patch = json::object();
        for (const auto &[key, value] : draft.values.items()) {
            if (value != draft.base.at(key)) {
                patch[key] = value;
            }
        }
        json result;
        const auto written = rtapi::gameSessionCommand("module_inspector.configure",
            {{"module", id}, {"values", std::move(patch)}}, result);
        if (written.ok) {
            draft = {draft.values, draft.values, {}};
            next_refresh = 0.0;
        } else {
            draft.error = written.error;
        }
        return;
    }
    draft.error = "This module is unavailable. Enable or prepare it to edit settings.";
    next_refresh = 0.0;
}

void drawModule(const json &module) {
    const auto id = module.at("id").get<std::string>();
    const auto label = module.at("label").get<std::string>();
    UI::Authoring::CardOptions options;
    if (!UI::Authoring::beginCard(id.c_str(), label.c_str(), options)) {
        return;
    }
    ImGui::PushID(id.c_str());
    if (!module.at("available").get<bool>()) {
        drafts.erase(id);
        ImGui::TextWrapped("%s", module.at("message").get_ref<const std::string &>().c_str());
    } else {
        const auto &live = module.at("values");
        auto &draft = drafts[id];
        if (draft.values == draft.base) {
            draft = {live, live, {}};
        }
        for (const auto &field : module.at("fields")) {
            const auto &key = field.at("id").get_ref<const std::string &>();
            const auto &name = field.at("label").get_ref<const std::string &>();
            const auto &description = field.at("description").get_ref<const std::string &>();
            UI::Authoring::FieldMeta meta;
            meta.tooltip = description.c_str();
            meta.modified = draft.values.at(key) != draft.base.at(key);
            bool value = draft.values.at(key).get<bool>();
            if (UI::Authoring::checkboxRow(key.c_str(), name.c_str(), &value, meta)) {
                draft.values[key] = value;
            }
        }
        const bool dirty = draft.values != draft.base;
        const bool stale = draft.base != live;
        if (stale) {
            UI::Authoring::validationBanner(UI::Authoring::Severity::Warning,
                                            "Settings changed. Discard the draft and retry.");
        } else if (!draft.error.empty()) {
            UI::Authoring::validationBanner(UI::Authoring::Severity::Error, draft.error.c_str());
        }
        ImGui::BeginDisabled(!dirty || stale);
        if (ImGui::Button("Apply")) {
            apply(id, draft);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!dirty);
        if (ImGui::Button("Discard")) {
            draft = {live, live, {}};
        }
        ImGui::EndDisabled();
    }
    ImGui::PopID();
    UI::Authoring::endCard();
}

} // namespace

void draw() {
    // The material registry generation advances on every open and New Project.
    const auto generation = MaterialManager::getInstance().generation();
    if (scene_generation != generation) {
        scene_generation = generation;
        drafts.clear();
        status = nullptr;
        next_refresh = 0.0;
    }
    if (ImGui::GetTime() >= next_refresh) {
        next_refresh = ImGui::GetTime() + 0.25;
        json current;
        if (rtapi::gameSessionCommand("module_inspector.status", json::object(), current).ok) {
            status = std::move(current);
            std::erase_if(drafts, [](const auto &entry) {
                for (const auto &module : status.at("modules")) {
                    if (module.at("id").get_ref<const std::string &>() == entry.first &&
                        module.at("available").get<bool>()) {
                        return false;
                    }
                }
                return true;
            });
        }
    }
    if (status.is_object()) {
        for (const auto &module : status.at("modules")) {
            drawModule(module);
        }
    }
}

} // namespace ModuleInspectorUI
