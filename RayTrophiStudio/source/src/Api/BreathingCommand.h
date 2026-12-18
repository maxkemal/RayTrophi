#pragma once

#include "../Game/BreathingProfile.h"
#include "Game/GameDesign.h"
#include "Game/GameDesignEditCommand.h"
#include "Game/GameRuntime.h"
#include "RtApiInternal.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#endif

namespace rtapi::BreathingCommand {
using Json = nlohmann::json;

inline bool listens(const Json& condition) {
    if (condition.value("event", "") == "character.breath") {
        const auto target = condition.value("target", "");
        return target.empty() || target == "player";
    }
    if (condition.contains("conditions")) {
        for (const auto& child : condition.at("conditions")) {
            if (listens(child)) {
                return true;
            }
        }
    }
    return false;
}

inline Json soundAction() {
    for (const auto& rule : Game::authoredRulesV2()) {
        if (rule.contains("when") && listens(rule.at("when"))) {
            for (const auto& action : rule.at("actions")) {
                if (action.value("type", "") == "audio.cue") {
                    return action;
                }
            }
        }
    }
    return nullptr;
}

#ifndef RT_PLAYER
// Supply missing bindings once. Existing authored rules own their own mix and effects.
inline void supplyBindings(Json& state) {
    auto& rules = state["rules"];
    auto& cues = state["cues"];
    bool sound = false;
    bool vapor = false;
    for (const auto& rule : rules) {
        if (!rule.contains("when") || !listens(rule.at("when"))) {
            continue;
        }
        for (const auto& action : rule.at("actions")) {
            const auto type = action.value("type", "");
            sound |= type == "audio.cue" || type == "audio.play";
            vapor |= type == "vfx.spawn" || type == "effect.play";
        }
    }
    Json when = {{"type", "event"}, {"event", "character.breath"}, {"target", "player"}};
    if (!sound) {
        const std::string id = "character.exhale";
        const auto cue = std::find_if(cues.begin(), cues.end(), [](const Json& item) {
            return item.value("preset", "") == "breath";
        });
        const std::string selected = cue == cues.end() ? id : cue->at("id").get<std::string>();
        if (cue == cues.end()) {
            cues.push_back({{"id", id}, {"preset", "breath"}, {"variants", 3},
                            {"duration_seconds", .9}, {"gain", .54}, {"brightness", .36},
                            {"min_distance", 2.}, {"max_distance", 12.}, {"seed", 3157}});
        }
        const Json action = {{"type", "audio.cue"}, {"id", selected}, {"gain", .2}};
        rules.push_back({{"id", "character-exhale"}, {"when", when},
                         {"actions", Json::array({action})}});
    }
    if (!vapor) {
        when["other"] = "cold";
        const Json action = {{"type", "vfx.spawn"}, {"kind", "steam"},
                             {"position", "$position"}, {"radius", .095}, {"duration_s", .64},
                             {"quality", "low"}, {"wind", {0., .12, 0.}}, {"light_gain", 0.}};
        rules.push_back({{"id", "character-condensation"}, {"when", when},
                         {"actions", Json::array({action})}});
    }
}

// History owns only the rows created by this edit. Other audio or rule edits
// made between Apply and Undo must survive.
inline bool mergeRows(Json& rows, const Json& additions, bool install, std::string& error) {
    for (const auto& item : additions) {
        const auto found = std::find_if(rows.begin(), rows.end(), [&](const Json& row) {
            return row.contains("id") && row.at("id") == item.at("id");
        });
        if (found != rows.end() && *found != item) {
            error = "Breathing binding ID already in use: " + item.at("id").get<std::string>();
            return false;
        }
        if (install && found == rows.end()) {
            rows.push_back(item);
        } else if (!install && found != rows.end()) {
            rows.erase(found);
        }
    }
    return true;
}

inline bool applyProfileEdit(const Json& state, std::string& error) {
    if (!g_ctx || Game::modulesSetupPending() || Game::playtestActive()) {
        error = "Finish loading and stop Playtest before editing breathing";
        return false;
    }
    Game::Breath::Profile next;
    if (!next.patch(state.at("profile"), error)) {
        return false;
    }
    const bool install = state.at("install").get<bool>();
    auto cues = Game::authoredAudioCues();
    auto rules = Game::authoredRulesV2();
    if (!mergeRows(cues, state.at("cues"), install, error) ||
        !mergeRows(rules, state.at("rules"), install, error)) {
        return false;
    }
    const bool changeAudio = cues != Game::authoredAudioCues();
    const auto previous = Game::authoredAudioCues();
    if (changeAudio && !Game::setAuthoredAudioCues(g_ctx->scene, cues, error)) {
        return false;
    }
    if (rules != Game::authoredRulesV2() && !Game::setAuthoredRulesV2(rules, error)) {
        std::string issue;
        if (changeAudio && !Game::setAuthoredAudioCues(g_ctx->scene, previous, issue)) {
            error += " Audio rollback failed: " + issue;
        }
        return false;
    }
    Game::Breath::saved = next;
    Game::Breath::configured = state.at("configured").get<bool>();
    ProjectManager::getInstance().markModified();
    return true;
}
#endif

inline Result command(const std::string& operation, const Json& config, Json& output) {
    if (operation == "breathing.preview") {
        if (!config.is_object() || config.size() != 2 || !config.contains("effort") ||
            !config.at("effort").is_number() || !config.contains("profile")) {
            return Result::fail("Provide profile and effort for the breathing preview");
        }
        auto profile = Game::Breath::effective();
        std::string error;
        if (!profile.patch(config.at("profile"), error)) {
            return Result::fail(error);
        }
        const float effort = config.at("effort").get<float>();
        if (!std::isfinite(effort) || effort < 0.f || effort > 1.f) {
            return Result::fail("Preview effort must be between 0 and 1");
        }
        const auto cue = soundAction();
        const auto& scene = g_ctx->scene;
        if (cue.is_null() || !scene.audio || !scene.camera) {
            return Result::fail("Apply breathing with a prepared audio cue and a scene camera");
        }
        const auto& eye = scene.camera->lookfrom;
        const auto mix = profile.sample(effort, 0.f);
        if (mix.gain <= 0.f) {
            return Result::fail("Raise the breathing level to hear the preview");
        }
        output = scene.audio->invoke("cue_play", {
            {"id", cue.at("id")}, {"position", {eye.x, eye.y, eye.z}},
            {"gain", (std::min)(4.f, cue.value("gain", 1.f) * mix.gain)},
            {"pitch", std::clamp(cue.value("pitch", 1.f) * mix.pitch, .25f, 4.f)}});
        return output.value("played", false) ? Result::success()
            : Result::fail(output.value("reason", std::string("Breath preview failed")));
    }
    if (operation == "breathing.configure") {
#ifdef RT_PLAYER
        return Result::fail("Edit breathing in Studio");
#else
        auto profile = Game::Breath::effective();
        std::string error;
        if (config.empty() || !profile.patch(config, error)) {
            return Result::fail(error.empty() ? "Provide breathing settings" : error);
        }
        Json before = {{"profile", Game::Breath::effective().json()},
                       {"configured", Game::Breath::configured},
                       {"rules", Game::authoredRulesV2()}, {"cues", Game::authoredAudioCues()}};
        auto after = before;
        after["profile"] = profile.json();
        after["configured"] = true;
        if (profile.enabled) {
            supplyBindings(after);
        }
        if (after != before) {
            for (const auto* key : {"rules", "cues"}) {
                auto& rows = after[key];
                rows.erase(rows.begin(), rows.begin() + before[key].size());
                before[key] = rows;
            }
            before["install"] = false;
            after["install"] = true;
            if (!applyProfileEdit(after, error)) {
                return Result::fail(error);
            }
            Game::recordDesignEdit(g_history, "Edit player breathing", std::move(before),
                                   std::move(after), applyProfileEdit);
        }
#endif
    } else if (!config.is_object() || !config.empty()) {
        return Result::fail("breathing.status takes no settings");
    }
    output = {{"configured", Game::Breath::configured},
              {"profile", Game::Breath::effective().json()}};
    return Result::success();
}
} // namespace rtapi::BreathingCommand
