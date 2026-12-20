// Shares the Effects draft, validation and apply path with the legacy editor.
namespace Composer {
using namespace VfxLibraryUI;
using Drafts = std::vector<EffectPresetDraft>;

bool focusCurves = false;

void begin(const std::string& project, Drafts& drafts, int& index, bool& dirty,
           std::string& error) {
    const auto& actors = Game::VfxActors::document().at("actors");
    focusCurves = false;
    std::string copyKey;
    if (requestComposer) {
        focusCurves = std::exchange(requestCurves, false);
        requestComposer = false;
        if (Game::playtestActive() || Game::VfxActors::selection() != composerActor ||
            !actors.contains(composerActor) ||
            actors.at(composerActor).at("preset") != composerPreset) {
            focusCurves = false;
            error = "Actor link changed. Select the actor and choose Edit again.";
            return;
        }
        pending = {project, composerPreset, nullptr};
        if (actors.at(composerActor).at("source") == "builtin") {
            copyKey = composerActor + "/" + composerPreset;
            const auto copy = std::find_if(drafts.begin(), drafts.end(), [&](const auto& draft) {
                return draft.actorCopyKey == copyKey;
            });
            if (copy != drafts.end()) {
                pending.name = copy->name;
            } else {
                for (const auto& item : Game::VfxActors::catalog()) {
                    if (item.at("id") == composerPreset) {
                        pending.preset = item.at("preset");
                        break;
                    }
                }
                if (pending.preset.is_null()) {
                    pending = {};
                    focusCurves = false;
                    error = "Built-in preset unavailable. Choose another effect from the library.";
                    return;
                }
            }
        }
    }
    if (!pending.name.empty()) {
        receive(project, drafts, index, dirty, error);
        if (!error.empty()) {
            focusCurves = false;
        } else {
            auto& draft = drafts.at(index);
            if (!copyKey.empty()) {
                draft.actorCopyKey = copyKey;
            }
            if (focusCurves && draft.actions.empty()) {
                focusCurves = false;
                error = "Add a VFX action to this draft before editing curves.";
            }
        }
    }
    ImGui::BeginDisabled(drafts.size() >= 64);
    if (ImGui::Button("New FX")) {
        std::string name = "NewFX";
        for (int n = 2; std::any_of(drafts.begin(), drafts.end(), [&](const auto& d) {
                return d.name == name;
            }); ++n) {
            name = "NewFX_" + std::to_string(n);
        }
        json group = {{"type", "vfx.spawn"}, {"kind", "layers"}, {"layers", json::array()}};
        drafts.push_back({name, "", {group.dump(2)}});
        index = static_cast<int>(drafts.size()) - 1;
        dirty = true;
    }
    beside("From template        ");
    ImGui::SetNextItemWidth((std::min)(12.f * ImGui::GetFontSize(),
                                       ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##template", "From template")) {
        for (const auto& item : Game::VfxActors::catalog()) {
            const auto name = item.at("id").get<std::string>();
            if (ImGui::Selectable(name.c_str())) {
                pending = {project, name, item.at("preset")};
            }
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    if (dirty) {
        ImGui::TextWrapped("Unsaved project edits are shared with Effects. Save or cancel all.");
    }
}

std::string actorFor(const EffectPresetDraft& preset) {
    const auto& id = Game::VfxActors::selection();
    const auto& actors = Game::VfxActors::document().at("actors");
    if (preset.actions.size() != 1 || !actors.contains(id)) {
        return {};
    }
    const auto& target = actors.at(id);
    const auto name = target.at("preset").get<std::string>();
    const bool matches = target.at("source") == "project" ? name == preset.name :
                         preset.actorCopyKey == id + "/" + name;
    return matches ? id : std::string();
}

void link(const EffectPresetDraft& preset, bool dirty, std::string& error) {
    const auto& id = Game::VfxActors::selection();
    const auto& actors = Game::VfxActors::document().at("actors");
    int count = 0;
    for (const auto& actor : actors) {
        if (actor.at("source") == "project" && actor.at("preset") == preset.name) {
            ++count;
        }
    }
    ImGui::TextWrapped("Project preset %s  /  %d linked actors. Saving affects all users.",
                       preset.name.c_str(), count);
    if (!actors.contains(id)) {
        return;
    }
    const auto& target = actors.at(id);
    ImGui::TextWrapped("Selected %s  /  %s  /  %s", id.c_str(),
                       target.at("source").get_ref<const std::string&>().c_str(),
                       target.at("preset").get_ref<const std::string&>().c_str());
    if (target.at("source") == "project" && target.at("preset") == preset.name) {
        return;
    }
    ImGui::BeginDisabled(dirty || Game::playtestActive());
    if (ImGui::Button("Link saved preset to selected actor")) {
        json output;
        const auto result = rtapi::gameEffectsCommand("actor.update",
            {{"id", id}, {"source", "project"}, {"preset", preset.name}}, output);
        error = result.ok ? "" : result.error;
    }
    ImGui::EndDisabled();
    if (dirty) {
        ImGui::TextWrapped("Save first. The actor keeps its current link until you choose Link.");
    }
}

bool incomplete(const Drafts& drafts) {
    for (const auto& draft : drafts) {
        if (draft.actions.empty()) {
            return true;
        }
        for (const auto& text : draft.actions) {
            const auto action = json::parse(text, nullptr, false);
            if (action.is_object() && action.contains("layers") && action.at("layers").empty()) {
                return true;
            }
        }
    }
    return false;
}
} // namespace Composer
