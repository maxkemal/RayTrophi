#include "UI/WearUI.h"

#include "Api/RtApiWear.h"
#include "PerfProfile.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "imgui.h"
#include "scene_ui.h"
#include "ui_modern.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <string>
#include <vector>

namespace WearUI {
namespace {

using json = nlohmann::json;

struct Panel {
    std::string object;
    const void* geometry = nullptr;
    size_t vertices = 0, indices = 0;
    double checked = -1;
    uint64_t wears = 0, shapes = 0; // revisions at the last look
    int state = 0;
    json settings;
    std::string message;
    bool failed = false;
    bool replace = false; // the last change was refused because it would lose handwork

    std::shared_ptr<rtapi::WearJob> job;
    std::future<rtapi::Result> work;
};
Panel panel;

const json& presets() {
    static const json value = [] {
        json out;
        (void)rtapi::wearPresets(out);
        return out;
    }();
    return value;
}

void say(const rtapi::Result& r, std::string good) {
    panel.failed = !r.ok;
    panel.message = r.ok ? std::move(good) : r.error;
    panel.replace = !r.ok && r.error.find("overwrite=true") != std::string::npos;
    if (panel.replace) panel.message = panel.message.substr(0, panel.message.find("; pass")) + ".";
}

void begin(bool overwrite) {
    json request = panel.settings, out;
    request["object"] = panel.object;
    request["overwrite"] = overwrite;
    const rtapi::Result r = rtapi::wearPrepare(request, panel.job, out);
    if (!r.ok) {
        panel.job.reset();
        say(r, {});
        return;
    }
    panel.message.clear();
    panel.replace = false;
    panel.work = std::async(std::launch::async, [job = panel.job] { return rtapi::wearCompute(*job); });
}

// The heavy part runs beside the window; the result is put into the scene here.
void finish() {
    if (!panel.work.valid() || panel.work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    rtapi::Result r = panel.work.get();
    json out;
    if (r.ok) r = rtapi::wearCommit(*panel.job, out);
    panel.job.reset();
    std::string text;
    if (r.ok) {
        text = out["triangles"].dump() + " triangles, " + out["chips"].dump() + " chips, " + out["dents"].dump() + " dents";
        if (out.contains("warnings"))
            for (const json& w : out["warnings"]) text += "\n" + w.get<std::string>();
    }
    say(r, std::move(text));
    panel.checked = -1;
}

void read(UIContext& ctx, const std::string& object) {
    const auto* mesh = object.empty() ? nullptr : dynamic_cast<const TriangleMesh*>(ctx.selection.selected.object.get());
    if (!mesh && !object.empty() && ctx.selection.selected.object) mesh = ctx.selection.selected.object->parentMesh.get();
    const DNA::GeometryDetail* g = mesh ? mesh->geometry.get() : nullptr;
    const size_t vertices = g ? g->get_vertex_count() : 0, indices = g ? g->indices.size() : 0;
    const double now = ImGui::GetTime();
    const bool other = object != panel.object;
    if (!other && g == panel.geometry && vertices == panel.vertices && indices == panel.indices && (now < panel.checked + 0.5 || ImGui::IsAnyItemActive()) && panel.checked >= 0) return;
    // Looking reads the whole mesh. A large one waits until something has changed, or the window
    // would stop twice a second for as long as the object is selected.
    const uint64_t wears = rtapi::wearRevision(), shapes = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (!other && g == panel.geometry && vertices == panel.vertices && indices == panel.indices && panel.checked >= 0 && vertices > 100000 &&
        wears == panel.wears && shapes == panel.shapes) return;
    RTPERF_SCOPE("ui.wear_panel.read");
    panel.wears = wears;
    panel.shapes = shapes;
    if (other) panel.message.clear(), panel.replace = false;
    panel.object = object;
    panel.geometry = g;
    panel.vertices = vertices;
    panel.indices = indices;
    panel.checked = now;
    const int before = panel.state;
    json settings;
    panel.state = object.empty() ? 0 : rtapi::wearState(object, &settings);
    if (panel.state) {
        // Settings that wait to be confirmed are not taken back.
        if (!panel.replace) panel.settings = std::move(settings);
    } else if (other || before || panel.settings.is_null()) {
        panel.settings = presets()["defaults"];
    }
}

// True when the value was changed and let go.
bool slider(const char* key, const char* label, const char* tip) {
    const json& range = presets()["limits"][key];
    float value = panel.settings[key].get<float>();
    if (ImGui::SliderFloat(label, &value, range[0].get<float>(), range[1].get<float>(), "%.2f", ImGuiSliderFlags_AlwaysClamp)) panel.settings[key] = value;
    const bool done = ImGui::IsItemDeactivatedAfterEdit();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
    return done;
}

} // namespace

void draw(UIContext& ctx) {
    finish();
    const SelectableItem& s = ctx.selection.selected;
    const std::string object = s.type == SelectableType::Object && s.object ? s.object->getNodeName() : std::string();
    const bool busy = panel.work.valid();
    if (!busy) read(ctx, object);
    if (object.empty() || !UIWidgets::BeginSection("Wear", ImVec4(0.72f, 0.84f, 1.0f, 1.0f), false)) return;
    ImGui::PushID("Wear");
    if (busy && panel.object != object) {
        ImGui::TextWrapped("Working on %s...", panel.object.c_str());
        ImGui::PopID();
        UIWidgets::EndSection();
        return;
    }

    ImGui::BeginDisabled(busy);
    bool changed = false;
    static const std::vector<std::pair<const char*, const char*>> kNames = {
        {"auto", "By Material"}, {"painted_metal", "Painted Metal"}, {"bare_metal", "Bare Metal"}, {"brass", "Brass and Copper"}, {"wood", "Wood"}, {"stone", "Stone"},
        {"plastic", "Plastic"}, {"ceramic", "Ceramic"}, {"leather", "Leather"}, {"fabric", "Fabric"}, {"glass", "Glass"}};
    const std::string preset = panel.settings["preset"].get<std::string>();
    const char* shown = preset.c_str();
    for (const auto& [id, label] : kNames)
        if (preset == id) shown = label;
    if (ImGui::BeginCombo("Surface", shown)) {
        for (const auto& [id, label] : kNames)
            if (ImGui::Selectable(label, preset == id) && preset != id) panel.settings["preset"] = id, changed = true;
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("What lies under the surface and how it breaks.\nBy Material looks at the color, metal and roughness of each material, and at its textures.");
    changed |= slider("amount", "Age", "0 is new, 1 is very old. Scales everything below.");
    if (ImGui::TreeNode("Details")) {
        changed |= slider("edges", "Worn Edges", "Outside edges lose their paint or finish.");
        changed |= slider("scratches", "Scratches", "Thin lines across the surface.");
        changed |= slider("rust", "Rust", "Only on metal presets.");
        changed |= slider("dirt", "Dirt", "Gathers in corners and near the ground.");
        changed |= slider("dust", "Dust", "Lies on surfaces that face up.");
        changed |= slider("stains", "Stains", "Large faded patches and marks that run down.");
        changed |= slider("relief", "Relief", "Depth of the painted detail in the normal map.");
        ImGui::Separator();
        changed |= slider("chips", "Chipped Edges", "Breaks pieces off the edges of the mesh.\nNeeds a closed mesh without textures of its own.");
        changed |= slider("dents", "Dents", "Presses dents into the mesh.");
        changed |= slider("size", "Size", "Of chips, dents, worn borders and scratches.");
        ImGui::Separator();
        static constexpr int kSizes[] = {0, 256, 512, 1024, 2048, 4096};
        const int size = panel.settings["resolution"].get<int>();
        if (ImGui::BeginCombo("Texture Size", size ? std::to_string(size).c_str() : "Automatic")) {
            for (const int k : kSizes)
                if (ImGui::Selectable(k ? std::to_string(k).c_str() : "Automatic", k == size) && k != size) panel.settings["resolution"] = k, changed = true;
            ImGui::EndCombo();
        }
        bool separate = panel.settings["separate_layers"].get<bool>();
        if (ImGui::Checkbox("One Layer per Effect", &separate)) panel.settings["separate_layers"] = separate, changed = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Shows edges, rust, dirt and the others separately in Mesh Paint. Uses more memory.");
        ImGui::TreePop();
    }
    if (UIWidgets::SecondaryButton("New Pattern")) {
        panel.settings["seed"] = (panel.settings["seed"].get<uint32_t>() + 1) % 1000000;
        changed = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The same age with other scratches, chips and stains.");
    ImGui::SameLine();
    if (panel.state) {
        if (UIWidgets::SecondaryButton("Remove Wear")) {
            json out;
            say(rtapi::wearClear(panel.object, false, out), {});
            panel.checked = -1;
            if (panel.replace) panel.message += " Undo or hide those layers in Mesh Paint, or run wear.clear with overwrite.";
            panel.replace = false;
        }
    } else if (UIWidgets::SecondaryButton("Apply Wear")) {
        begin(false);
    }
    ImGui::EndDisabled();

    if (busy) {
        ImGui::TextUnformatted("Working...");
    } else {
        // A worn object follows its settings; a new one waits for the button.
        if (changed && panel.state) begin(false);
        if (panel.state == 2 && panel.message.empty()) ImGui::TextWrapped("This object was edited after it was worn.");
        if (!panel.message.empty()) {
            if (panel.failed) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.6f, 0.6f, 1.0f));
            ImGui::TextWrapped("%s", panel.message.c_str());
            if (panel.failed) ImGui::PopStyleColor();
        }
        if (panel.replace && UIWidgets::SecondaryButton("Replace Anyway")) begin(true);
    }
    ImGui::PopID();
    UIWidgets::EndSection();
}

} // namespace WearUI
