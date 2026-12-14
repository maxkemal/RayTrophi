#include "UI/TransientVfxUI.h"

#include "Api/RtApiGameEffects.h"
#include "Game/TransientVfx.h"
#include "UI/AuthoringKit.h"
#include "UIContext.h"
#include "scene_data.h"
#include "Camera.h"
#include "imgui.h"

#include <array>
#include <string_view>
#include "Api/RtApiCore.h"

namespace TransientVfxUI {
namespace {
using Json = nlohmann::json;
using Point = std::array<float, 3>;
constexpr const char* kinds[] = {"fire", "smoke", "explosion", "steam", "dust", "flash"};

Point cameraPoint() {
    auto* context = rtapi::boundContext();
    if (context && context->scene.camera) {
        const auto& c = *context->scene.camera;
        const Vec3 p = c.lookfrom + (c.lookat - c.lookfrom).normalize() * 3.f;
        return {p.x, p.y, p.z};
    }
    return {0.f, 1.f, 0.f};
}

bool vectorField(const char* label, Point& value, float limit) {
    ImGui::PushID(label);
    ImGui::TextUnformatted(label);
    bool changed = false;
    if (ImGui::GetContentRegionAvail().x < ImGui::GetFontSize() * 14.f) {
        for (int i = 0; i < 3; ++i) {
            ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 2.f);
            changed |= ImGui::DragFloat(i == 0 ? "X" : i == 1 ? "Y" : "Z",
                                        &value[i], .01f, -limit, limit, "%.3f",
                                        ImGuiSliderFlags_AlwaysClamp);
        }
    } else {
        ImGui::SetNextItemWidth(-1.f);
        changed = ImGui::DragFloat3("##xyz", value.data(), .01f, -limit, limit,
                                    "%.3f", ImGuiSliderFlags_AlwaysClamp);
    }
    ImGui::PopID();
    return changed;
}

bool number(Json& a, const char* key, const char* label, float fallback,
            float low, float high) {
    float f = a.value(key, fallback);
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.f);
    ImGui::PushID(key);
    const bool edited = ImGui::DragFloat("##value", &f, .01f, low, high, "%.3f",
                                         ImGuiSliderFlags_AlwaysClamp);
    ImGui::PopID();
    if (edited) {
        a[key] = f;
        return true;
    }
    return false;
}
} // namespace

bool add(std::vector<std::string>& actions) {
    if (!ImGui::Button("Add VFX action")) {
        return false;
    }
    actions.push_back(Json{{"type", "vfx.spawn"}, {"kind", "fire"},
                           {"position", cameraPoint()}, {"radius", 1.f},
                           {"duration_s", 2.f}}.dump(2));
    return true;
}

bool draw(std::string& text) {
    auto action = Json::parse(text, nullptr, false);
    if (!action.is_object() || !action.contains("type") || action["type"] != "vfx.spawn") {
        return false;
    }
    std::string error;
    if (!Game::TransientVfx::validateAction(action, error)) {
        ImGui::TextWrapped("Check the action JSON below (%s).", error.c_str());
        return false;
    }
    bool changed = false;
    ImGui::TextUnformatted("Transient VFX");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##kind", action["kind"].get_ref<const std::string&>().c_str())) {
        for (const char* kind : kinds) {
            if (ImGui::Selectable(kind, action["kind"] == kind)) {
                if (action["kind"] != kind && std::string_view(kind) == "flash") {
                    const auto flash = Game::TransientVfx::defaults(kind);
                    action["radius"] = flash.radius;
                    action["duration_s"] = flash.duration;
                }
                action["kind"] = kind;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    bool fromEvent = !action.contains("position") || action["position"] == "$position";
    if (ImGui::Checkbox("At event position", &fromEvent)) {
        action["position"] = fromEvent ? Json("$position") : Json(cameraPoint());
        changed = true;
    }
    if (!fromEvent) {
        auto p = action["position"].get<Point>();
        if (vectorField("Center (m)", p, 1.e6f)) {
            action["position"] = p;
            changed = true;
        }
        if (ImGui::Button("Place 3 m ahead")) {
            action["position"] = cameraPoint();
            changed = true;
        }
    } else {
        ImGui::TextWrapped("Preview uses a point 3 m ahead of the camera.");
    }
    auto offset = action.value("offset", Point{});
    auto wind = action.value("wind", Point{});
    if (vectorField("Offset (m)", offset, 1000.f)) {
        action["offset"] = offset;
        changed = true;
    }
    const bool flash = action["kind"] == "flash";
    if (vectorField(flash ? "Preview axis" : "Wind (m/s)", wind, 100.f)) {
        action["wind"] = wind;
        changed = true;
    }
    const auto preset = Game::TransientVfx::defaults(action["kind"].get<std::string>());
    changed |= number(action, "radius", "Radius (m)", preset.radius, .05f, 50.f);
    changed |= number(action, "duration_s", "Duration (s)", preset.duration, .05f, 60.f);
    changed |= number(action, "delay_s", "Delay (s)", 0.f, 0.f, 30.f);
    changed |= number(action, "light_gain", "Surface light", preset.lightGain, 0.f, 4.f);
    int count = action.value("particles", static_cast<int>(preset.particles));
    ImGui::TextUnformatted("Particles");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::DragInt("##particles", &count, 1.f, 0, 96, "%d", ImGuiSliderFlags_AlwaysClamp)) {
        action["particles"] = count;
        changed = true;
    }
    const auto quality = action.value("quality", std::string("auto"));
    ImGui::TextUnformatted("Quality");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##quality", quality.c_str())) {
        for (const char* option : {"auto", "low", "high"}) {
            if (ImGui::Selectable(option, quality == option)) {
                action["quality"] = option;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    bool response = action.value("physics_response", false);
    auto* storage = ImGui::GetStateStorage();
    const auto inputId = ImGui::GetID("##vfxInput");
    const auto modeId = ImGui::GetID("##vfxMode");
    float magnitude = storage->GetFloat(inputId, 12.f);
    bool fracture = storage->GetBool(modeId);
    if (ImGui::Checkbox("Physics response", &response)) {
        action["physics_response"] = response;
        changed = true;
    }
    if (response) {
        ImGui::TextWrapped("Use physics.impact (N s) or fracture.broken (m/s) in Rules.");
        changed |= number(action, "min_impact", "Minimum impact", 0.f, 0.f, 100000.f);
        if (ImGui::Checkbox("Preview fracture", &fracture)) {
            storage->SetBool(modeId, fracture);
        }
        ImGui::TextUnformatted(fracture ? "Test speed (m/s)" : "Test impulse (N s)");
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::DragFloat("##impactTest", &magnitude, .1f, 0.f, 100000.f, "%.2f",
                             ImGuiSliderFlags_AlwaysClamp)) {
            storage->SetFloat(inputId, magnitude);
        }
        if (magnitude < action.value("min_impact", 0.f)) {
            ImGui::TextWrapped("Below threshold. Increase the test value to see the effect.");
        }
    }
    if (ImGui::Button("Reset VFX options")) {
        for (const char* key : {"light_gain", "particles", "quality",
                                "physics_response", "min_impact"}) {
            action.erase(key);
        }
        response = false;
        changed = true;
    }
    int seed = action.value("seed", 1);
    ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 4.f);
    if (ImGui::DragInt("Seed", &seed, 1.f, 0, 16777215, "%d", ImGuiSliderFlags_AlwaysClamp)) {
        action["seed"] = seed;
        changed = true;
    }
    if (changed) {
        text = action.dump(2);
    }
    static std::string issue;
    static ImGuiID last = 0;
    const auto id = ImGui::GetID("##vfxFeedback");
    const bool preview = ImGui::Button("Preview");
    if (ImGui::GetContentRegionAvail().x > ImGui::GetFontSize() * 16.f) {
        ImGui::SameLine();
    }
    const bool stop = ImGui::Button("Stop preview");
    if (preview || stop) {
        Json config = {{"action", action}};
        if (response) {
            config["event"] = {{"type", fracture ? "fracture.broken" : "physics.impact"},
                               {"value", magnitude}, {"position", cameraPoint()}};
        } else if (fromEvent) {
            config["action"]["position"] = cameraPoint();
        }
        Json output;
        const auto result = rtapi::gameEffectsCommand(
            preview ? "preview" : "stop_preview", config, output);
        issue = result.ok ? std::string() : result.error;
        last = id;
    }
    if (last == id) {
        const auto stats = Game::TransientVfx::status();
        const auto message = issue.empty() ? stats.value("issue", std::string()) : issue;
        if (!message.empty()) {
            UI::Authoring::validationBanner(UI::Authoring::Severity::Error, message.c_str());
        }
        ImGui::TextWrapped("Raster VFX active %zu   Field %llu KiB", stats["active"].size(),
                           stats["gpu_bytes"].get<unsigned long long>() / 1024);
        ImGui::TextWrapped("Lights %u   Particles %u   Max steps %u",
                           stats["draw_lights"].get<unsigned>(),
                           stats["draw_particles"].get<unsigned>(),
                           stats["peak_steps"].get<unsigned>());
    }
    ImGui::TextWrapped("Preview in RayFusion. Apply commits the draft to the project.");
    return changed;
}
} // namespace TransientVfxUI
