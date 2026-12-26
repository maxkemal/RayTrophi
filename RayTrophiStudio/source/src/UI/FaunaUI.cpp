#include "Api/RtApiFauna.h"
#include "../Fauna/BirdSceneFeed.h"
#include "../Fauna/FishSceneFeed.h"
#include "imgui.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace AppRuntime {
namespace {
using Json = nlohmann::json;

const Json* objectField(const Json& row, const char* name) {
    if (!row.is_object()) return nullptr;
    const auto it = row.find(name);
    return it != row.end() && it->is_object() ? &*it : nullptr;
}
const Json* arrayField(const Json& row, const char* name) {
    if (!row.is_object()) return nullptr;
    const auto it = row.find(name);
    return it != row.end() && it->is_array() ? &*it : nullptr;
}
const Json* stringField(const Json& row, const char* name) {
    if (!row.is_object()) return nullptr;
    const auto it = row.find(name);
    return it != row.end() && it->is_string() ? &*it : nullptr;
}
const Json* numberField(const Json& row, const char* name) {
    if (!row.is_object()) return nullptr;
    const auto it = row.find(name);
    return it != row.end() && it->is_number() && std::isfinite(it->get<double>()) ? &*it : nullptr;
}
void showError(const Json& replies, const char* key) {
    if (const auto* value = stringField(replies, key))
        ImGui::TextWrapped("%s", value->get_ref<const std::string&>().c_str());
}
void showUnknown(const Json& row, const char* key) {
    const auto* names = arrayField(row, key);
    if (!names) return;
    for (const auto& name : *names) {
        if (name.is_string()) ImGui::TextWrapped("Unknown %s: %s", std::string(key) == "unknown_channels" ? "channel" : "attractor",
            name.get_ref<const std::string&>().c_str());
        else ImGui::TextWrapped("Unknown entry in %s", key);
    }
}

void pollInsects(Json& replies, double now, const std::array<float, 3>& at) {
    const auto* last = numberField(replies, "last");
    if (last && now >= last->get<double>() && now - last->get<double>() < 0.25) return;
    const auto* next = numberField(replies, "next");
    const unsigned index = next && next->is_number_unsigned() ? next->get<unsigned>() % 4 : 0;
    replies["last"] = now;
    replies["next"] = (index + 1u) % 4u;
    Json data;
    rtapi::Result result;
    switch (index) {
        case 0: result = rtapi::faunaGet(data); break;
        case 1: result = rtapi::faunaSpecies(data); break;
        case 2: result = rtapi::faunaSample({{"at", at}}, data); break;
        default: result = rtapi::faunaStatus(data); break;
    }
    const char* names[] = {"settings", "species", "sample", "status"};
    if (result && data.is_object()) {
        replies[names[index]] = std::move(data);
        replies.erase(std::string(names[index]) + "_error");
    } else {
        replies.erase(names[index]);
        replies[std::string(names[index]) + "_error"] = result ? "Invalid response" : result.error;
    }
}
void setInsects(Json& replies, const Json& patch) {
    Json updated;
    const auto result = rtapi::faunaSet(patch, updated);
    if (!result || !updated.is_object()) {
        replies["set_error"] = result ? "Invalid fauna.set response" : result.error;
        return;
    }
    replies.erase("set_error");
    replies["settings"] = std::move(updated);
}
bool slider(const char* id, const char* label, const Json& settings, const char* key,
            float low, float high, Json& patch, const char* format = "%.2f") {
    const auto* value = numberField(settings, key);
    if (!value) {
        ImGui::TextWrapped("%s is unavailable", key);
        return false;
    }
    float current = value->get<float>();
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.0f);
    if (!ImGui::SliderFloat(id, &current, low, high, format)) return false;
    patch[key] = current;
    return true;
}
bool integerSlider(const Json& settings, const char* key, const char* label, int low, int high,
                   Json& patch, const char* id) {
    const auto* value = numberField(settings, key);
    if (!value || !value->is_number_integer()) {
        ImGui::TextWrapped("%s is unavailable", key);
        return false;
    }
    int current = value->get<int>();
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.0f);
    if (!ImGui::SliderInt(id, &current, low, high)) return false;
    patch[key] = current;
    return true;
}
void seedInput(const Json& settings, const char* id, Json& patch) {
    const auto* value = numberField(settings, "seed");
    if (!value || !value->is_number_integer() || value->get<double>() < 0.0) {
        ImGui::TextWrapped("seed is unavailable");
        return;
    }
    uint64_t seed = value->get<uint64_t>();
    ImGui::TextUnformatted("Seed");
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::InputScalar(id, ImGuiDataType_U64, &seed)) patch["seed"] = seed;
}

void drawWhy(const Json& replies) {
    showError(replies, "sample_error");
    const auto* sample = objectField(replies, "sample");
    if (!sample) return;
    ImGui::SeparatorText("Why is a species absent?");
    const auto* rows = arrayField(*sample, "species");
    if (!rows) {
        ImGui::TextWrapped("sample.species is unavailable");
        return;
    }
    for (const auto& row : *rows) {
        const auto* id = stringField(row, "id");
        const auto* reason = stringField(row, "reason");
        const auto* total = numberField(row, "total");
        if (!id || !reason || !total) {
            ImGui::TextWrapped("Incomplete species sample row");
            continue;
        }
        ImGui::TextWrapped("%s — %s (%.0f%%)", id->get_ref<const std::string&>().c_str(),
            reason->get_ref<const std::string&>().c_str(), total->get<double>() * 100.0);
        showUnknown(row, "unknown_channels");
        showUnknown(row, "unknown_attractors");
    }
}

void drawInsects(double now, const std::array<float, 3>& at, Json& replies) {
    pollInsects(replies, now, at);
    const auto* settings = objectField(replies, "settings");
    if (!settings) {
        showError(replies, "settings_error");
        return;
    }
    Json patch = Json::object();
    const auto enabledIt = settings->find("enabled");
    if (enabledIt != settings->end() && enabledIt->is_boolean()) {
        bool enabled = enabledIt->get<bool>();
        if (ImGui::Checkbox("Enable insects", &enabled)) patch["enabled"] = enabled;
    } else ImGui::TextWrapped("enabled is unavailable");
    slider("##insect_density", "Density", *settings, "density", 0.0f, 4.0f, patch);
    slider("##insect_radius", "Active radius (m)", *settings, "ring_m", 1.0f, 200.0f,
           patch, "%.1f m");
    integerSlider(*settings, "max_individuals", "Individual limit", 0, 5000, patch,
                  "##insect_limit");
    seedInput(*settings, "##insect_seed", patch);
    const auto* catalog = objectField(replies, "species");
    const auto* list = catalog ? arrayField(*catalog, "species") : nullptr;
    if (list) {
        ImGui::SeparatorText("Species");
        const auto* flags = objectField(*settings, "species");
        for (const auto& row : *list) {
            const auto* id = stringField(row, "id");
            const auto* name = stringField(row, "name");
            if (!id || !name || !flags) {
                ImGui::TextWrapped("Incomplete species definition");
                continue;
            }
            const auto it = flags->find(id->get_ref<const std::string&>());
            if (it == flags->end() || !it->is_boolean()) {
                ImGui::TextWrapped("Species %s has no enabled flag",
                    id->get_ref<const std::string&>().c_str());
                continue;
            }
            bool value = it->get<bool>();
            ImGui::PushID(id->get_ref<const std::string&>().c_str());
            if (ImGui::Checkbox(name->get_ref<const std::string&>().c_str(), &value)) {
                // Only write the edited species. Other flags may have changed via IPC.
                patch["species"][id->get_ref<const std::string&>()] = value;
            }
            ImGui::PopID();
        }
    }
    if (!patch.empty()) setInsects(replies, patch);
    showError(replies, "species_error");
    showError(replies, "set_error");
    drawWhy(replies);
}

void drawBirds(Json& replies) {
    Json settings;
    const auto result = Fauna::birdGet(settings);
    if (!result || !settings.is_object()) {
        ImGui::TextWrapped("Bird settings: %s", result ? "invalid response" : result.error.c_str());
        return;
    }
    Json patch = Json::object();
    bool enabled = settings.value("enabled", false);
    if (ImGui::Checkbox("Enable birds", &enabled)) patch["enabled"] = enabled;
    slider("##bird_density", "Density", settings, "density", 0.0f, 10.0f, patch);
    slider("##bird_radius", "Active radius (m)", settings, "active_radius_m", 10.0f, 5000.0f,
           patch, "%.0f m");
    integerSlider(settings, "max_birds", "Bird limit", 0, 2000, patch, "##bird_limit");
    seedInput(settings, "##bird_seed", patch);
    if (!patch.empty()) {
        Json updated;
        const auto setResult = Fauna::birdSet(patch, updated);
        if (!setResult) replies["bird_error"] = setResult.error;
        else replies.erase("bird_error");
    }
    showError(replies, "bird_error");
    Json status;
    if (Fauna::birdStatus(status) && status.is_object()) {
        ImGui::SeparatorText("Bird diagnostics");
        ImGui::TextWrapped("Flying %u, perched %u, ground %u", status.value("flying", 0u),
                    status.value("perched", 0u), status.value("on_ground", 0u));
        ImGui::TextWrapped("Perches %zu, simulation steps %llu", status.value("perches", size_t(0)),
                    static_cast<unsigned long long>(status.value("steps", uint64_t(0))));
    }
}

void drawFish(Json& replies) {
    Json settings;
    const auto result = Fauna::fishGet(settings);
    if (!result || !settings.is_object()) {
        ImGui::TextWrapped("Fish settings: %s", result ? "invalid response" : result.error.c_str());
        return;
    }
    Json patch = Json::object();
    bool enabled = settings.value("enabled", false);
    if (ImGui::Checkbox("Enable fish", &enabled)) patch["enabled"] = enabled;
    slider("##fish_density", "Density", settings, "density", 0.0f, 50.0f, patch);
    integerSlider(settings, "max_fish", "Fish limit", 0, 2000, patch, "##fish_limit");
    seedInput(settings, "##fish_seed", patch);
    if (!patch.empty()) {
        Json updated;
        const auto setResult = Fauna::fishSet(patch, updated);
        if (!setResult) replies["fish_error"] = setResult.error;
        else replies.erase("fish_error");
    }
    showError(replies, "fish_error");
    Json status;
    if (Fauna::fishStatus(status) && status.is_object()) {
        ImGui::SeparatorText("Fish diagnostics");
        ImGui::TextWrapped("Nearby %u, schooling %u, resting %u, fleeing %u", status.value("total", 0u),
                    status.value("schooling", 0u), status.value("resting", 0u),
                    status.value("fleeing", 0u));
        ImGui::Text("Simulation steps %llu",
                    static_cast<unsigned long long>(status.value("steps", uint64_t(0))));
    }
}

void drawModels(double now, const std::array<float, 3>& at, Json& replies) {
    pollInsects(replies, now, at);
    if (const auto* settings = objectField(replies, "settings")) {
        const auto* nearest = numberField(*settings, "fur_nearest");
        if (nearest && nearest->is_number_integer() && nearest->get<double>() >= 0.0) {
            int value = nearest->get<int>();
            ImGui::TextUnformatted("Nearest animals with fur (count)");
            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::SliderInt("##fur_nearest", &value, 0, 512))
                setInsects(replies, {{"fur_nearest", value}});
        } else {
            ImGui::TextWrapped("fur_nearest is unavailable");
        }
    }
    showError(replies, "set_error");
    showError(replies, "settings_error");
    const auto* status = objectField(replies, "status");
    if (!status) {
        showError(replies, "status_error");
        return;
    }
    ImGui::SeparatorText("Model assets and diagnostics");
    if (const auto* individuals = numberField(*status, "individuals"))
        ImGui::Text("Active insects %.0f", individuals->get<double>());
    const auto* models = arrayField(*status, "models");
    if (!models) {
        ImGui::TextWrapped("status.models is unavailable");
        return;
    }
    static char filter[80]{};
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##filter", "Species or group", filter, sizeof(filter));
    for (const auto& model : *models) {
        const auto* id = stringField(model, "id");
        const auto* state = stringField(model, "model");
        if (!id || !state) {
            ImGui::TextWrapped("Incomplete model diagnostic");
            continue;
        }
        const std::string label = model.value("kind", "") + " / " + id->get<std::string>();
        if (label.find(filter) == std::string::npos || !ImGui::CollapsingHeader(label.c_str())) {
            continue;
        }
        ImGui::TextWrapped("%s / %s — %s", model.value("kind", "unknown").c_str(),
            id->get_ref<const std::string&>().c_str(), state->get_ref<const std::string&>().c_str());
        ImGui::PushID(label.c_str());
        const auto kind = model.value("kind", "");
        if (kind == "insects" && ImGui::Button("Enable this insect")) {
            Json patch = {{"enabled", true}};
            patch["species"][id->get<std::string>()] = true;
            setInsects(replies, patch);
        }
        if (ImGui::Button("Open group settings")) {
            replies["open_group"] = kind;
        }
        ImGui::PopID();
        if (const auto* lod = arrayField(model, "lod_triangles"))
            ImGui::TextWrapped("LOD triangles %s", lod->dump().c_str());
        if (const auto* bytes = numberField(model, "memory_bytes"))
            ImGui::Text("Memory %.2f MiB", bytes->get<double>() / 1048576.0);
        if (const auto* pose = numberField(model, "pose_bytes"))
            ImGui::Text("Pose %.0f bytes", pose->get<double>());
        if (const auto* texture = numberField(model, "texture_bytes"))
            ImGui::Text("Textures %.0f bytes", texture->get<double>());
        ImGui::TextWrapped("GPU %.2f MiB   Cache %s", model.value("gpu_bytes", 0.) / 1048576.,
                           model.value("cache", "").c_str());
        if (const auto* error = stringField(model, "error"); error && *error != "")
            ImGui::TextWrapped("Model error: %s", error->get_ref<const std::string&>().c_str());
    }
}
} // namespace

void drawFaunaUI(int page, double now, const std::array<float, 3>& at, Json& replies) {
    if (!replies.is_object()) replies = Json::object();
    switch (page) {
        case 1: drawInsects(now, at, replies); break;
        case 3: drawBirds(replies); break;
        case 4: drawFish(replies); break;
        case 10: drawModels(now, at, replies); break;
        default: ImGui::TextWrapped("Unknown fauna page %d", page); break;
    }
}

// Compatibility entry point for older callers; the insects page was the original view.
void drawFaunaUI(bool open, double now, const std::array<float, 3>& at, Json& replies) {
    if (open) drawFaunaUI(1, now, at, replies);
}
} // namespace AppRuntime
