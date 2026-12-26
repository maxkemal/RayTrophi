#include "UI/WorldMemoryUI.h"

#include "Api/RtApiWorldEntities.h"
#include "Api/RtApiWorldTime.h"
#include "imgui.h"

#include <cmath>
#include <string>

namespace AppRuntime {
namespace {

using Json = nlohmann::json;

const Json* objectField(const Json& obj, const char* key, Json::value_t type) {
    if (!obj.is_object()) {
        return nullptr;
    }
    const auto it = obj.find(key);
    return (it != obj.end() && it->type() == type) ? &(*it) : nullptr;
}

const Json* finiteNumber(const Json& obj, const char* key) {
    if (!obj.is_object()) {
        return nullptr;
    }
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number() || !std::isfinite(it->get<double>())) {
        return nullptr;
    }
    return &(*it);
}

void pollEndpoints(Json& replies, double now) {
    const Json* last = finiteNumber(replies, "last");
    if (last && now >= last->get<double>() && now - last->get<double>() < 0.25) {
        return;
    }
    const Json* next_it = finiteNumber(replies, "next");
    const unsigned idx =
        (next_it && next_it->is_number_unsigned()) ? (next_it->get<unsigned>() % 2u) : 0u;
    replies["last"] = now;
    replies["next"] = (idx + 1u) % 2u;

    Json data;
    rtapi::Result res;
    const char* slot = idx == 0 ? "spawned" : "changes";
    if (idx == 0) {
        res = rtapi::worldSpawned(data);
    } else {
        res = rtapi::worldChanges(Json::object(), data);
    }

    if (res && data.is_object()) {
        replies[slot] = std::move(data);
        replies.erase(std::string(slot) + "_error");
    } else {
        replies.erase(slot);
        replies[std::string(slot) + "_error"] =
            res ? std::string(slot) + " invalid response" : res.error;
    }
}

void drawError(const Json& replies, const char* key) {
    const Json* err = objectField(replies, key, Json::value_t::string);
    if (err) {
        ImGui::TextWrapped("%s", err->get_ref<const std::string&>().c_str());
    }
}

void drawSpawnedSection(Json& replies) {
    ImGui::SeparatorText("Doğan nesneler");
    drawError(replies, "spawned_error");
    drawError(replies, "action_error");

    const Json* spawned = objectField(replies, "spawned", Json::value_t::object);
    if (!spawned) {
        ImGui::TextUnformatted("Veri yok");
        return;
    }
    const Json* items = objectField(*spawned, "items", Json::value_t::array);
    if (!items) {
        ImGui::TextUnformatted("items bilinmiyor");
        return;
    }

    ImGui::Text("Toplam: %zu", items->size());
    if (ImGui::Button("Hepsini sil")) {
        Json out;
        const rtapi::Result res = rtapi::worldDespawn({{"all", true}}, out);
        if (!res) {
            replies["action_error"] = res.error;
        } else {
            replies.erase("action_error");
            replies.erase("last"); // force refresh on next allowed tick
        }
    }

    if (ImGui::BeginChild("spawned_list", ImVec2(0.0f, 180.0f), true)) {
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(items->size()));
        while (clipper.Step()) {
            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                const Json& item = (*items)[static_cast<size_t>(row)];
                const Json* handle_j = objectField(item, "handle", Json::value_t::string);
                const Json* name_j = objectField(item, "name", Json::value_t::string);
                const std::string handle = handle_j ? handle_j->get<std::string>() : "";
                const std::string name = name_j ? name_j->get<std::string>() : "?";
                ImGui::PushID(row);
                if (ImGui::Button("Sil") && !handle.empty()) {
                    Json out;
                    const rtapi::Result res =
                        rtapi::worldDespawn({{"handles", Json::array({handle})}}, out);
                    if (!res) {
                        replies["action_error"] = res.error;
                    } else {
                        replies.erase("action_error");
                        replies.erase("last");
                    }
                }
                ImGui::SameLine();
                ImGui::Text("%s (%s)", name.c_str(), handle.c_str());
                ImGui::PopID();
            }
        }
    }
    ImGui::EndChild();
}

void drawLedgerSection(Json& replies, WorldMemoryInputs& inputs) {
    ImGui::SeparatorText("Değişiklik defteri");
    drawError(replies, "changes_error");

    ImGui::InputText("source (16 hex)", inputs.source_hex, sizeof(inputs.source_hex));
    ImGui::InputInt2("cell", inputs.cell);
    ImGui::InputInt("candidate", &inputs.candidate);
    Json timeSettings;
    rtapi::worldTimeGet(timeSettings);
    bool growth = timeSettings.value("regrowth", false);
    if (ImGui::Checkbox("Grass regrowth", &growth)) {
        rtapi::worldTimeSet({{"regrowth", growth}}, timeSettings);
    }
    const char* kinds[] = {"removed", "depleted", "cut"};
    ImGui::Combo("kind", &inputs.kind, kinds, 3);
    ImGui::InputDouble("restore_seconds (0=kalıcı)", &inputs.restore_seconds);
    if (ImGui::Button("Değişiklik ekle")) {
        Json req = {
            {"key",
             {{"source", std::string(inputs.source_hex)},
              {"cell", {inputs.cell[0], inputs.cell[1]}},
              {"candidate", inputs.candidate}}},
            {"kind", kinds[inputs.kind]},
        };
        if (inputs.kind != 2 && inputs.restore_seconds > 0.0) {
            req["restore_seconds"] = inputs.restore_seconds;
        }
        Json out;
        const rtapi::Result res = rtapi::worldRecordChange(req, out);
        if (!res) {
            replies["action_error"] = res.error;
        } else {
            replies.erase("action_error");
            replies.erase("last");
        }
    }

    const Json* changes = objectField(replies, "changes", Json::value_t::object);
    if (!changes) {
        return;
    }
    const Json* items = objectField(*changes, "items", Json::value_t::array);
    if (!items) {
        ImGui::TextUnformatted("items bilinmiyor");
        return;
    }
    ImGui::Text("Kayıt: %zu", items->size());

    if (ImGui::BeginChild("ledger_list", ImVec2(0.0f, 180.0f), true)) {
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(items->size()));
        while (clipper.Step()) {
            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                const Json& item = (*items)[static_cast<size_t>(row)];
                const Json* kind_j = objectField(item, "kind", Json::value_t::string);
                const Json* holds_j = objectField(item, "holds", Json::value_t::boolean);
                const Json* key_j = objectField(item, "key", Json::value_t::object);
                const Json* src_j =
                    key_j ? objectField(*key_j, "source", Json::value_t::string) : nullptr;
                const std::string kind = kind_j ? kind_j->get<std::string>() : "?";
                const std::string src = src_j ? src_j->get<std::string>() : "?";
                const bool holds = holds_j ? holds_j->get<bool>() : false;
                ImGui::Text("%s | %s | %s", src.c_str(), kind.c_str(),
                            holds ? "aktif" : "bitti");
            }
        }
    }
    ImGui::EndChild();
}

} // namespace

void drawWorldMemoryUI(bool open, double now, Json& replies, WorldMemoryInputs& inputs) {
    if (!open) {
        return;
    }
    pollEndpoints(replies, now);
    drawSpawnedSection(replies);
    drawLedgerSection(replies, inputs);
}

} // namespace AppRuntime
