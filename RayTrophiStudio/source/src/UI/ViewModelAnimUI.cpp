#include "UI/ViewModelAnimUI.h"

#include "Api/RtApiAnimation.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"

#include <algorithm>
#include <string>
#include <vector>

namespace GameDesignUI {
namespace {

void drawPresentation(AppRuntime::ViewModelConfig& vm) {
    using UI::Authoring::checkboxRow;
    using UI::Authoring::vec3Row;
    auto& presentation = vm.presentation;

    bool use_aim_offset = presentation.aim_offset.has_value();
    if (checkboxRow("fp_vm_aim_offset_enabled", "Aim placement", &use_aim_offset)) {
        if (use_aim_offset) {
            presentation.aim_offset = vm.offset;
        } else {
            presentation.aim_offset.reset();
        }
    }
    if (presentation.aim_offset) {
        Vec3& value = *presentation.aim_offset;
        float offset[3] = {value.x, value.y, value.z};
        if (vec3Row("fp_vm_aim_offset", "Aimed view-model offset", offset, 0.001f, "%.3f",
                    {.tooltip = "Camera space: x right, y up, z back", .unit = "m"})) {
            value = Vec3(std::clamp(offset[0], -2.f, 2.f),
                         std::clamp(offset[1], -2.f, 2.f),
                         std::clamp(offset[2], -2.f, 2.f));
        }
    }

    if (!ImGui::TreeNode("Shot effect sockets")) {
        return;
    }
    ImGui::TextWrapped("Rules can match character.shot_fx by socket name.");
    auto& sockets = presentation.shot_sockets;
    for (std::size_t i = 0; i < sockets.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        auto& socket = sockets[i];
        UI::Authoring::textRow("name", "Socket name", socket.name, "lowercase_name");
        float offset[3] = {socket.offset.x, socket.offset.y, socket.offset.z};
        if (vec3Row("offset", "Socket offset", offset, 0.01f, "%.3f", {.unit = "m"})) {
            socket.offset = Vec3(std::clamp(offset[0], -2.f, 2.f),
                                 std::clamp(offset[1], -2.f, 2.f),
                                 std::clamp(offset[2], -2.f, 2.f));
        }
        float direction[3] = {socket.direction.x, socket.direction.y, socket.direction.z};
        if (vec3Row("direction", "Launch direction", direction, 0.05f, "%.3f")) {
            socket.direction = Vec3(std::clamp(direction[0], -1.f, 1.f),
                                    std::clamp(direction[1], -1.f, 1.f),
                                    std::clamp(direction[2], -1.f, 1.f));
        }
        const bool remove = ImGui::Button("Remove socket");
        ImGui::PopID();
        if (remove) {
            sockets.erase(sockets.begin() + i);
            break;
        }
    }
    if (sockets.size() < AppRuntime::ViewModelPresentation::maxShotSockets &&
        ImGui::Button("Add socket")) {
        std::string name = "shot_";
        for (std::size_t i = 1; i <= AppRuntime::ViewModelPresentation::maxShotSockets; ++i) {
            name = "shot_" + std::to_string(i);
            if (std::none_of(sockets.begin(), sockets.end(),
                             [&](const auto& existing) { return existing.name == name; })) {
                break;
            }
        }
        sockets.push_back({name});
    }
    ImGui::TreePop();
}

} // namespace

void drawAimDepthOfField(AppRuntime::AimDofConfig& dof) {
    UI::Authoring::checkboxRow("aim_dof_enabled", "Aim depth of field", &dof.enabled);
    if (!dof.enabled) {
        return;
    }
    UI::Authoring::floatRow("aim_dof_aperture", "Aim aperture", &dof.aperture,
                            0.001f, 0.f, 10.f, "%.3f");
    UI::Authoring::floatRow("aim_dof_near_sharp", "Sharp foreground", &dof.near_sharp_m,
                            0.005f, 0.f, 0.5f, "%.3f",
                            {.tooltip = "Keep the view-model depth sharp in the raster viewport",
                             .unit = "m"});
}

void drawViewModelAnimation(AppRuntime::ViewModelConfig &vm) {
  drawPresentation(vm);
  UI::Authoring::textRow(
      "fp_vm_character", "Animation character", vm.character, "Same as object",
      {.tooltip = "Imported character (import name) whose animator plays the view-model "
                  "clips; empty = the view-model object name"});
  const std::string character = vm.character.empty() ? vm.object : vm.character;
  std::vector<rtapi::AnimClipInfo> clips;
  const bool listed =
      !character.empty() && rtapi::listAnimClips(character, clips).ok && !clips.empty();
  if (!listed && !character.empty()) {
    ImGui::TextDisabled("No clips listed for '%s' (load the scene with the character)",
                        character.c_str());
  }
  for (size_t i = 0; i < vm.animations.clips.size(); ++i) {
    auto &entry = vm.animations.clips[i];
    const std::string state = AppRuntime::viewModelAnimStateNames[i];
    const std::string id = "fp_vm_anim_" + state;
    if (listed) {
      std::vector<const char *> items{"None"};
      int current = 0;
      for (size_t c = 0; c < clips.size(); ++c) {
        items.push_back(clips[c].name.c_str());
        if (clips[c].name == entry.clip) {
          current = static_cast<int>(c) + 1;
        }
      }
      std::string label = "Anim " + state;
      if (!entry.clip.empty() && current == 0) {
        label += " (missing)";   // authored name not on this character
        items.push_back(entry.clip.c_str());
        current = static_cast<int>(items.size()) - 1;
      }
      if (UI::Authoring::comboRow(id.c_str(), label.c_str(), &current, items.data(),
                                  static_cast<int>(items.size()))) {
        entry.clip = current <= 0 ? std::string() : std::string(items[current]);
      }
    } else {
      UI::Authoring::textRow(id.c_str(), ("Anim " + state).c_str(), entry.clip, "Off",
                             {.tooltip = "Exact clip name; empty = not authored"});
    }
    if (!entry.clip.empty()) {
      UI::Authoring::floatRow((id + "_speed").c_str(), "  speed", &entry.speed, 0.01f,
                              0.05f, 4.0f, "%.2f");
      UI::Authoring::floatRow((id + "_blend").c_str(), "  blend", &entry.blend_s, 0.01f,
                              0.0f, 2.0f, "%.2f", {.unit = "s"});
    }
  }
  vm.animations.character = vm.character;
}

} // namespace GameDesignUI
