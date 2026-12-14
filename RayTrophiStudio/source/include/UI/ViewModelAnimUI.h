#pragma once

#include "Core/PlayerCharacterController.h"

namespace GameDesignUI {

// Game Design > first person > View-model: animated view-model rows (character + one
// clip/speed/blend row per state). Edits the draft only; the core reads it on configure.
void drawViewModelAnimation(AppRuntime::ViewModelConfig &view_model);
void drawAimDepthOfField(AppRuntime::AimDofConfig& dof);

} // namespace GameDesignUI
