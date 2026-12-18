#pragma once

#include <vector>

class Matrix4x4;
struct SceneData;

namespace Game::TransientVfx {
void syncAttachments(const SceneData& scene, const std::vector<Matrix4x4>& palette);
}
