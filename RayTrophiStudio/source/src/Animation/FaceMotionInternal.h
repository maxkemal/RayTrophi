#pragma once
#include "PhysicalPose.h"
#include "scene_data.h"

namespace PhysicalAnimation::Face {
bool evaluate(SceneData::ImportedModelContext& model, const Matrix4x4& world, float dt, Pose& pose,bool authoredClock=false);
bool active(const std::string& name);
bool anyActive();
bool needsEvaluation(int frame);
bool poseChanged(const SceneData::ImportedModelContext& model, const std::vector<Matrix4x4>& palette, int frame);
void clear();
}
