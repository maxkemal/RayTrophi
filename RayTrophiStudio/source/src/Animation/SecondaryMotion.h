#pragma once
#include "PhysicalPose.h"
#include "scene_data.h"

namespace PhysicalAnimation::Secondary {
using Model = SceneData::ImportedModelContext;
bool evaluate(const Model& model, const Matrix4x4& world, float dt, Pose& corrections);
bool configure(const Model& model, const nlohmann::json& params, nlohmann::json& output,
               std::string& error);
void release(const std::string& name);
void clear();
}
