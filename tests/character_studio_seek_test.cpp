// Standalone regression fixture for Character Studio's paused timeline seek.
// Link with AnimationController.cpp and the project's normal math/logging dependencies.
#include "AnimationController.h"

#include <cassert>
#include <cmath>
#include <memory>

enum class LogLevel;
void sceneLogMessage(const std::string&, LogLevel) {}

namespace {
void checkClose(float actual, float expected) {
    assert(std::abs(actual - expected) < 1e-5f);
}
}

int main() {
    auto clip = std::make_shared<AnimationData>();
    clip->name = "seek_fixture";
    clip->duration = 10.0;
    clip->ticksPerSecond = 10.0;
    clip->positionKeys["root"] = {{0.0, Vec3(0.f, 0.f, 0.f)},
                                   {10.0, Vec3(2.f, 0.f, 0.f)}};
    clip->positionKeys["hand"] = {{0.0, Vec3(0.f, 0.f, 0.f)},
                                   {10.0, Vec3(0.f, 4.f, 0.f)}};

    BoneData bones;
    bones.boneNameToIndex = {{"root", 0}, {"hand", 1}};
    bones.boneParents["hand"] = "root";
    bones.boneDefaultTransforms["root"] = Matrix4x4::identity();
    bones.boneDefaultTransforms["hand"] = Matrix4x4::identity();
    bones.boneOffsetMatrices["root"] = Matrix4x4::identity();
    bones.boneOffsetMatrices["hand"] = Matrix4x4::identity();
    bones.globalInverseTransform = Matrix4x4::identity();
    bones.rebuildReverseLookup();

    AnimationController controller;
    controller.registerClips({clip});
    controller.play("seek_fixture", 0.0f);
    controller.pause();
    controller.setTime(0.5f);
    assert(controller.isPaused());
    checkClose(controller.getCurrentTime(), 0.5f);

    // A paused seek must be evaluated without advancing the clip.
    assert(controller.update(0.0f, bones));
    const auto& joints = controller.getJointGlobalTransforms();
    assert(joints.contains("root"));
    assert(joints.contains("hand"));
    checkClose(joints.at("root").m[0][3], 1.0f);
    checkClose(joints.at("hand").m[0][3], 1.0f);
    checkClose(joints.at("hand").m[1][3], 2.0f);

    assert(!controller.update(1.f, bones));
    controller.setTime(.75f);
    assert(controller.update(1.f, bones));
    checkClose(controller.getCurrentTime(), .75f);
    checkClose(controller.getJointGlobalTransforms().at("hand").m[1][3], 3.f);
    assert(!controller.update(1.f, bones));
    return 0;
}
