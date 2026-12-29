#include "Animation/ControlRig.h"
#include "Animation/NodeHierarchy.h"
#include "Animation/RigIK.h"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace RigAuthoring;

namespace {

int addBone(RayTrophi::NodeHierarchy& h,
            RigAnatomy& a,
            const char* name,
            const char* role,
            Vec3 localPos,
            int parent) {
    const int idx = static_cast<int>(h.nodes.size());
    const std::string unique = std::string("Wolf_") + name;
    h.addNode(name, unique, Matrix4x4::translation(localPos), parent);
    if (role && role[0] != '\0') {
        a.roles.push_back({role, unique});
    }
    return idx;
}

void testQuadruped() {
    RayTrophi::NodeHierarchy h;
    RigAnatomy a;
    a.family = "quadruped";

    const int root = addBone(h, a, "Root", "root", Vec3(0, 0, 0), -1);
    const int pelvis = addBone(h, a, "Pelvis", "pelvis", Vec3(0, 0.55f, -0.30f), root);
    const int s1 = addBone(h, a, "Spine1", "spine.1", Vec3(0, 0.02f, 0.15f), pelvis);
    const int s2 = addBone(h, a, "Spine2", "spine.2", Vec3(0, 0.02f, 0.15f), s1);
    const int chest = addBone(h, a, "Chest", "chest", Vec3(0, 0.02f, 0.15f), s2);
    const int neck = addBone(h, a, "Neck1", "neck.1", Vec3(0, 0.10f, 0.12f), chest);
    const int head = addBone(h, a, "Head", "head", Vec3(0, 0.08f, 0.12f), neck);
    addBone(h, a, "HeadTip", "head.tip", Vec3(0, 0.0f, 0.15f), head);
    addBone(h, a, "Jaw", "jaw", Vec3(0, -0.05f, 0.06f), head);
    addBone(h, a, "LeftEar", "left_ear", Vec3(0.05f, 0.08f, -0.02f), head);
    addBone(h, a, "RightEar", "right_ear", Vec3(-0.05f, 0.08f, -0.02f), head);
    const int tail1 = addBone(h, a, "Tail1", "tail.1", Vec3(0, 0.0f, -0.10f), pelvis);
    addBone(h, a, "TailTip", "tail.tip", Vec3(0, -0.10f, -0.25f), tail1);

    auto addLeg = [&](const char* side, const char* prefix, const char* chainName,
                      float x, float z, int parent, bool front) {
        std::vector<std::string> chain;
        if (front) {
            const int scap = addBone(h, a, (std::string(side) + "Scap").c_str(),
                                     (std::string(prefix) + ".scapula").c_str(),
                                     Vec3(x, 0.0f, 0.0f), parent);
            parent = scap;
        }
        const int upper = addBone(h, a, (std::string(side) + "Upper").c_str(),
                                  (std::string(prefix) + ".upper").c_str(),
                                  Vec3(front ? 0.0f : x, -0.18f, z), parent);
        const int lower = addBone(h, a, (std::string(side) + "Lower").c_str(),
                                  (std::string(prefix) + ".lower").c_str(),
                                  Vec3(0, -0.20f, 0.04f), upper);
        const int ankle = addBone(h, a, (std::string(side) + "Wrist").c_str(),
                                  (std::string(prefix) + ".wrist").c_str(),
                                  Vec3(0, -0.18f, -0.04f), lower);
        const int toe = addBone(h, a, (std::string(side) + "Toe").c_str(),
                                (std::string(prefix) + ".toe").c_str(),
                                Vec3(0, -0.03f, 0.06f), ankle);
        addBone(h, a, (std::string(side) + "Tip").c_str(),
                (std::string(prefix) + ".tip").c_str(),
                Vec3(0, 0.0f, 0.04f), toe);
        chain.push_back(h.nodes[static_cast<size_t>(upper)].uniqueName);
        chain.push_back(h.nodes[static_cast<size_t>(lower)].uniqueName);
        chain.push_back(h.nodes[static_cast<size_t>(ankle)].uniqueName);
        chain.push_back(h.nodes[static_cast<size_t>(toe)].uniqueName);
        a.chains.push_back({chainName, chain});
    };

    addLeg("LF", "left_front", "left_front_leg", 0.12f, 0.0f, chest, true);
    addLeg("RF", "right_front", "right_front_leg", -0.12f, 0.0f, chest, true);
    addLeg("LH", "left_hind", "left_hind_leg", 0.12f, 0.0f, pelvis, false);
    addLeg("RH", "right_hind", "right_hind_leg", -0.12f, 0.0f, pelvis, false);

    IKPoses matched;
    std::string error;
    assert(ensureAutoLimbIKControls(a, h, Matrix4x4::identity(), matched, error));
    assert(a.controls.size() == 4);
    assert(matched.size() == 4);

    const ControlRig rig = deriveControlRig(a, h);
    assert(rig.controls.size() >= 20);
    for (const char* required : {"root", "body", "hips", "chest", "neck", "head",
                                 "look_at", "jaw", "ear_L", "ear_R", "tail",
                                 "scapula_L", "scapula_R",
                                 "paw_FL", "paw_FR", "paw_HL", "paw_HR",
                                 "pole_FL", "pole_FR", "pole_HL", "pole_HR"}) {
        assert(findControl(rig, required) != nullptr);
    }

    // Paw sits at sole/toe bone with constant non-zero offset from ankle IK target.
    const auto* pawFL = findControl(rig, "paw_FL");
    assert(pawFL != nullptr && pawFL->binding == "ik");
    assert(pawFL->anchorBone == "Wolf_LFToe");
    assert(pawFL->offset.length() > 0.01f);

    auto boneWorld = [](const RayTrophi::NodeHierarchy& hier, const std::string& unique) -> Vec3 {
        int idx = -1;
        for (size_t i = 0; i < hier.nodes.size(); ++i) {
            if (hier.nodes[i].uniqueName == unique) {
                idx = static_cast<int>(i);
                break;
            }
        }
        assert(idx >= 0);
        Matrix4x4 w = hier.nodes[static_cast<size_t>(idx)].localBind;
        int p = hier.nodes[static_cast<size_t>(idx)].parent;
        while (p >= 0) {
            w = hier.nodes[static_cast<size_t>(p)].localBind * w;
            p = hier.nodes[static_cast<size_t>(p)].parent;
        }
        return Vec3(w.m[0][3], w.m[1][3], w.m[2][3]);
    };

    // 1. Setup drift: solving with matched IK right at rest must move ankle AND toe < 0.1 mm.
    RayTrophi::NodeHierarchy restSolved;
    assert(solveIKPose(h, a.controls, matched, Matrix4x4::identity(), restSolved, error));
    for (const auto& ik : a.controls) {
        assert(matched.at(ik.name).orientationEnabled);
        const float ankleSetupDrift = (boneWorld(restSolved, ik.tip) - boneWorld(h, ik.tip)).length();
        assert(ankleSetupDrift < 0.0001f);
    }

    // 2. Lower body (pelvis) by 10 cm; BOTH ankle AND toe stay pinned (< 1 mm).
    const char* toes[] = {"Wolf_LFToe", "Wolf_RFToe", "Wolf_LHToe", "Wolf_RHToe"};
    Vec3 toesBefore[4];
    for (int i = 0; i < 4; ++i) {
        toesBefore[i] = boneWorld(h, toes[i]);
    }
    RayTrophi::NodeHierarchy lowered = h;
    lowered.nodes[static_cast<size_t>(pelvis)].localBind =
        Matrix4x4::translation(Vec3(0, 0.45f, -0.30f));
    RayTrophi::NodeHierarchy solved;
    assert(solveIKPose(lowered, a.controls, matched, Matrix4x4::identity(), solved, error));
    for (const auto& ik : a.controls) {
        const float drift = (boneWorld(solved, ik.tip) - matched.at(ik.name).target).length();
        assert(drift < 0.001f);
    }
    for (int i = 0; i < 4; ++i) {
        const float toeDrift = (boneWorld(solved, toes[i]) - toesBefore[i]).length();
        assert(toeDrift < 0.001f);
    }

    std::cout << "quadruped: " << rig.controls.size()
              << " controls, setup <0.1mm & ankle+toe pinned <1mm OK\n";
}

void testBird() {
    RayTrophi::NodeHierarchy h;
    RigAnatomy a;
    a.family = "bird";
    const int root = addBone(h, a, "Root", "root", Vec3(0, 0, 0), -1);
    const int body = addBone(h, a, "Body", "body", Vec3(0, 0.25f, 0), root);
    const int n1 = addBone(h, a, "Neck1", "neck.1", Vec3(0, 0.06f, 0.06f), body);
    const int head = addBone(h, a, "Head", "head", Vec3(0, 0.05f, 0.05f), n1);
    addBone(h, a, "Jaw", "jaw", Vec3(0, -0.02f, 0.04f), head);
    addBone(h, a, "Tail0", "left_tail.0", Vec3(0, -0.02f, -0.10f), body);
    addBone(h, a, "LWing", "left_wing.arm", Vec3(0.06f, 0.02f, 0.02f), body);
    addBone(h, a, "RWing", "right_wing.arm", Vec3(-0.06f, 0.02f, 0.02f), body);
    addBone(h, a, "LFoot", "left_leg.tarsus", Vec3(0.04f, -0.18f, 0.0f), body);
    addBone(h, a, "RFoot", "right_leg.tarsus", Vec3(-0.04f, -0.18f, 0.0f), body);

    const ControlRig rig = deriveControlRig(a, h);
    for (const char* req : {"root", "body", "hips", "chest", "tail", "wing_L", "wing_R", "foot_L", "foot_R"}) {
        assert(findControl(rig, req) != nullptr);
    }
    std::cout << "bird: " << rig.controls.size() << " controls (hips/chest/tail/wings/feet) OK\n";
}

void testUnknownSkeleton() {
    RayTrophi::NodeHierarchy h;
    h.addNode("Hips", "Imported_Hips", Matrix4x4::identity(), -1);
    h.addNode("Spine", "Imported_Spine", Matrix4x4::translation(Vec3(0, 0.3f, 0)), 0);
    RigAnatomy a;
    const ControlRig rig = deriveControlRig(a, h);
    assert(rig.controls.size() == 1);
    assert(rig.controls[0].id == "root");
    std::cout << "unknown skeleton: OK\n";
}

} // namespace

int main() {
    testQuadruped();
    testBird();
    testUnknownSkeleton();
    std::cout << "control_rig_test PASS\n";
    return 0;
}
