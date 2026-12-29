#include "Animation/ControlRig.h"
#include "Animation/NodeHierarchy.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace RigAuthoring {
namespace {

const std::string* findRoleBone(const RigAnatomy& anatomy, const std::string& role) {
    for (const auto& entry : anatomy.roles) {
        if (entry.role == role) {
            return &entry.bone;
        }
    }
    return nullptr;
}

const std::string* findFirstRoleBone(const RigAnatomy& anatomy,
                                     std::initializer_list<const char*> candidates) {
    for (const char* name : candidates) {
        if (const auto* bone = findRoleBone(anatomy, name)) {
            return bone;
        }
    }
    return nullptr;
}

int findNodeIndex(const RayTrophi::NodeHierarchy& hierarchy, const std::string& uniqueName) {
    for (size_t i = 0; i < hierarchy.nodes.size(); ++i) {
        if (hierarchy.nodes[i].uniqueName == uniqueName) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

Vec3 boneRestWorldPos(const RayTrophi::NodeHierarchy& hierarchy, int index) {
    if (index < 0 || static_cast<size_t>(index) >= hierarchy.nodes.size()) {
        return Vec3(0.0f, 0.0f, 0.0f);
    }
    Matrix4x4 world = hierarchy.nodes[static_cast<size_t>(index)].localBind;
    int parent = hierarchy.nodes[static_cast<size_t>(index)].parent;
    int guard = 0;
    while (parent >= 0 && static_cast<size_t>(parent) < hierarchy.nodes.size() && guard < 256) {
        world = hierarchy.nodes[static_cast<size_t>(parent)].localBind * world;
        parent = hierarchy.nodes[static_cast<size_t>(parent)].parent;
        ++guard;
    }
    return Vec3(world.m[0][3], world.m[1][3], world.m[2][3]);
}

float estimateRigScale(const RayTrophi::NodeHierarchy& hierarchy) {
    if (hierarchy.nodes.empty()) {
        return 1.0f;
    }
    float minY = 1e9f;
    float maxY = -1e9f;
    for (size_t i = 0; i < hierarchy.nodes.size(); ++i) {
        const float y = boneRestWorldPos(hierarchy, static_cast<int>(i)).y;
        minY = std::min(minY, y);
        maxY = std::max(maxY, y);
    }
    const float span = maxY - minY;
    return (span > 0.05f && std::isfinite(span)) ? span : 1.0f;
}

const IKControl* findIKForChainEnd(const RigAnatomy& anatomy,
                                   const std::string& endBone,
                                   const std::string& chainName) {
    for (const auto& ik : anatomy.controls) {
        if (ik.name == chainName || ik.tip == endBone) {
            return &ik;
        }
    }
    return nullptr;
}

std::vector<ControlChannel> translateChannels() {
    return {
        {"tx", "m", -10.0f, 10.0f, 0.0f, false, true},
        {"ty", "m", -10.0f, 10.0f, 0.0f, false, true},
        {"tz", "m", -10.0f, 10.0f, 0.0f, false, true},
    };
}

std::vector<ControlChannel> rotateChannels() {
    return {
        {"rx", "deg", -180.0f, 180.0f, 0.0f, false, true},
        {"ry", "deg", -180.0f, 180.0f, 0.0f, false, true},
        {"rz", "deg", -180.0f, 180.0f, 0.0f, false, true},
    };
}

std::vector<ControlChannel> transformChannels() {
    auto ch = translateChannels();
    const auto rot = rotateChannels();
    ch.insert(ch.end(), rot.begin(), rot.end());
    return ch;
}

std::vector<ControlChannel> pawChannels() {
    auto ch = transformChannels();
    ch.push_back({"ik_weight", "", 0.0f, 1.0f, 1.0f, false, true});
    ch.push_back({"roll", "deg", -60.0f, 60.0f, 0.0f, false, true});
    ch.push_back({"bank", "deg", -45.0f, 45.0f, 0.0f, false, true});
    ch.push_back({"toe_curl", "deg", -45.0f, 90.0f, 0.0f, false, true});
    ch.push_back({"toe_spread", "", -1.0f, 1.0f, 0.0f, false, true});
    return ch;
}

void pushUnique(ControlRig& rig,
                std::unordered_set<std::string>& seenIds,
                ControlDefinition def) {
    if (def.id.empty() || !seenIds.insert(def.id).second) {
        return;
    }
    rig.controls.push_back(std::move(def));
}

ControlDefinition makeFk(const std::string& id,
                         const std::string& label,
                         const std::string& group,
                         const std::string& side,
                         const std::string& mirrorId,
                         const std::string& level,
                         const std::string& shape,
                         float size,
                         const std::string& bone,
                         const std::string& parentId,
                         bool includeTranslate = false,
                         const std::string& /*space*/ = "body") {
    ControlDefinition d;
    d.id = id;
    d.label = label;
    d.group = group;
    d.side = side;
    d.mirrorId = mirrorId;
    d.level = level;
    d.shape = shape;
    d.size = size;
    d.binding = "fk";
    d.target = bone;
    d.anchorBone = bone;
    d.parentId = parentId;
    d.space = "world";
    d.spaces = {"world"};
    d.channels = includeTranslate ? transformChannels() : rotateChannels();
    return d;
}

void addQuadrupedLimb(ControlRig& rig,
                      std::unordered_set<std::string>& seenIds,
                      std::unordered_set<std::string>& claimedIK,
                      const RigAnatomy& anatomy,
                      const RayTrophi::NodeHierarchy& hierarchy,
                      float scale,
                      const char* rolePrefix,
                      const char* pawId,
                      const char* pawLabel,
                      const char* mirrorPawId,
                      const char* poleId,
                      const char* poleLabel,
                      const char* mirrorPoleId,
                      const char* side,
                      const char* chainName) {
    const std::string p = rolePrefix;
    const auto* ankle = findFirstRoleBone(anatomy, {(p + ".wrist").c_str(), (p + ".ankle").c_str()});
    const auto* toe = findRoleBone(anatomy, p + ".toe");
    const auto* tip = findRoleBone(anatomy, p + ".tip");
    if (!ankle && !toe && !tip) {
        return;
    }

    const std::string ikEndBone = ankle ? *ankle : (toe ? *toe : *tip);
    const std::string soleBone = toe ? *toe : (tip ? *tip : ikEndBone);
    const IKControl* ik = findIKForChainEnd(anatomy, ikEndBone, chainName);

    // Compute constant offset from IK end bone (wrist/ankle) to sole/toe bone.
    Vec3 pawOffset(0.0f, 0.0f, 0.0f);
    const int ankleIdx = findNodeIndex(hierarchy, ikEndBone);
    const int soleIdx = findNodeIndex(hierarchy, soleBone);
    if (ankleIdx >= 0 && soleIdx >= 0 && ankleIdx != soleIdx) {
        pawOffset = boneRestWorldPos(hierarchy, soleIdx) - boneRestWorldPos(hierarchy, ankleIdx);
    }

    ControlDefinition paw;
    paw.id = pawId;
    paw.label = pawLabel;
    paw.group = "Limbs";
    paw.side = side;
    paw.mirrorId = mirrorPawId;
    paw.level = "primary";
    paw.shape = "paw";
    paw.size = scale * 0.09f;
    paw.offset = pawOffset;
    paw.binding = ik ? "ik" : "fk";
    paw.target = ik ? ik->name : soleBone;
    paw.anchorBone = soleBone;
    paw.parentId = "root";
    paw.space = "world";
    paw.spaces = {"world"};
    paw.channels = pawChannels();
    pushUnique(rig, seenIds, std::move(paw));

    if (ik) {
        claimedIK.insert(ik->name);
    }

    const auto* midBone = findFirstRoleBone(anatomy, {(p + ".lower").c_str(), (p + ".upper").c_str()});
    if (midBone) {
        ControlDefinition pole;
        pole.id = poleId;
        pole.label = poleLabel;
        pole.group = "Limbs";
        pole.side = side;
        pole.mirrorId = mirrorPoleId;
        pole.level = "secondary";
        pole.shape = "diamond";
        pole.size = scale * 0.045f;
        pole.binding = ik ? "pole" : "fk";
        pole.target = ik ? ik->name : *midBone;
        pole.anchorBone = *midBone;
        pole.parentId = pawId;
        pole.space = "world";
        pole.spaces = {"world"};
        pole.channels = translateChannels();
        pushUnique(rig, seenIds, std::move(pole));
    }
}

} // namespace

ControlRig deriveControlRig(const RigAnatomy& anatomy, const RayTrophi::NodeHierarchy& hierarchy) {
    ControlRig rig;
    std::unordered_set<std::string> seenIds;
    std::unordered_set<std::string> claimedIK;
    const float scale = estimateRigScale(hierarchy);

    const std::string* rootBone = findRoleBone(anatomy, "root");
    std::string fallbackRoot;
    if (!rootBone && !hierarchy.nodes.empty()) {
        fallbackRoot = hierarchy.nodes[0].uniqueName;
        rootBone = &fallbackRoot;
    }

    if (rootBone) {
        auto root = makeFk("root", "Root", "Core", "center", "", "primary", "root_arrow",
                           scale * 0.35f, *rootBone, "", true, "world");
        root.spaces = {"world"};
        pushUnique(rig, seenIds, std::move(root));
    }

    const auto* pelvis = findFirstRoleBone(anatomy, {"pelvis", "body"});
    if (pelvis) {
        // Center-of-mass body control: translating body leaves world-space IK paws pinned.
        auto body = makeFk("body", "Body", "Core", "center", "", "primary", "ellipse",
                           scale * 0.28f, *pelvis, "root", true, "world");
        body.spaces = {"world"};
        pushUnique(rig, seenIds, std::move(body));

        pushUnique(rig, seenIds,
                   makeFk("hips", "Hips", "Core", "center", "", "primary", "box",
                          scale * 0.16f, *pelvis, "body", false, "body"));
    }

    const std::string* chest = findFirstRoleBone(anatomy, {"chest", "spine.upper", "spine.3", "body"});
    if (chest) {
        pushUnique(rig, seenIds,
                   makeFk("chest", "Chest", "Core", "center", "", "primary", "ellipse",
                          scale * 0.18f, *chest, pelvis ? "body" : "root", false, "body"));
    }

    const std::string* neck = findFirstRoleBone(anatomy, {"neck.1", "neck"});
    if (neck) {
        pushUnique(rig, seenIds,
                   makeFk("neck", "Neck", "Spine", "center", "", "secondary", "arc",
                          scale * 0.10f, *neck, chest ? "chest" : (pelvis ? "body" : "root"),
                          false, "chest"));
    }

    const std::string* head = findRoleBone(anatomy, "head");
    if (head) {
        pushUnique(rig, seenIds,
                   makeFk("head", "Head", "Head", "center", "", "primary", "ellipse",
                          scale * 0.12f, *head, neck ? "neck" : (chest ? "chest" : "root"),
                          false, "chest"));

        const std::string* lookAnchor = findFirstRoleBone(anatomy, {"head.tip", "head"});
        const IKControl* aimIk = nullptr;
        for (const auto& ik : anatomy.controls) {
            if (ik.solver == "aim" && (ik.root == *head || ik.tip == *head)) {
                aimIk = &ik;
                break;
            }
        }
        ControlDefinition look;
        look.id = "look_at";
        look.label = "Look at";
        look.group = "Head";
        look.side = "center";
        look.level = "secondary";
        look.shape = "aim_target";
        look.size = scale * 0.06f;
        look.binding = aimIk ? "aim" : "fk";
        look.target = aimIk ? aimIk->name : *head;
        look.anchorBone = lookAnchor ? *lookAnchor : *head;
        look.parentId = "head";
        look.space = "world";
        look.spaces = {"world"};
        look.channels = aimIk ? translateChannels() : rotateChannels();
        if (aimIk) {
            claimedIK.insert(aimIk->name);
        }
        pushUnique(rig, seenIds, std::move(look));
    }

    if (const auto* jaw = findRoleBone(anatomy, "jaw")) {
        pushUnique(rig, seenIds,
                   makeFk("jaw", "Jaw", "Face", "center", "", "detail", "arc",
                          scale * 0.05f, *jaw, head ? "head" : "root", false, "head"));
    }
    if (const auto* earL = findRoleBone(anatomy, "left_ear")) {
        pushUnique(rig, seenIds,
                   makeFk("ear_L", "Left ear", "Face", "left", "ear_R", "detail", "arc",
                          scale * 0.045f, *earL, head ? "head" : "root", false, "head"));
    }
    if (const auto* earR = findRoleBone(anatomy, "right_ear")) {
        pushUnique(rig, seenIds,
                   makeFk("ear_R", "Right ear", "Face", "right", "ear_L", "detail", "arc",
                          scale * 0.045f, *earR, head ? "head" : "root", false, "head"));
    }

    if (const auto* tailTip = findFirstRoleBone(
            anatomy, {"tail.tip", "tail.4", "tail.2", "tail.1", "tail", "left_tail.0", "right_tail.0"})) {
        const auto* tailBase = findFirstRoleBone(
            anatomy, {"tail.1", "tail", "left_tail.0", "right_tail.0"});
        ControlDefinition tail = makeFk("tail", "Tail", "Spine", "center", "", "secondary", "arc",
                                        scale * 0.09f, tailBase ? *tailBase : *tailTip,
                                        pelvis ? "hips" : "root", false, "body");
        tail.anchorBone = *tailTip;
        tail.binding = "chain";
        pushUnique(rig, seenIds, std::move(tail));
    }

    // Quadruped scapulae
    if (const auto* scapL = findRoleBone(anatomy, "left_front.scapula")) {
        pushUnique(rig, seenIds,
                   makeFk("scapula_L", "Left scapula", "Limbs", "left", "scapula_R", "secondary",
                          "box", scale * 0.07f, *scapL, chest ? "chest" : "body", false, "chest"));
    }
    if (const auto* scapR = findRoleBone(anatomy, "right_front.scapula")) {
        pushUnique(rig, seenIds,
                   makeFk("scapula_R", "Right scapula", "Limbs", "right", "scapula_L", "secondary",
                          "box", scale * 0.07f, *scapR, chest ? "chest" : "body", false, "chest"));
    }

    // Quadruped limbs
    addQuadrupedLimb(rig, seenIds, claimedIK, anatomy, hierarchy, scale,
                     "left_front", "paw_FL", "Left front paw", "paw_FR",
                     "pole_FL", "Left front elbow", "pole_FR", "left", "left_front");
    addQuadrupedLimb(rig, seenIds, claimedIK, anatomy, hierarchy, scale,
                     "right_front", "paw_FR", "Right front paw", "paw_FL",
                     "pole_FR", "Right front elbow", "pole_FL", "right", "right_front");
    addQuadrupedLimb(rig, seenIds, claimedIK, anatomy, hierarchy, scale,
                     "left_hind", "paw_HL", "Left hind paw", "paw_HR",
                     "pole_HL", "Left hind knee", "pole_HR", "left", "left_hind");
    addQuadrupedLimb(rig, seenIds, claimedIK, anatomy, hierarchy, scale,
                     "right_hind", "paw_HR", "Right hind paw", "paw_HL",
                     "pole_HR", "Right hind knee", "pole_HL", "right", "right_hind");

    // Humanoid clavicles / arms / legs
    for (int s = 0; s < 2; ++s) {
        const std::string side = s == 0 ? "left" : "right";
        const std::string cap = s == 0 ? "Left" : "Right";
        const std::string tag = s == 0 ? "L" : "R";
        const std::string otherTag = s == 0 ? "R" : "L";

        if (const auto* clav = findRoleBone(anatomy, side + "_arm.clavicle")) {
            pushUnique(rig, seenIds,
                       makeFk("clavicle_" + tag, cap + " clavicle", "Limbs", side,
                              "clavicle_" + otherTag, "secondary", "box", scale * 0.06f, *clav,
                              chest ? "chest" : "body", false, "chest"));
        }
        if (const auto* hand = findRoleBone(anatomy, side + "_arm.hand")) {
            const IKControl* ik = findIKForChainEnd(anatomy, *hand, side + "_arm");
            ControlDefinition d;
            d.id = "hand_" + tag;
            d.label = cap + " hand";
            d.group = "Limbs";
            d.side = side;
            d.mirrorId = "hand_" + otherTag;
            d.level = "primary";
            d.shape = "box";
            d.size = scale * 0.07f;
            d.binding = ik ? "ik" : "fk";
            d.target = ik ? ik->name : *hand;
            d.anchorBone = *hand;
            d.parentId = "root";
            d.space = "world";
            d.spaces = {"world"};
            d.channels = transformChannels();
            pushUnique(rig, seenIds, std::move(d));
            if (ik) {
                claimedIK.insert(ik->name);
            }
        }
        if (const auto* foot = findRoleBone(anatomy, side + "_leg.ankle")) {
            const IKControl* ik = findIKForChainEnd(anatomy, *foot, side + "_leg");
            ControlDefinition d;
            d.id = "foot_" + tag;
            d.label = cap + " foot";
            d.group = "Limbs";
            d.side = side;
            d.mirrorId = "foot_" + otherTag;
            d.level = "primary";
            d.shape = "paw";
            d.size = scale * 0.09f;
            d.binding = ik ? "ik" : "fk";
            d.target = ik ? ik->name : *foot;
            d.anchorBone = *foot;
            d.parentId = "root";
            d.space = "world";
            d.spaces = {"world"};
            d.channels = pawChannels();
            pushUnique(rig, seenIds, std::move(d));
            if (ik) {
                claimedIK.insert(ik->name);
            }
        }
    }

    // Bird wings & legs (when bird anatomy roles are present)
    if (anatomy.family == "bird" || anatomy.family == "avian") {
        if (!findControl(rig, "body")) {
            if (const auto* bodyBone = findFirstRoleBone(anatomy, {"pelvis", "body", "spine.1", "chest"})) {
                auto body = makeFk("body", "Body", "Core", "center", "", "primary", "ellipse",
                                   scale * 0.22f, *bodyBone, "root", true, "world");
                body.spaces = {"world"};
                pushUnique(rig, seenIds, std::move(body));
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        const std::string side = s == 0 ? "left" : "right";
        const std::string cap = s == 0 ? "Left" : "Right";
        const std::string tag = s == 0 ? "L" : "R";
        const std::string otherTag = s == 0 ? "R" : "L";
        if (const auto* wing = findFirstRoleBone(
                anatomy, {(side + "_wing.arm").c_str(), (side + "_wing.hand").c_str()})) {
            pushUnique(rig, seenIds,
                       makeFk("wing_" + tag, cap + " wing", "Wings", side,
                              "wing_" + otherTag, "primary", "arc", scale * 0.14f, *wing,
                              chest ? "chest" : (findControl(rig, "body") ? "body" : "root"),
                              false, "chest"));
        }
        if (anatomy.family == "bird" || anatomy.family == "avian") {
            if (const auto* birdFoot = findFirstRoleBone(
                    anatomy, {(side + "_leg.foot").c_str(), (side + "_leg.ankle").c_str(),
                              (side + "_leg.tarsus").c_str()})) {
                if (!findControl(rig, "foot_" + tag)) {
                    pushUnique(rig, seenIds,
                               makeFk("foot_" + tag, cap + " foot", "Limbs", side,
                                      "foot_" + otherTag, "primary", "paw", scale * 0.07f,
                                      *birdFoot, "root", true, "world"));
                }
            }
        }
    }

    // Include any driven controls defined in the anatomy.
    for (const auto& dc : anatomy.drivenControls) {
        ControlDefinition d;
        d.id = dc.id;
        d.label = dc.label.empty() ? dc.id : dc.label;
        d.group = dc.group.empty() ? "Driven" : dc.group;
        d.side = dc.side.empty() ? "center" : dc.side;
        d.level = "secondary";
        d.shape = dc.shape.empty() ? "slider" : dc.shape;
        d.size = scale * 0.05f;
        d.binding = "driven";
        d.target = dc.id;
        d.anchorBone = dc.anchor;
        d.parentId = "body";
        d.space = "world";
        d.spaces = {"world"};
        d.channels = {{"value", "", dc.minimum, dc.maximum, dc.defaultValue, false, true}};
        pushUnique(rig, seenIds, std::move(d));
    }

    // Include any remaining unclaimed IK controls so nothing is hidden.
    for (const auto& ik : anatomy.controls) {
        if (claimedIK.count(ik.name)) {
            continue;
        }
        ControlDefinition d;
        d.id = "ik_" + ik.name;
        d.label = ik.name;
        d.group = "IK";
        d.side = ik.name.find("left") != std::string::npos
                     ? "left"
                     : (ik.name.find("right") != std::string::npos ? "right" : "center");
        d.level = "primary";
        d.shape = ik.solver == "aim" ? "aim_target" : "ring";
        d.size = scale * 0.08f;
        d.binding = ik.solver == "aim" ? "aim" : (ik.solver == "chain" ? "chain" : "ik");
        d.target = ik.name;
        d.anchorBone = ik.tip;
        d.parentId = "root";
        d.space = "world";
        d.spaces = {"world"};
        d.channels = transformChannels();
        pushUnique(rig, seenIds, std::move(d));
    }

    return rig;
}

const ControlDefinition* findControl(const ControlRig& rig, const std::string& id) {
    for (const auto& c : rig.controls) {
        if (c.id == id) {
            return &c;
        }
    }
    return nullptr;
}

const ControlDefinition* findControlForBone(const ControlRig& rig,
                                            const std::string& boneUniqueName) {
    for (const auto& c : rig.controls) {
        if (c.anchorBone == boneUniqueName || c.target == boneUniqueName) {
            return &c;
        }
    }
    return nullptr;
}

ControlRig mergeControlRigs(const ControlRig& derived,
                            const std::vector<ControlDefinition>& custom) {
    ControlRig out = derived;
    std::unordered_map<std::string, size_t> indexById;
    for (size_t i = 0; i < out.controls.size(); ++i) {
        indexById[out.controls[i].id] = i;
    }
    for (const auto& c : custom) {
        auto it = indexById.find(c.id);
        if (it != indexById.end()) {
            out.controls[it->second] = c;
        } else {
            indexById[c.id] = out.controls.size();
            out.controls.push_back(c);
        }
    }
    return out;
}

nlohmann::json serializeControlDefinition(const ControlDefinition& c) {
    auto channels = nlohmann::json::array();
    for (const auto& ch : c.channels) {
        channels.push_back({
            {"id", ch.id},
            {"unit", ch.unit},
            {"min", ch.minimum},
            {"max", ch.maximum},
            {"default", ch.defaultValue},
            {"locked", ch.locked},
            {"keyable", ch.keyable},
        });
    }
    return {
        {"id", c.id},
        {"label", c.label},
        {"group", c.group},
        {"side", c.side},
        {"mirror_id", c.mirrorId},
        {"level", c.level},
        {"shape", c.shape},
        {"size", c.size},
        {"offset", {c.offset.x, c.offset.y, c.offset.z}},
        {"binding", c.binding},
        {"target", c.target},
        {"anchor_bone", c.anchorBone},
        {"parent_id", c.parentId},
        {"space", c.space},
        {"spaces", c.spaces},
        {"channels", channels},
        {"readonly", c.readonly},
        {"auto_generated", c.autoGenerated},
    };
}

nlohmann::json serializeControlRig(const ControlRig& rig) {
    auto items = nlohmann::json::array();
    for (const auto& c : rig.controls) {
        items.push_back(serializeControlDefinition(c));
    }
    return items;
}

Vec3 computeBindPole(const RayTrophi::NodeHierarchy& hierarchy,
                     const IKControl& control,
                     const Matrix4x4& placement,
                     const Vec3& fallbackPole) {
    const int rootIdx = findNodeIndex(hierarchy, control.root);
    const int midIdx = findNodeIndex(hierarchy, control.mid);
    const int tipIdx = findNodeIndex(hierarchy, control.tip);
    if (rootIdx >= 0 && midIdx >= 0 && tipIdx >= 0) {
        const Vec3 pRoot = placement.transform_point(boneRestWorldPos(hierarchy, rootIdx));
        const Vec3 pMid = placement.transform_point(boneRestWorldPos(hierarchy, midIdx));
        const Vec3 pTip = placement.transform_point(boneRestWorldPos(hierarchy, tipIdx));
        const Vec3 chord = pTip - pRoot;
        const float chordLenSq = Vec3::dot(chord, chord);
        if (chordLenSq > 1e-8f) {
            const float t = Vec3::dot(pMid - pRoot, chord) / chordLenSq;
            const Vec3 proj = pRoot + chord * t;
            const Vec3 bend = pMid - proj;
            if (bend.length() > 1e-4f) {
                return pMid + bend.normalize() * std::sqrt(chordLenSq) * 0.5f;
            }
        }
    }
    return fallbackPole;
}

bool ensureAutoLimbIKControls(RigAnatomy& anatomy,
                              const RayTrophi::NodeHierarchy& hierarchy,
                              const Matrix4x4& placement,
                              IKPoses& outMatchedPoses,
                              std::string& error) {
    outMatchedPoses.clear();
    if (anatomy.controls.empty()) {
        std::vector<IKControl> built;
        std::string buildErr;
        if (buildLimbIKControls(anatomy, hierarchy, built, buildErr) && !built.empty()) {
            anatomy.controls = std::move(built);
        }
    }
    for (const auto& control : anatomy.controls) {
        IKPose matched;
        if (!matchIKPose(hierarchy, control, placement, matched, error)) {
            return false;
        }
        matched.pole = computeBindPole(hierarchy, control, placement, matched.pole);
        matched.enabled = true;
        // Lock ankle/wrist world orientation so lowering `body` keeps toes/soles pinned.
        matched.orientationEnabled = true;
        outMatchedPoses[control.name] = matched;
    }
    return true;
}

} // namespace RigAuthoring
