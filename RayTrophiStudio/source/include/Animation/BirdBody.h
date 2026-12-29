#pragma once
// Exact double-precision port of scripts/character/bird_rig.py and bird_body.py.
// Species dimensions and colours are read from JSON; no species names or constants live here.
#include "Animation/BodyCage.h"
#include "Animation/RigMotionSolver.h"
#include "json.hpp"
#include <array>
#include <string>
#include <vector>

namespace BirdBody {

using V3 = RigMotion::V3;
using M3 = RigMotion::M3;

struct Frame {
    M3 R;
    V3 o;
};

struct WingPose {
    double fold = 0.0;
    double elev = 0.0;
    double sweep = 0.0;
    double twist = 0.0;
    double hand = 0.0;
    double roll = 0.0;
    double spreadp = 0.0;
    double lift = 0.0;
};

struct LegPose {
    double hip = 0.0;
    double knee = 0.0;
    double ankle = 0.0;
    double foot = 0.0;
    double curl = 0.0;
};

struct PoseParams {
    M3 R;
    V3 at{0.0, 0.0, 0.0};
    std::array<double, 3> neck{0.0, 0.0, 0.0};
    double head = 0.0;
    double pull = 0.0;
    double yaw = 0.0;
    double gape = 0.0;
    double blink = 0.0;
    double tail = 0.0;
    double fan = 0.0;
    WingPose wing;
    bool hasRightWing = false;
    WingPose wingRight;
    std::array<LegPose, 2> leg;
};

struct BillSpec {
    double z = 0.0;
    double y = 0.0;
    double size = 1.0;
    std::vector<std::array<double, 2>> top, cut, under;
    std::vector<double> w, uw;
};

struct LegSpec {
    V3 hip;
    double femur = 0.0, tibia = 0.0, tarsus = 0.0;
    std::vector<double> toes;
    double thick = 1.0, claw = 1.0, thigh = 1.0, splay = 0.0, boot = 0.0;
    double sole = 0.0, toe = 0.0, talon = 0.0, web = 0.0;
    std::vector<double> spread;
};

struct Species {
    std::vector<std::array<double, 5>> trunk;
    std::array<double, 4> neck{0.0, 0.0, 0.0, 0.0};
    double headY = 0.0;
    BillSpec bill;
    V3 eyePos;
    V3 eyeAim{0.93, 0.02, 0.36};
    double eyeRadius = 0.005;
    double facialDisc = 0.0;
    double gonysSpot = 0.0;
    double neckRing = 0.0;
    int wingtipBlack = 0;
    V3 shoulder, shoulderFolded;
    std::array<double, 4> arm{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> spread{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> folded{0.0, 0.0, 0.0, 0.0};
    std::vector<double> primaries, secondaries, tertials, tail;
    V3 tailRoot;
    LegSpec leg;
    double width = 1.0, slot = 0.44, cere = 0.0, feathersTo = 0.128;
    double brow = 0.0, tailWidth = 1.0, scale = 1.0;
    double standPitch = 32.0;
    std::array<double, 3> standNeck{0.0, 0.0, 0.0};
    double standHead = 0.0;
    LegPose standLegs;
    double flyAmp = 1.0, flyFan = 0.22, flyGlideFan = 0.35;
    double flyDihedral = 7.0, flyTips = 2.0;
    double colorLine = 0.0;
    double z0 = 0.11, z1 = 0.235, y0 = -0.0525, y1 = 0.0725;
    V3 colorBack{0.022, 0.024, 0.031};
    V3 colorBelly{0.020, 0.021, 0.026};
    V3 colorHead{0.022, 0.024, 0.030};
    V3 colorCovert{0.022, 0.024, 0.034};
    V3 colorFlight{0.018, 0.020, 0.030};
    V3 colorLeg{0.022, 0.022, 0.023};
    V3 colorBill{0.020, 0.020, 0.021};
    V3 colorIris{0.030, 0.016, 0.008};
    V3 colorMark{0.012, 0.012, 0.016};
};

bool parseSpecies(const nlohmann::json& doc, Species& out, std::string& error);

void names(const Species& spec, std::vector<std::string>& outNames, std::vector<int>& outParents);
std::vector<Frame> bodyFrames(const Species& spec, const PoseParams& q);
std::vector<Frame> worldFrames(const Species& spec, const PoseParams& q);

PoseParams standPose(const Species& spec);
PoseParams flyPose(const Species& spec, double phase, double power = 1.0,
                   double pitch = 4.0, double bank = 0.0);
PoseParams settlePose(const Species& spec, double u, const PoseParams& base);

bool build(const nlohmann::json& bodyDoc, const RigMotion::Rig& rig,
           std::vector<RigBody::Part>& output, std::string& error);
bool buildLod(const nlohmann::json& bodyDoc, int lod,
              std::vector<RigBody::Part>& output, std::string& error);

} // namespace BirdBody
