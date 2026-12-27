#pragma once
// Whole-body motion solver for legged characters: digitigrade legs, gaits and grounded actions.
// Engine independent and double precision. The reference is scripts/character/rig_motion.py and
// rig_actions.py; scripts/character/check_port.py compares both. Rigs and motions are data
// (assets/characters), so no species name belongs here.
#include "json.hpp"
#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace RigMotion {
struct V3 {
    double x = 0, y = 0, z = 0;
};
struct M3 {
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};

struct Contact {
    int joint = -1;
    V3 offset; // In the joint's rest frame.
    double radius = 0;
};

// Rest pose in metres of the reference size: +Y up, +Z forward, ground at y = 0, no rotations.
struct Rig {
    std::vector<std::string> names; // Parents come first; names are anatomy roles.
    std::vector<int> parent;
    std::vector<V3> rest;
    std::map<std::string, std::pair<double, double>> limits;
    std::vector<Contact> body, limb;
    bool isBird = false;
    nlohmann::json birdSpec;

    int index(const std::string &name) const;
};

// Reads a raytrophi.rig document and mirrors its left side.
bool readRig(const nlohmann::json &document, Rig &output, std::string &error);

struct Frame {
    std::vector<V3> position;
    std::vector<M3> rotation; // World rotation relative to rest.
};

class Motion {
  public:
    // gravityScale is 1 / size: a flight arc keeps real gravity on a larger or smaller body.
    bool prepare(const Rig &rig, const nlohmann::json &library, const std::string &name,
                 double gravityScale, std::string &error, double variation = 0,
                 int seed = 0, bool mirror = false, int cycles = 1);

    bool route(double slope, double radius, int cycles, const Motion* next, std::string& error);

    bool loops() const {
        return gait;
    }
    bool isBird() const {
        return bird;
    }
    double seconds() const {
        return length;
    }
    double stride() const {
        return travel;
    }
    // Any time inside the clip; gaits wrap around.
    Frame sample(double seconds) const;
    // The solver's own frames, used for measurement and the comparison with the reference.
    const std::vector<Frame> &frames() const {
        return solved;
    }
    const nlohmann::json &report() const {
        return measured;
    }

  private:
    Rig rig;
    nlohmann::json recipe, measured;
    std::vector<Frame> solved;
    std::array<std::vector<double>, 2> earSwing;
    bool gait = false;
    bool bird = false;
    bool reflected = false;
    int period = 1;
    double length = 0, travel = 0;
    std::string birdKind;
    double birdPower = 1.0, birdPitch = 4.0, birdBank = 0.0, birdFrom = 0.0, birdTo = 1.0;
    std::vector<M3> birdRestRot;
};
} // namespace RigMotion
