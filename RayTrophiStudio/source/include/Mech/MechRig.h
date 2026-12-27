#pragma once
#include "Matrix4x4.h"
#include "json.hpp"
#include <map>
#include <string>
#include <vector>

namespace Mech {
using Json = nlohmann::json;
using Channels = std::map<std::string, double>;

struct Body {
    std::string object;
    double mass = 1200.;
    Vec3 center_of_mass{0.f};
};

struct Part {
    std::string id, object, parent, joint = "fixed", channel, blur_part;
    Vec3 pivot{0.f}, axis{0.f, 1.f, 0.f};
    double min = -3.141592653589793, max = 3.141592653589793;
    double scale = 1., offset = 0., rate = 0.;
};

struct Wheel {
    std::string part;
    double radius = .35, width = .2, travel = .2, spring_hz = 2., damping = .7;
    double steer = 0., drive = 0., brake = 1., handbrake = 0.;
};

struct Engine {
    std::vector<std::pair<double, double>> torque_curve;
    double idle_rpm = 900., max_rpm = 6500., differential = 3.5;
    std::vector<double> gears{3.2, 2.1, 1.4, 1., .8};
};

struct Aero {
    Vec3 center{0.f}, normal{0.f, 1.f, 0.f}, chord{0.f, 0.f, 1.f};
    double area = 1., cl0 = .2, cl_alpha = 5., stall = .28, cd0 = .02, aspect = 8.;
    std::string control_part;
    double control_gain = 0.;
};

struct Thruster {
    std::string part, kind = "prop";
    Vec3 pivot{0.f}, axis{0.f, 0.f, 1.f};
    double max_force = 0., spool = .5;
};

struct Definition {
    Body body;
    std::vector<Part> parts;
    std::vector<Wheel> wheels;
    Engine engine;
    std::vector<Aero> aero;
    std::vector<Thruster> thrusters;
};

struct State {
    Channels values; // part id -> radians or metres; spin wrapped to [0, 2 pi)
    Channels derived; // wheel.N.spin (wrapped), wheel.N.travel, wheel.N.steer, engine.rpm
    std::map<std::string, bool> visible;
    double distance = 0., pitch = 0., roll = 0.;
};

struct Pose {
    std::map<std::string, Matrix4x4> local; // per part, relative to its parent
    Matrix4x4 tilt = Matrix4x4::identity();
};

bool parse(const Json& json, Definition& out, std::string& error);
Json serialize(const Definition& rig);
Json saveState(const State& state);
bool loadState(const Json& json, State& out, std::string& error);

// Each suspension sample is signed compression in metres relative to rest.
Pose evaluate(const Definition& rig, const Channels& channels, State& state,
              double dt, double signedDistance, const std::vector<double>& compression = {});
} // namespace Mech
