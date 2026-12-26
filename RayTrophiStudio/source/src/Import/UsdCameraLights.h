#pragma once
#include <array>
#include <map>
#include <string>
#include <vector>

namespace StudioUsd {
// Column-vector world transforms in metres. Cameras and emitters face -Z.
using ViewMatrix = std::array<float, 16>;
struct LensSample {
    ViewMatrix pose{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float verticalFov = 45, aspect = 1.7777778f, focalMm = 50;
    float nearClip = .01f, farClip = 20000, focus = 10, fStop = 0;
    float targetDistance = 10, orthoHeight = 10;
    bool ortho = false;
};

struct ViewCamera {
    std::string name;
    LensSample lens;
    std::map<double, LensSample> keys;
    bool active = false;
    float storedFStop = 0;
    int blades = 6;
};

enum class LampShape { Point, Spot, Sun, Rectangle };
struct LampSample {
    ViewMatrix pose{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    std::array<float, 3> color{1,1,1};
    float power = 1;
};

struct ViewLamp {
    std::string name;
    LampShape shape = LampShape::Point;
    LampSample value;
    std::map<double, LampSample> keys;
    float radius = 0, cone = 45, softness = .1f, width = 1, height = 1;
    bool shadows = true;
};

struct CameraLights {
    std::vector<ViewCamera> cameras;
    std::vector<ViewLamp> lights;
    size_t viewSamples = 0, unsupportedLights = 0;
};
}
