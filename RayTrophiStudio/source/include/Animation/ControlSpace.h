#pragma once

#include "Matrix4x4.h"
#include <map>
#include <string>

namespace ControlSpace {
enum class Kind { World, Root, Body, Chest, Head, Object };

struct Parent {
    Kind kind = Kind::World;
    std::string id; // Stable node ID, empty only for World.
};

struct Binding {
    Parent parent;
    Matrix4x4 local; // Keep full affine offset, including shear and reflections.
};

using Parents = std::map<std::string, std::string>;
struct Scene {
    std::map<std::string, Matrix4x4> world;
    Parents parents; // Complete child -> parent graph at the evaluated frame.
};

struct Track {
    Binding initial;
    std::map<int, Binding> keys;
    const Binding& at(int frame) const; // Step semantics, inclusive.
};

bool evaluate(const Binding& binding, const Scene& scene, Matrix4x4& world);

// Supply the evaluated control world transform (including animation) at the switch.
// On failure, binding/track is untouched. Revalidate animated parent graphs at playback.
bool switchTo(const std::string& control, const Matrix4x4& world, const Parent& target,
              const Scene& scene, Binding& result);
bool key(Track& track, int frame, const std::string& control, const Matrix4x4& world,
         const Parent& target, const Scene& scene);
bool wouldCycle(const std::string& control, const std::string& target, const Parents& parents);
}
