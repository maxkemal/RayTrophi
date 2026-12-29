#include "Animation/ControlSpace.h"
#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using namespace ControlSpace;
    Track track;
    Scene scene;
    auto world = Matrix4x4::translation(1, 2, 3) * Matrix4x4::rotationY(1.2f);
    scene.world["p"] = Matrix4x4::translation(4, -3, 2) *
        Matrix4x4::rotationZ(0.4f) * Matrix4x4::scaling(-2, 0.3f, 3);
    int frame = 5;
    for (Kind kind : {Kind::Root, Kind::Body, Kind::Chest, Kind::Head, Kind::Object,
                      Kind::World}) {
        Parent parent{kind, kind == Kind::World ? "" : "p"};
        assert(key(track, frame, "paw", world, parent, scene));
        assert(track.at(frame - 1).parent.kind != kind);
        assert(track.at(frame).parent.kind == kind);
        Matrix4x4 after;
        assert(evaluate(track.at(frame + 1), scene, after));
        assert((world.transform_point(Vec3()) - after.transform_point(Vec3())).length()
            < 0.0001f);
        for (Vec3 axis : {Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)}) {
            Vec3 a = world.transform_vector(axis);
            Vec3 b = after.transform_vector(axis);
            assert(std::atan2(Vec3::cross(a, b).length(), Vec3::dot(a, b)) < 0.00087266f);
        }
        frame += 2;
    }
    Parent p{Kind::Object, "p"};
    scene.parents = {{"p", "x"}, {"x", "paw"}};
    assert(!key(track, 5, "paw", world, p, scene));
    scene.parents["x"] = "p";
    assert(!key(track, 5, "paw", world, p, scene));
    scene.parents.clear();
    scene.world["p"] = Matrix4x4::scaling(0, 1, 1);
    assert(!key(track, 5, "paw", world, p, scene));
    assert(track.at(5).parent.kind == Kind::Root);
    assert(track.keys.size() == 6);

    const auto distant = Matrix4x4::translation(5000.0f, -5000.0f, 5000.0f) *
        Matrix4x4::rotationY(0.8f);
    scene.world["p"] = Matrix4x4::translation(4999.25f, -4997.1f, 5002.6f) *
        Matrix4x4::rotationZ(0.37f) * Matrix4x4::scaling(-2, 0.3f, 3);
    Parent worldParent{Kind::Object, "p"};
    assert(key(track, 100, "distant_paw", distant, worldParent, scene));
    Matrix4x4 distantAfter;
    assert(evaluate(track.at(100), scene, distantAfter));
    assert((distant.transform_point(Vec3()) - distantAfter.transform_point(Vec3())).length()
        < 0.005f);

    const size_t keyCount = track.keys.size();
    auto nanWorld = distant;
    nanWorld.m[0][3] = std::numeric_limits<float>::quiet_NaN();
    assert(!key(track, 101, "nan_paw", nanWorld, worldParent, scene));
    assert(track.keys.size() == keyCount);
}
