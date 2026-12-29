#include "Animation/ControlConstraints.h"
#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using namespace ControlConstraints;
    std::string error;
    Poses poses;
    poses["a"].position = Vec3(0, 0, 0);
    poses["b"].position = Vec3(4, 0, 0);
    poses["c"].position = Vec3(8, 0, 0);
    Rule follow{Kind::Position, "b", 0.5f};
    Rule limit{Kind::Limit};
    limit.minimum = Vec3(-1, -1, -1);
    limit.maximum = Vec3(3, 1, 1);
    Stacks stack{{"a", {follow, limit}}, {"b", {{Kind::Position, "c"}}}};
    assert(solve(poses, stack, {}, error) && poses["a"].position.x == 3);
    poses["a"].position = Vec3();
    stack["a"] = {limit, follow};
    assert(solve(poses, stack, {}, error) && poses["a"].position.x == 4);
    stack["c"] = {{Kind::Aim, "a"}};
    assert(!solve(poses, stack, {}, error) && error == "constraint cycle");
    assert(poses["a"].position.x == 4);
    Rule distance{Kind::Distance, "b"};
    distance.distance = 1;
    assert(solve(poses, {{"a", {distance, {Kind::Aim, "b"}}}}, {}, error));
    assert(poses["a"].position.x == 7);
    assert(poses["a"].rotation.rotate(Vec3(0, 0, 1)).x > 0.999f);
    poses["b"].scale = Vec3(-3, 2, 1);
    for (auto type : {Kind::Position, Kind::Rotation, Kind::Scale, Kind::Distance, Kind::Aim}) {
        Rule rule{type, "b"};
        assert(maintainOffset(rule, poses["a"], poses["b"]));
        assert(solve(poses, {{"a", {rule}}}, {}, error));
        assert(poses["a"].position.x == 7 && poses["a"].scale.x == 1);
        assert(poses["a"].rotation.rotate(Vec3(0, 0, 1)).x > 0.999f);
    }
    Rule surface{Kind::Surface};
    surface.axis = Vec3(0, 1, 0);
    surface.distance = 0.5f;
    auto ground = [](Vec3 query, Vec3& point, Vec3& normal) {
        point = Vec3(query.x, 2, query.z);
        normal = Vec3(0, 2, 0);
        return true;
    };
    assert(!solve(poses, {{"a", {surface}}}, {}, error));
    assert(solve(poses, {{"a", {surface}}}, ground, error));
    assert(poses["a"].position.y == 2.5f);
    assert(!solve(poses, {{"a", {{Kind::Scale, "missing"}}}}, {}, error));

    auto nanPoses = poses;
    nanPoses["a"].position.x = std::numeric_limits<float>::quiet_NaN();
    assert(!solve(nanPoses, {{"a", {{Kind::Position, "b"}}}}, {}, error));
    assert(std::isnan(nanPoses["a"].position.x));

    auto finitePoses = poses;
    Rule nanRule{Kind::Position, "b"};
    nanRule.weight = std::numeric_limits<float>::quiet_NaN();
    assert(!solve(finitePoses, {{"a", {nanRule}}}, {}, error));
}
