#pragma once

#include "Vec3.h"
#include <cstdint>
#include <string>
#include <vector>

struct SceneData;
class Matrix4x4;
namespace DNA {
bool driveCorrectives(SceneData& scene, size_t modelIndex, const std::vector<Matrix4x4>& palette);
struct ShapeDelta {
    uint32_t vertex = 0;
    Vec3 position{};
    Vec3 normal{};
};

struct MeshShape {
    std::string name;
    std::string kind = "expression";
    float weight = 0;
    std::vector<ShapeDelta> deltas;
    std::string joint;
    Vec3 axis{1, 0, 0};
    float start_degrees = 0;
    float end_degrees = 90;
};

class GeometryDetail;
struct ShapeBase {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;

    void evaluate(const GeometryDetail& geometry, const Vec3*& p, const Vec3*& n);
};

uint64_t shapeHash(const GeometryDetail& geometry, uint64_t seed);
}
