#include "PlantBranchControlPoints.h"
#include "../RayTrophiStudio/source/src/Vegetation/PlantDrawSurface.h"

#include <cstddef>
#include <algorithm>
#include <string>
#include <vector>

struct TestPoint {
    float x = 0;
    float y = 0;
    float z = 0;

    constexpr float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr TestPoint operator-(TestPoint b) const { return {x - b.x, y - b.y, z - b.z}; }
    constexpr float dot(TestPoint b) const { return x * b.x + y * b.y + z * b.z; }
    constexpr TestPoint cross(TestPoint b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
};

namespace {
constexpr void check(bool condition, const char* message) {
    if (!condition) {
        throw std::string(message);
    }
}
}

constexpr bool checkSurface() {
    Vegetation::PlantDrawSurface bark;
    bark.positions = {-1, 0, -1, 1, 0, -1, -1, 2, -1, 1, 2, -1,
                      -1, 0,  1, 1, 0,  1, -1, 2,  1, 1, 2,  1};
    bark.add(0, 2, 2);
    bark.add(4, 2, 2);
    Vegetation::PlantDrawSurface::Hit hit;
    check(bark.nearest(TestPoint{0, 0.5f, 5}, TestPoint{0, 0, -1}, hit) &&
          hit.axis == 1 && hit.distance == 4 && hit.blend == 0.25f, "near bark wins");
    check(bark.nearest(TestPoint{0, 1.5f, -5}, TestPoint{0, 0, 1}, hit) &&
          hit.axis == 0 && hit.distance == 4 && hit.blend == 0.75f, "reverse view");
    check(bark.nearest(TestPoint{2, 1, 5}, TestPoint{-0.5f, 0, -1}, hit) &&
          hit.axis == 1 && hit.blend == 0.5f, "perspective ray on shared edge");
    check(!bark.nearest(TestPoint{3, 1, 5}, TestPoint{0, 0, -1}, hit), "off silhouette");
    check(!bark.nearest(TestPoint{0, 1, 5}, TestPoint{0, 0, 1}, hit), "behind eye");
    return true;
}

static_assert(checkSurface());

int main() {
    check(visibleBranchControlIndices(std::vector<TestPoint>{}).empty(), "empty branch has no handles");
    const std::vector<TestPoint> straight = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}};
    check(visibleBranchControlIndices(straight) == std::vector<std::size_t>({0, 3}),
          "straight runs hide redundant points");
    check(visibleBranchControlIndices(straight, 9, true) ==
              std::vector<std::size_t>({0, 1, 2, 3}),
          "detail mode includes even collinear samples");
    const std::vector<TestPoint> corner = {
        {0, 0, 0}, {1, 0, 0}, {2, 3, 0}, {3, 0, 0}, {4, 0, 0}};
    const auto cornerIndices = visibleBranchControlIndices(corner);
    check(std::find(cornerIndices.begin(), cornerIndices.end(), 2) != cornerIndices.end(),
          "largest local corner remains visible");
    std::vector<TestPoint> longBranch;
    for (int i = 0; i < 32; ++i) {
        longBranch.push_back({static_cast<float>(i), i == 16 ? 2.0f : 0.0f, 0.0f});
    }
    const auto indices = visibleBranchControlIndices(longBranch);
    check(indices.size() <= 9 && indices.size() >= 3,
          "long branch is reduced to at most nine meaningful handles");
    check(indices.front() == 0 && indices.back() == 31, "endpoints remain selectable");
    check(std::find(indices.begin(), indices.end(), 16) != indices.end(),
          "long branch corner remains visible");
    for (std::size_t i = 1; i < indices.size(); ++i) {
        check(indices[i] > indices[i - 1], "display indices stay ordered and unique");
    }
    check(visibleBranchControlIndices(longBranch, 1) == std::vector<std::size_t>({0}),
          "single handle mode is deterministic");
    return 0;
}
