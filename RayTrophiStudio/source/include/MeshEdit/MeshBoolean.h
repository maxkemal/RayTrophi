#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Union, difference and intersection of two closed meshes. Plain arrays only: no scene, no
// TriangleMesh, so it can be tested outside the engine.
namespace MeshEdit {

enum class BooleanOperation : uint8_t { Union, Difference, Intersection };

struct BooleanMesh {
    std::vector<float> positions;    // 3 per vertex
    std::vector<float> normals;      // 3 per vertex
    std::vector<float> uvs;          // 2 per vertex
    std::vector<uint16_t> materials; // 1 per vertex; a triangle uses its first corner's
    std::vector<uint32_t> indices;   // 3 per triangle
};

struct BooleanReport {
    double volume_before = 0; // of the target, in its own units
    double volume_after = 0;
    size_t pieces = 0;
    std::vector<std::string> warnings;
};

const char* booleanOperationName(BooleanOperation operation);
bool parseBooleanOperation(const std::string& text, BooleanOperation& out);

// Both meshes must be in the same space. On failure `out` is untouched and `error` says which mesh
// is the problem and what would fix it.
bool meshBoolean(const BooleanMesh& target, const BooleanMesh& cutter, BooleanOperation operation,
                 BooleanMesh& out, BooleanReport& report, std::string& error);

} // namespace MeshEdit
