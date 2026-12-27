#pragma once

#include "Api/RtApiResult.h"
#include "DNA/MeshShapes.h"

#include <cstddef>
#include <string>
#include <vector>

namespace rtapi {

struct MeshShapeInfo {
    std::string name;
    std::string kind;
    float weight = 0.0f;
    std::size_t delta_count = 0;
    std::string joint;
    Vec3 axis;
    float start_degrees = 0.0f;
    float end_degrees = 0.0f;
};

Result listMeshShapes(const std::string& object, std::vector<MeshShapeInfo>& out);
Result addMeshShape(const std::string& object, const DNA::MeshShape& shape,
                    std::size_t& out_index);
Result setMeshShapeWeight(const std::string& object, const std::string& shape,
                          float weight);

} // namespace rtapi
