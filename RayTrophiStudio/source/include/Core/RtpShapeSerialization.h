#pragma once

#include <cstdint>
#include <istream>
#include <ostream>

namespace DNA {
class GeometryDetail;
}

namespace RtpShapeSerialization {

constexpr uint32_t kMaxMeshShapes = 1'000'000;
constexpr uint32_t kMaxShapeDeltas = 4'000'000;

bool write(std::ostream& out, const DNA::GeometryDetail& geometry);
bool read(std::istream& in, DNA::GeometryDetail& geometry, uint32_t vertex_count);

} // namespace RtpShapeSerialization
