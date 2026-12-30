#include "Core/RtpShapeSerialization.h"

#include "DNA/GeometryDetail.h"
#include "DNA/MeshShapes.h"

#include <cmath>
#include <limits>
#include <string>

namespace RtpShapeSerialization {
namespace {

constexpr uint32_t kMaxShapeStringBytes = (std::numeric_limits<uint16_t>::max)();

bool finiteVec3(const Vec3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

bool validShape(const DNA::MeshShape& shape, uint32_t vertex_count) {
    if (!std::isfinite(shape.weight) || !std::isfinite(shape.start_degrees) ||
        !std::isfinite(shape.end_degrees) || !finiteVec3(shape.axis)) {
        return false;
    }
    if (shape.kind != "expression" && shape.kind != "corrective" && shape.kind != "body")
        return false;
    for (const DNA::ShapeDelta& delta : shape.deltas) {
        if (delta.vertex >= vertex_count || !finiteVec3(delta.position) ||
            !finiteVec3(delta.normal)) {
            return false;
        }
    }
    return true;
}

bool writeString(std::ostream& out, const std::string& value) {
    if (value.size() > kMaxShapeStringBytes)
        return false;
    const uint16_t length = static_cast<uint16_t>(value.size());
    out.write(reinterpret_cast<const char*>(&length), sizeof(length));
    if (length != 0)
        out.write(value.data(), length);
    return static_cast<bool>(out);
}

bool readString(std::istream& in, std::string& value) {
    uint16_t length = 0;
    in.read(reinterpret_cast<char*>(&length), sizeof(length));
    if (!in)
        return false;
    value.assign(length, '\0');
    if (length != 0)
        in.read(value.data(), length);
    return static_cast<bool>(in);
}

} // namespace

bool write(std::ostream& out, const DNA::GeometryDetail& geometry) {
    // Skin sway shapes are derived runtime controls, never authored shapes.
    uint32_t shape_count = 0;
    for (const auto& shape : geometry.shapes)
        if (shape.kind != "flesh_swing_runtime") ++shape_count;
    if (shape_count > kMaxMeshShapes)
        return false;
    const uint32_t vertex_count =
        static_cast<uint32_t>(geometry.get_vertex_count());
    out.write(reinterpret_cast<const char*>(&shape_count), sizeof(shape_count));
    uint64_t total_deltas = 0;
    for (const DNA::MeshShape& shape : geometry.shapes) {
        if (shape.kind == "flesh_swing_runtime") continue;
        total_deltas += shape.deltas.size();
        if (total_deltas > kMaxShapeDeltas) return false;
        if (shape.deltas.size() > kMaxShapeDeltas || !validShape(shape, vertex_count) ||
            !writeString(out, shape.name) || !writeString(out, shape.kind)) {
            return false;
        }
        out.write(reinterpret_cast<const char*>(&shape.weight), sizeof(shape.weight));
        if (!writeString(out, shape.joint))
            return false;
        out.write(reinterpret_cast<const char*>(&shape.axis), sizeof(shape.axis));
        out.write(reinterpret_cast<const char*>(&shape.start_degrees),
                  sizeof(shape.start_degrees));
        out.write(reinterpret_cast<const char*>(&shape.end_degrees),
                  sizeof(shape.end_degrees));
        const uint32_t delta_count = static_cast<uint32_t>(shape.deltas.size());
        out.write(reinterpret_cast<const char*>(&delta_count), sizeof(delta_count));
        for (const DNA::ShapeDelta& delta : shape.deltas) {
            out.write(reinterpret_cast<const char*>(&delta.vertex), sizeof(delta.vertex));
            out.write(reinterpret_cast<const char*>(&delta.position), sizeof(delta.position));
            out.write(reinterpret_cast<const char*>(&delta.normal), sizeof(delta.normal));
        }
    }
    return static_cast<bool>(out);
}

bool read(std::istream& in, DNA::GeometryDetail& geometry, uint32_t vertex_count) {
    uint32_t shape_count = 0;
    in.read(reinterpret_cast<char*>(&shape_count), sizeof(shape_count));
    if (!in || shape_count > kMaxMeshShapes)
        return false;
    geometry.shapes.clear();
    geometry.shapes.reserve(shape_count);
    uint64_t total_deltas = 0;
    for (uint32_t i = 0; i < shape_count; ++i) {
        DNA::MeshShape shape;
        if (!readString(in, shape.name) || !readString(in, shape.kind))
            return false;
        in.read(reinterpret_cast<char*>(&shape.weight), sizeof(shape.weight));
        if (!readString(in, shape.joint))
            return false;
        in.read(reinterpret_cast<char*>(&shape.axis), sizeof(shape.axis));
        in.read(reinterpret_cast<char*>(&shape.start_degrees), sizeof(shape.start_degrees));
        in.read(reinterpret_cast<char*>(&shape.end_degrees), sizeof(shape.end_degrees));
        uint32_t delta_count = 0;
        in.read(reinterpret_cast<char*>(&delta_count), sizeof(delta_count));
        total_deltas += delta_count;
        if (!in || total_deltas > kMaxShapeDeltas)
            return false;
        shape.deltas.resize(delta_count);
        for (DNA::ShapeDelta& delta : shape.deltas) {
            in.read(reinterpret_cast<char*>(&delta.vertex), sizeof(delta.vertex));
            in.read(reinterpret_cast<char*>(&delta.position), sizeof(delta.position));
            in.read(reinterpret_cast<char*>(&delta.normal), sizeof(delta.normal));
        }
        if (!in || !validShape(shape, vertex_count))
            return false;
        geometry.shapes.push_back(std::move(shape));
    }
    return true;
}

} // namespace RtpShapeSerialization
