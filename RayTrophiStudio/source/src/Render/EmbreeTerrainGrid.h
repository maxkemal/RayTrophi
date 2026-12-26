#pragma once
// A terrain inside the Embree scene, stored as blocks of grid cells instead of triangles.
//
// A 4k terrain is 33M triangles; as an Embree triangle mesh it costs 4-5 GB of system memory
// for structures that only answer picking rays while the GPU renders. Here Embree sees one box
// per 8x8 cells and the callback tests the real mesh triangles of that block, read from the
// mesh itself. Hits report the mesh face index, so results match the triangle path exactly.
#include <embree4/rtcore.h>
#include "TriangleMesh.h"
#include "MaterialManager.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

struct EmbreeTerrainGrid {
    static constexpr uint32_t kBlock = 8;

    std::shared_ptr<TriangleMesh> mesh;
    uint32_t width = 0;   // vertices per row
    uint32_t height = 0;  // rows
    uint32_t blocksX = 0;
    uint32_t blocksZ = 0;
    Matrix4x4 xform;
    Matrix4x4 inverse;
    unsigned geomId = RTC_INVALID_GEOMETRY_ID;

    const Vec3* positions() const {
        const Vec3* p = mesh->geometry->get_positions_orig();
        return p ? p : mesh->geometry->get_attribute_data<Vec3>("P");
    }

    static void corners(uint32_t face, uint32_t w, uint32_t& a, uint32_t& b, uint32_t& c) {
        const uint32_t cell = face / 2, x = cell % (w - 1), z = cell / (w - 1);
        a = z * w + x;
        b = (face & 1) ? a + w : a + w + 1;
        c = (face & 1) ? a + w + 1 : a + 1;
    }

    // Null when the mesh is not the row-major grid TerrainManager writes; the caller then
    // builds it as ordinary triangles.
    static std::unique_ptr<EmbreeTerrainGrid> create(const std::shared_ptr<TriangleMesh>& mesh) {
        if (!mesh || mesh->terrain_id < 0 || !mesh->geometry || mesh->hasSkinWeights()) return nullptr;
        const auto& index = mesh->geometry->indices;
        const size_t vertices = mesh->num_vertices();
        if (index.size() < 6 || index[0] != 0 || index[4] < 2) return nullptr;
        auto grid = std::make_unique<EmbreeTerrainGrid>();
        grid->mesh = mesh;
        grid->width = index[4];
        grid->height = static_cast<uint32_t>(vertices / grid->width);
        const size_t faces = size_t(grid->width - 1) * (grid->height - 1) * 2;
        if (grid->height < 2 || size_t(grid->width) * grid->height != vertices ||
            index.size() != faces * 3 || !grid->positions()) return nullptr;
        bool regular = true;
        #pragma omp parallel for schedule(static) reduction(&&:regular)
        for (int64_t f = 0; f < static_cast<int64_t>(faces); ++f) {
            uint32_t a, b, c;
            corners(static_cast<uint32_t>(f), grid->width, a, b, c);
            regular = regular && index[f * 3] == a && index[f * 3 + 1] == b && index[f * 3 + 2] == c;
        }
        if (!regular) return nullptr;
        grid->blocksX = (grid->width - 1 + kBlock - 1) / kBlock;
        grid->blocksZ = (grid->height - 1 + kBlock - 1) / kBlock;
        grid->syncTransform();
        return grid;
    }

    bool syncTransform() {
        const Matrix4x4 now = mesh->transform ? mesh->transform->getFinal() : Matrix4x4::identity();
        if (geomId != RTC_INVALID_GEOMETRY_ID && now == xform) return false;
        xform = now;
        inverse = now.inverse();
        return true;
    }

    void attach(RTCDevice device, RTCScene scene) {
        RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_USER);
        rtcSetGeometryUserPrimitiveCount(geom, blocksX * blocksZ);
        rtcSetGeometryUserData(geom, this);
        rtcSetGeometryBoundsFunction(geom, bounds, nullptr);
        rtcSetGeometryIntersectFunction(geom, intersect);
        rtcSetGeometryMask(geom, 0x01);  // surfaces
        rtcCommitGeometry(geom);
        geomId = rtcAttachGeometry(scene, geom);
        rtcReleaseGeometry(geom);
    }

    uint16_t materialOf(uint32_t face) const {
        uint32_t a, b, c;
        corners(face, width, a, b, c);
        const uint16_t* ids = mesh->geometry->get_attribute_data<uint16_t>("materialID");
        return ids && ids[a] != MaterialManager::INVALID_MATERIAL_ID ? ids[a] : uint16_t(0);
    }

    static void bounds(const RTCBoundsFunctionArguments* args) {
        const auto& g = *static_cast<const EmbreeTerrainGrid*>(args->geometryUserPtr);
        const Vec3* p = g.positions();
        const uint32_t x0 = (args->primID % g.blocksX) * kBlock, z0 = (args->primID / g.blocksX) * kBlock;
        const uint32_t x1 = (std::min)(x0 + kBlock, g.width - 1), z1 = (std::min)(z0 + kBlock, g.height - 1);
        Vec3 lo((std::numeric_limits<float>::max)()), hi(-(std::numeric_limits<float>::max)());
        for (uint32_t z = z0; z <= z1; ++z) {
            for (uint32_t x = x0; x <= x1; ++x) {
                const Vec3 v = g.xform.transform_point(p[size_t(z) * g.width + x]);
                lo = Vec3::min(lo, v);
                hi = Vec3::max(hi, v);
            }
        }
        // A flat block would be a zero-height box that rounding can miss.
        constexpr float kPad = 1.0e-3f;
        args->bounds_o->lower_x = lo.x - kPad; args->bounds_o->upper_x = hi.x + kPad;
        args->bounds_o->lower_y = lo.y - kPad; args->bounds_o->upper_y = hi.y + kPad;
        args->bounds_o->lower_z = lo.z - kPad; args->bounds_o->upper_z = hi.z + kPad;
    }

    static void intersect(const RTCIntersectFunctionNArguments* args) {
        const auto& g = *static_cast<const EmbreeTerrainGrid*>(args->geometryUserPtr);
        const Vec3* p = g.positions();
        RTCRayN* ray = RTCRayHitN_RayN(args->rayhit, args->N);
        RTCHitN* hit = RTCRayHitN_HitN(args->rayhit, args->N);
        const uint32_t x0 = (args->primID % g.blocksX) * kBlock, z0 = (args->primID / g.blocksX) * kBlock;
        const uint32_t x1 = (std::min)(x0 + kBlock, g.width - 1), z1 = (std::min)(z0 + kBlock, g.height - 1);
        for (unsigned i = 0; i < args->N; ++i) {
            if (!args->valid[i]) continue;
            // The direction is not renormalised, so t stays the world ray parameter.
            const Vec3 o = g.inverse.transform_point(Vec3(RTCRayN_org_x(ray, args->N, i),
                RTCRayN_org_y(ray, args->N, i), RTCRayN_org_z(ray, args->N, i)));
            const Vec3 d = g.inverse.transform_vector(Vec3(RTCRayN_dir_x(ray, args->N, i),
                RTCRayN_dir_y(ray, args->N, i), RTCRayN_dir_z(ray, args->N, i)));
            const float tnear = RTCRayN_tnear(ray, args->N, i);
            for (uint32_t z = z0; z < z1; ++z) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const uint32_t cell = z * (g.width - 1) + x;
                    for (uint32_t side = 0; side < 2; ++side) {
                        const uint32_t face = cell * 2 + side;
                        uint32_t a, b, c;
                        corners(face, g.width, a, b, c);
                        const Vec3 e1 = p[b] - p[a], e2 = p[c] - p[a];
                        const Vec3 h = Vec3::cross(d, e2);
                        const float det = Vec3::dot(e1, h);
                        if (det == 0.0f) continue;
                        const float inv = 1.0f / det;
                        const Vec3 s = o - p[a];
                        const float u = Vec3::dot(s, h) * inv;
                        const Vec3 q = Vec3::cross(s, e1);
                        const float v = Vec3::dot(d, q) * inv;
                        constexpr float kEdge = 1.0e-5f;  // closes the seam between neighbours
                        if (u < -kEdge || v < -kEdge || u + v > 1.0f + kEdge) continue;
                        const float t = Vec3::dot(e2, q) * inv;
                        if (!(t > tnear && t < RTCRayN_tfar(ray, args->N, i))) continue;
                        const Vec3 n = Vec3::cross(e1, e2);
                        RTCRayN_tfar(ray, args->N, i) = t;
                        RTCHitN_u(hit, args->N, i) = u;
                        RTCHitN_v(hit, args->N, i) = v;
                        RTCHitN_Ng_x(hit, args->N, i) = n.x;
                        RTCHitN_Ng_y(hit, args->N, i) = n.y;
                        RTCHitN_Ng_z(hit, args->N, i) = n.z;
                        RTCHitN_geomID(hit, args->N, i) = args->geomID;
                        RTCHitN_primID(hit, args->N, i) = face;
                        RTCHitN_instID(hit, args->N, i, 0) = args->context
                            ? args->context->instID[0] : RTC_INVALID_GEOMETRY_ID;
                    }
                }
            }
        }
    }
};
