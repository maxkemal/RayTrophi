#include "Viewport/MeshletBuilder.h"
#include "Viewport/ScatterLodSimplifier.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace MeshletBuilder {
namespace {

bool fail(std::string* why, const std::string& msg) {
    if (why) *why = msg;
    return false;
}

std::uint32_t expandBits10(std::uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

std::uint32_t morton3D(float nx, float ny, float nz) {
    const auto q = [](float x) -> std::uint32_t {
        const float c = (std::max)(0.0f, (std::min)(1.0f, x));
        return static_cast<std::uint32_t>(c * 1023.0f);
    };
    return (expandBits10(q(nx)) << 2u) | (expandBits10(q(ny)) << 1u) | expandBits10(q(nz));
}

struct TriRef {
    std::uint32_t v[3] = {0, 0, 0};
    std::uint32_t matId = 0;
    std::uint32_t morton = 0;
    float normal[3] = {0.0f, 1.0f, 0.0f};
};

void emitMeshlet(const std::vector<float>& positions,
                 const std::vector<std::uint32_t>& mVerts,
                 const std::vector<std::uint8_t>& mTris,
                 const std::vector<float>& triNormals,
                 std::uint32_t matId,
                 std::uint32_t lodLevel,
                 float error,
                 float parentError,
                 DagOutput& out) {
    if (mTris.empty() || mVerts.empty()) return;

    MeshletDesc desc{};
    desc.vertexOffset = static_cast<std::uint32_t>(out.uniqueVertexIndices.size());
    desc.vertexCount = static_cast<std::uint32_t>(mVerts.size());
    desc.triangleOffset = static_cast<std::uint32_t>(out.localTriangleIndices.size());
    desc.triangleCount = static_cast<std::uint32_t>(mTris.size() / 3u);
    desc.lodLevel = lodLevel;
    desc.error = error;
    desc.parentError = parentError;
    desc.matId = matId;

    // Bounding sphere from AABB center + max vertex distance.
    float lo[3] = {1e30f, 1e30f, 1e30f};
    float hi[3] = {-1e30f, -1e30f, -1e30f};
    for (std::uint32_t vi : mVerts) {
        const float* p = positions.data() + static_cast<std::size_t>(vi) * 3u;
        for (int k = 0; k < 3; ++k) {
            lo[k] = (std::min)(lo[k], p[k]);
            hi[k] = (std::max)(hi[k], p[k]);
        }
    }
    desc.boundCenter[0] = 0.5f * (lo[0] + hi[0]);
    desc.boundCenter[1] = 0.5f * (lo[1] + hi[1]);
    desc.boundCenter[2] = 0.5f * (lo[2] + hi[2]);
    float maxR2 = 0.0f;
    for (std::uint32_t vi : mVerts) {
        const float* p = positions.data() + static_cast<std::size_t>(vi) * 3u;
        const float dx = p[0] - desc.boundCenter[0];
        const float dy = p[1] - desc.boundCenter[1];
        const float dz = p[2] - desc.boundCenter[2];
        maxR2 = (std::max)(maxR2, dx * dx + dy * dy + dz * dz);
    }
    desc.boundRadius = std::sqrt(maxR2);

    // Normal cone for backface cone culling.
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    const std::size_t nTris = triNormals.size() / 3u;
    for (std::size_t i = 0; i < nTris; ++i) {
        ax += triNormals[i * 3u + 0];
        ay += triNormals[i * 3u + 1];
        az += triNormals[i * 3u + 2];
    }
    const float aLen = std::sqrt(ax * ax + ay * ay + az * az);
    if (aLen > 1e-6f) {
        ax /= aLen; ay /= aLen; az /= aLen;
        desc.coneAxis[0] = ax;
        desc.coneAxis[1] = ay;
        desc.coneAxis[2] = az;
        float minDot = 1.0f;
        for (std::size_t i = 0; i < nTris; ++i) {
            const float d = ax * triNormals[i * 3u + 0] +
                            ay * triNormals[i * 3u + 1] +
                            az * triNormals[i * 3u + 2];
            minDot = (std::min)(minDot, d);
        }
        // Standard cone cutoff: sin(halfAngle) = sqrt(1 - minDot^2) when minDot > 0.1.
        desc.coneCutoff = (minDot > 0.1f)
            ? std::sqrt((std::max)(0.0f, 1.0f - minDot * minDot))
            : 1.0f;
    } else {
        desc.coneCutoff = 1.0f;
    }

    out.uniqueVertexIndices.insert(out.uniqueVertexIndices.end(), mVerts.begin(), mVerts.end());
    out.localTriangleIndices.insert(out.localTriangleIndices.end(), mTris.begin(), mTris.end());
    out.meshlets.push_back(desc);
}

std::uint32_t partitionLayer(const float* positions,
                             const std::uint32_t* matIds,
                             std::size_t vertexCount,
                             const std::uint32_t* indices,
                             std::size_t indexCount,
                             std::uint32_t baseVertexOffset,
                             std::uint32_t lodLevel,
                             float error,
                             float parentError,
                             DagOutput& out) {
    const std::size_t cornerCount = indices ? indexCount : vertexCount;
    const std::size_t triCount = cornerCount / 3u;
    if (triCount == 0) return 0u;

    float lo[3] = {1e30f, 1e30f, 1e30f};
    float hi[3] = {-1e30f, -1e30f, -1e30f};
    for (std::size_t v = 0; v < vertexCount; ++v) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = (std::min)(lo[k], positions[v * 3u + k]);
            hi[k] = (std::max)(hi[k], positions[v * 3u + k]);
        }
    }
    const float invSpan[3] = {
        (hi[0] - lo[0]) > 1e-6f ? (1.0f / (hi[0] - lo[0])) : 0.0f,
        (hi[1] - lo[1]) > 1e-6f ? (1.0f / (hi[1] - lo[1])) : 0.0f,
        (hi[2] - lo[2]) > 1e-6f ? (1.0f / (hi[2] - lo[2])) : 0.0f,
    };

    std::vector<TriRef> refs;
    refs.reserve(triCount);
    for (std::size_t t = 0; t < triCount; ++t) {
        const std::uint32_t i0 = indices ? indices[t * 3u + 0] : static_cast<std::uint32_t>(t * 3u + 0);
        const std::uint32_t i1 = indices ? indices[t * 3u + 1] : static_cast<std::uint32_t>(t * 3u + 1);
        const std::uint32_t i2 = indices ? indices[t * 3u + 2] : static_cast<std::uint32_t>(t * 3u + 2);
        if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) continue;
        const float* p0 = positions + static_cast<std::size_t>(i0) * 3u;
        const float* p1 = positions + static_cast<std::size_t>(i1) * 3u;
        const float* p2 = positions + static_cast<std::size_t>(i2) * 3u;
        const float cx = (p0[0] + p1[0] + p2[0]) * (1.0f / 3.0f);
        const float cy = (p0[1] + p1[1] + p2[1]) * (1.0f / 3.0f);
        const float cz = (p0[2] + p1[2] + p2[2]) * (1.0f / 3.0f);
        const float ex = p1[0] - p0[0], ey = p1[1] - p0[1], ez = p1[2] - p0[2];
        const float fx = p2[0] - p0[0], fy = p2[1] - p0[1], fz = p2[2] - p0[2];
        float nx = ey * fz - ez * fy;
        float ny = ez * fx - ex * fz;
        float nz = ex * fy - ey * fx;
        const float nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nLen > 1e-10f) { nx /= nLen; ny /= nLen; nz /= nLen; }
        else { nx = 0.0f; ny = 1.0f; nz = 0.0f; }

        TriRef tr;
        tr.v[0] = baseVertexOffset + i0;
        tr.v[1] = baseVertexOffset + i1;
        tr.v[2] = baseVertexOffset + i2;
        tr.matId = matIds ? matIds[i0] : 0u;
        tr.morton = morton3D((cx - lo[0]) * invSpan[0],
                             (cy - lo[1]) * invSpan[1],
                             (cz - lo[2]) * invSpan[2]);
        tr.normal[0] = nx; tr.normal[1] = ny; tr.normal[2] = nz;
        refs.push_back(tr);
    }

    // Sort by (matId, morton) so each meshlet has a single material & tight spatial bounds.
    std::sort(refs.begin(), refs.end(), [](const TriRef& a, const TriRef& b) {
        if (a.matId != b.matId) return a.matId < b.matId;
        return a.morton < b.morton;
    });

    const std::size_t startCount = out.meshlets.size();
    std::vector<std::uint32_t> mVerts;
    std::vector<std::uint8_t> mTris;
    std::vector<float> mNormals;
    std::unordered_map<std::uint32_t, std::uint8_t> vToLocal;
    mVerts.reserve(kMaxMeshletVertices);
    mTris.reserve(kMaxMeshletTriangles * 3u);
    mNormals.reserve(kMaxMeshletTriangles * 3u);
    vToLocal.reserve(kMaxMeshletVertices * 2u);

    std::uint32_t activeMat = refs.empty() ? 0u : refs[0].matId;
    auto flush = [&]() {
        if (!mTris.empty()) {
            emitMeshlet(out.positions, mVerts, mTris, mNormals, activeMat,
                        lodLevel, error, parentError, out);
        }
        mVerts.clear();
        mTris.clear();
        mNormals.clear();
        vToLocal.clear();
    };

    for (const TriRef& tr : refs) {
        std::uint32_t addedVerts = 0;
        for (int k = 0; k < 3; ++k) {
            if (vToLocal.find(tr.v[k]) == vToLocal.end()) ++addedVerts;
        }
        if (tr.matId != activeMat ||
            mVerts.size() + addedVerts > kMaxMeshletVertices ||
            (mTris.size() / 3u) + 1u > kMaxMeshletTriangles) {
            flush();
            activeMat = tr.matId;
        }
        for (int k = 0; k < 3; ++k) {
            auto it = vToLocal.find(tr.v[k]);
            std::uint8_t localIdx = 0;
            if (it == vToLocal.end()) {
                localIdx = static_cast<std::uint8_t>(mVerts.size());
                vToLocal.emplace(tr.v[k], localIdx);
                mVerts.push_back(tr.v[k]);
            } else {
                localIdx = it->second;
            }
            mTris.push_back(localIdx);
        }
        mNormals.push_back(tr.normal[0]);
        mNormals.push_back(tr.normal[1]);
        mNormals.push_back(tr.normal[2]);
    }
    flush();

    return static_cast<std::uint32_t>(out.meshlets.size() - startCount);
}

} // namespace

bool buildDag(const ScatterLodBuilder::Input& in,
              DagOutput& out,
              std::string* why) {
    out = DagOutput{};
    if (!in.positions || in.vertexCount == 0) {
        return fail(why, "no_positions");
    }
    const std::size_t cornerCount = in.indices ? in.indexCount : in.vertexCount;
    const std::size_t triCount = cornerCount / 3u;
    out.sourceTriangles = triCount;
    if (triCount == 0) {
        return fail(why, "no_triangles");
    }

    // Compute mesh diagonal for geometric error scale.
    float lo[3] = {1e30f, 1e30f, 1e30f};
    float hi[3] = {-1e30f, -1e30f, -1e30f};
    for (std::size_t v = 0; v < in.vertexCount; ++v) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = (std::min)(lo[k], in.positions[v * 3u + k]);
            hi[k] = (std::max)(hi[k], in.positions[v * 3u + k]);
        }
    }
    const float diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) +
                                 (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                 (hi[2] - lo[2]) * (hi[2] - lo[2]));

    // Copy LOD0 vertex pool.
    out.positions.assign(in.positions, in.positions + in.vertexCount * 3u);
    if (in.normals) {
        out.normals.assign(in.normals, in.normals + in.vertexCount * 3u);
    } else {
        out.normals.resize(in.vertexCount * 3u, 0.0f);
        for (std::size_t v = 0; v < in.vertexCount; ++v) out.normals[v * 3u + 1u] = 1.0f;
    }
    if (in.uvs) {
        out.uvs.assign(in.uvs, in.uvs + in.vertexCount * 2u);
    }
    if (in.matIds) {
        out.matIds.assign(in.matIds, in.matIds + in.vertexCount);
    }

    // 1. Build LOD0 leaf meshlets.
    out.lod0Meshlets = partitionLayer(
        in.positions, in.matIds, in.vertexCount,
        in.indices, in.indexCount,
        0u, 0u, 0.0f, 1.0e30f, out);

    // 2. Build LOD1 parent cluster layer via QEM when mesh has >= 4 LOD0 meshlets.
    if (out.lod0Meshlets >= 4u) {
        ScatterLodBuilder::Output lod1;
        std::string qemWhy;
        if (ScatterLodSimplifier::simplify(in, 0.5f, lod1, &qemWhy) &&
            !lod1.positions.empty() && !lod1.indices.empty()) {
            const std::uint32_t lod1BaseVert = static_cast<std::uint32_t>(out.positions.size() / 3u);
            const std::size_t lod1VertCount = lod1.positions.size() / 3u;
            out.positions.insert(out.positions.end(), lod1.positions.begin(), lod1.positions.end());
            out.normals.insert(out.normals.end(), lod1.normals.begin(), lod1.normals.end());
            if (!out.uvs.empty() && lod1.uvs.size() == lod1VertCount * 2u) {
                out.uvs.insert(out.uvs.end(), lod1.uvs.begin(), lod1.uvs.end());
            }
            if (!out.matIds.empty() && lod1.matIds.size() == lod1VertCount) {
                out.matIds.insert(out.matIds.end(), lod1.matIds.begin(), lod1.matIds.end());
            }

            const float lod1Error = (std::max)(diag * 0.01f, 1e-4f);
            for (std::uint32_t i = 0; i < out.lod0Meshlets; ++i) {
                out.meshlets[i].parentError = lod1Error;
            }
            out.lod1Meshlets = partitionLayer(
                lod1.positions.data(),
                lod1.matIds.empty() ? nullptr : lod1.matIds.data(),
                lod1VertCount,
                lod1.indices.data(), lod1.indices.size(),
                lod1BaseVert, 1u, lod1Error, 1.0e30f, out);
        }
    }

    return !out.meshlets.empty();
}

} // namespace MeshletBuilder
