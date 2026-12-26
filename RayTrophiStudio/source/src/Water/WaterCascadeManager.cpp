#include "Water/WaterCascadeManager.h"

#include <algorithm>
#include <cmath>

namespace Water {

namespace {

bool sliceOverlapsBodyXZ(float sliceMinX,
                         float sliceMaxX,
                         float sliceMinZ,
                         float sliceMaxZ,
                         const WaterBody& body) {
    if (!body.enabled) {
        return false;
    }
    if (body.isInfinite) {
        return true;
    }
    return !(body.boundsMax.x < sliceMinX || body.boundsMin.x > sliceMaxX ||
             body.boundsMax.z < sliceMinZ || body.boundsMin.z > sliceMaxZ);
}

GpuWaterBodyParams packBody(const WaterBody& body) {
    GpuWaterBodyParams gpu;
    gpu.boundsMinElevation[0] = body.boundsMin.x;
    gpu.boundsMinElevation[1] = body.boundsMin.y;
    gpu.boundsMinElevation[2] = body.boundsMin.z;
    gpu.boundsMinElevation[3] = body.elevation;

    gpu.boundsMaxDepth[0] = body.boundsMax.x;
    gpu.boundsMaxDepth[1] = body.boundsMax.y;
    gpu.boundsMaxDepth[2] = body.boundsMax.z;
    gpu.boundsMaxDepth[3] = body.defaultDepth;

    gpu.absorption[0] = body.material.absorptionRgb.x;
    gpu.absorption[1] = body.material.absorptionRgb.y;
    gpu.absorption[2] = body.material.absorptionRgb.z;
    gpu.absorption[3] = body.material.absorptionDensity;

    gpu.scattering[0] = body.material.scatteringRgb.x;
    gpu.scattering[1] = body.material.scatteringRgb.y;
    gpu.scattering[2] = body.material.scatteringRgb.z;
    gpu.scattering[3] = body.material.scatteringAnisotropy;

    gpu.waveParams[0] = body.waves.windSpeedMps;
    gpu.waveParams[1] = body.waves.windDirectionRad;
    gpu.waveParams[2] = body.waves.heightScale;
    gpu.waveParams[3] = body.waves.choppiness;

    gpu.foamParams[0] = body.foam.amount;
    gpu.foamParams[1] = body.foam.jacobianThreshold;
    gpu.foamParams[2] = body.foam.shoreDistance;
    gpu.foamParams[3] = body.foam.shoreIntensity;

    uint32_t flags = 0;
    if (body.isInfinite) {
        flags |= 1u;
    }
    if (body.enabled) {
        flags |= 2u;
    }
    gpu.identity[0] = static_cast<uint32_t>(body.kind);
    gpu.identity[1] = static_cast<uint32_t>(body.volumeMode);
    gpu.identity[2] = flags;
    gpu.identity[3] = static_cast<uint32_t>(body.inputPriority);
    return gpu;
}

} // namespace

float WaterCascadeManager::sliceSpanMeters(const WaterCascadeConfig& config, int sliceIndex) {
    const float base = (std::max)(config.baseScaleMeters, 0.5f);
    const int clampedIdx = std::clamp(sliceIndex, 0, static_cast<int>(kMaxWaterCascadeSlices) - 1);
    return base * static_cast<float>(1u << clampedIdx);
}

WaterCascadeFrame WaterCascadeManager::buildFrame(const WaterWorld& world,
                                                  const Vec3& cameraPos) const {
    WaterCascadeFrame frame;
    frame.timeSeconds = world.timeSeconds();

    const WaterCascadeConfig& cfg = world.cascadeConfig();
    const int count = std::clamp(cfg.sliceCount, 1, static_cast<int>(kMaxWaterCascadeSlices));
    const float res = static_cast<float>((std::max)(cfg.resolution, 32));

    frame.bodies.reserve((std::min)(world.bodies().size(), static_cast<size_t>(kMaxWaterBodiesGpu)));
    for (const WaterBody& body : world.bodies()) {
        if (!body.enabled) {
            continue;
        }
        if (frame.bodies.size() >= kMaxWaterBodiesGpu) {
            break;
        }
        frame.bodies.push_back(packBody(body));
    }
    frame.packedBodyCount = static_cast<uint32_t>(frame.bodies.size());

    frame.slices.resize(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const float span = sliceSpanMeters(cfg, i);
        const float halfSpan = span * 0.5f;
        const float texelSize = span / res;

        // Texel-grid snapping eliminates swimming/shimmering during camera motion.
        const float snappedX = std::floor(cameraPos.x / texelSize) * texelSize;
        const float snappedZ = std::floor(cameraPos.z / texelSize) * texelSize;

        const float minX = snappedX - halfSpan;
        const float maxX = snappedX + halfSpan;
        const float minZ = snappedZ - halfSpan;
        const float maxZ = snappedZ + halfSpan;

        uint32_t overlapCount = 0;
        for (const WaterBody& body : world.bodies()) {
            if (body.kind == WaterBodyKind::Volume && body.volumeMode == WaterVolumeMode::Clip) {
                continue;
            }
            if (sliceOverlapsBodyXZ(minX, maxX, minZ, maxZ, body)) {
                ++overlapCount;
            }
        }

        GpuWaterCascadeSlice slice;
        slice.originSpanTexel[0] = snappedX;
        slice.originSpanTexel[1] = snappedZ;
        slice.originSpanTexel[2] = span;
        slice.originSpanTexel[3] = texelSize;
        slice.meta[0] = static_cast<uint32_t>(i);
        slice.meta[1] = (overlapCount > 0) ? 1u : 0u;
        slice.meta[2] = overlapCount;
        slice.meta[3] = 0u;

        if (overlapCount > 0) {
            ++frame.activeSliceCount;
        } else {
            ++frame.culledSliceCount;
        }
        frame.slices[static_cast<size_t>(i)] = slice;
    }

    return frame;
}

WaterClipmapMesh WaterCascadeManager::buildClipmapMesh(int ringCount,
                                                       int ringResolution,
                                                       float baseHalfExtent) {
    WaterClipmapMesh mesh;
    // A mesh ring is not a cascade slice: only the doubling below bounds it.
    const int rings = std::clamp(ringCount, 1, 20);
    const int res = std::clamp(ringResolution, 8, 256);
    const int evenRes = (res % 2 == 0) ? res : (res + 1);
    const float baseHalf = (std::max)(baseHalfExtent, 0.5f);

    mesh.ringCount = rings;
    mesh.ringResolution = evenRes;

    const int vertsPerSide = evenRes + 1;
    const float invRes = 1.0f / static_cast<float>(evenRes);

    // Emit center patch (ring 0) plus concentric outer rings with inner hole skipped.
    for (int r = 0; r < rings; ++r) {
        const float outerHalf = baseHalf * static_cast<float>(1u << r);
        const float innerHalf = (r == 0) ? -1.0f : (outerHalf * 0.5f);
        const uint32_t baseVertex = static_cast<uint32_t>(mesh.vertices.size());

        for (int z = 0; z < vertsPerSide; ++z) {
            const float fz = static_cast<float>(z) * invRes * 2.0f - 1.0f;
            for (int x = 0; x < vertsPerSide; ++x) {
                const float fx = static_cast<float>(x) * invRes * 2.0f - 1.0f;
                const float edgeDist = (std::max)(std::abs(fx), std::abs(fz));
                const float morph = std::clamp((edgeDist - 0.72f) / 0.28f, 0.0f, 1.0f);

                WaterClipmapVertex v;
                v.x = fx * outerHalf;
                v.z = fz * outerHalf;
                v.ringIndex = static_cast<float>(r);
                v.morphFactor = morph;
                mesh.vertices.push_back(v);
            }
        }

        auto vid = [baseVertex, vertsPerSide](int x, int z) -> uint32_t {
            return baseVertex + static_cast<uint32_t>(z * vertsPerSide + x);
        };
        auto emitTri = [&mesh](uint32_t a, uint32_t b, uint32_t c) {
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(c);
        };

        const bool stitchOuter = (r + 1 < rings);
        for (int z = 0; z < evenRes; ++z) {
            for (int x = 0; x < evenRes; ++x) {
                const float cx = ((static_cast<float>(x) + 0.5f) * invRes * 2.0f - 1.0f) * outerHalf;
                const float cz = ((static_cast<float>(z) + 0.5f) * invRes * 2.0f - 1.0f) * outerHalf;
                if (r > 0 && std::abs(cx) < innerHalf && std::abs(cz) < innerHalf) {
                    continue; // Covered by finer inner ring.
                }

                // Stitch the outer perimeter to the 2x-coarser next ring so zero
                // T-junction cracks can open under nonlinear GPU FFT displacement.
                if (stitchOuter) {
                    const bool onBottom = (z == 0);
                    const bool onTop    = (z == evenRes - 1);
                    const bool onLeft   = (x == 0);
                    const bool onRight  = (x == evenRes - 1);

                    // 4 corners (handled once by the corner cell itself).
                    if ((onBottom && onLeft) || (onBottom && onRight) ||
                        (onTop && onLeft) || (onTop && onRight)) {
                        continue;
                    }
                    // Adjacent cells absorbed into the 2x2 corner fan.
                    if ((z == 0 && (x == 1 || x == evenRes - 2)) ||
                        (z == 1 && (x == 0 || x == evenRes - 1)) ||
                        (z == evenRes - 1 && (x == 1 || x == evenRes - 2)) ||
                        (z == evenRes - 2 && (x == 0 || x == evenRes - 1))) {
                        continue;
                    }

                    // Bottom edge (z == 0): emit 3-triangle fan per even pair (x, x+1).
                    if (onBottom) {
                        if ((x % 2) == 0) {
                            emitTri(vid(x, 0), vid(x, 1), vid(x + 1, 1));
                            emitTri(vid(x, 0), vid(x + 1, 1), vid(x + 2, 0));
                            emitTri(vid(x + 2, 0), vid(x + 1, 1), vid(x + 2, 1));
                        }
                        continue;
                    }
                    // Top edge (z == evenRes - 1).
                    if (onTop) {
                        if ((x % 2) == 0) {
                            const int Z = evenRes;
                            emitTri(vid(x, Z - 1), vid(x, Z), vid(x + 1, Z - 1));
                            emitTri(vid(x, Z), vid(x + 2, Z), vid(x + 1, Z - 1));
                            emitTri(vid(x + 2, Z), vid(x + 2, Z - 1), vid(x + 1, Z - 1));
                        }
                        continue;
                    }
                    // Left edge (x == 0).
                    if (onLeft) {
                        if ((z % 2) == 0) {
                            emitTri(vid(0, z), vid(0, z + 2), vid(1, z + 1));
                            emitTri(vid(0, z), vid(1, z + 1), vid(1, z));
                            emitTri(vid(0, z + 2), vid(1, z + 2), vid(1, z + 1));
                        }
                        continue;
                    }
                    // Right edge (x == evenRes - 1).
                    if (onRight) {
                        if ((z % 2) == 0) {
                            const int X = evenRes;
                            emitTri(vid(X - 1, z), vid(X - 1, z + 1), vid(X, z));
                            emitTri(vid(X, z), vid(X - 1, z + 1), vid(X, z + 2));
                            emitTri(vid(X - 1, z + 1), vid(X - 1, z + 2), vid(X, z + 2));
                        }
                        continue;
                    }
                }

                const uint32_t i00 = vid(x, z);
                const uint32_t i10 = vid(x + 1, z);
                const uint32_t i01 = vid(x, z + 1);
                const uint32_t i11 = vid(x + 1, z + 1);
                emitTri(i00, i01, i10);
                emitTri(i10, i01, i11);
            }
        }

        // Emit watertight 2x2 corner fans (each omits both odd outer border vertices).
        if (stitchOuter) {
            const int E = evenRes;
            // Bottom-left (0..2, 0..2)
            emitTri(vid(0, 0), vid(1, 1), vid(2, 0));
            emitTri(vid(2, 0), vid(1, 1), vid(2, 1));
            emitTri(vid(0, 0), vid(0, 2), vid(1, 1));
            emitTri(vid(1, 1), vid(0, 2), vid(1, 2));
            // Bottom-right (E-2..E, 0..2)
            emitTri(vid(E, 0), vid(E - 2, 0), vid(E - 1, 1));
            emitTri(vid(E - 2, 0), vid(E - 2, 1), vid(E - 1, 1));
            emitTri(vid(E, 0), vid(E - 1, 1), vid(E, 2));
            emitTri(vid(E - 1, 1), vid(E - 1, 2), vid(E, 2));
            // Top-left (0..2, E-2..E)
            emitTri(vid(0, E), vid(2, E), vid(1, E - 1));
            emitTri(vid(2, E), vid(2, E - 1), vid(1, E - 1));
            emitTri(vid(0, E), vid(1, E - 1), vid(0, E - 2));
            emitTri(vid(1, E - 1), vid(1, E - 2), vid(0, E - 2));
            // Top-right (E-2..E, E-2..E)
            emitTri(vid(E, E), vid(E - 1, E - 1), vid(E - 2, E));
            emitTri(vid(E - 2, E), vid(E - 1, E - 1), vid(E - 2, E - 1));
            emitTri(vid(E, E), vid(E, E - 2), vid(E - 1, E - 1));
            emitTri(vid(E - 1, E - 1), vid(E, E - 2), vid(E - 1, E - 2));
        }
    }

    return mesh;
}

} // namespace Water
