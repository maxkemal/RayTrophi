#include "Water/WaterQuery.h"

#include "Water/WaterSpectrum.h"
#include "Water/WaterWaveSet.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace Water {

namespace {

bool insideBoundsXZ(const WaterBody& body, float x, float z) {
    if (body.isInfinite) {
        return true;
    }
    return x >= body.boundsMin.x && x <= body.boundsMax.x &&
           z >= body.boundsMin.z && z <= body.boundsMax.z;
}

bool insideBounds3D(const WaterBody& body, const Vec3& p) {
    return p.x >= body.boundsMin.x && p.x <= body.boundsMax.x &&
           p.y >= body.boundsMin.y && p.y <= body.boundsMax.y &&
           p.z >= body.boundsMin.z && p.z <= body.boundsMax.z;
}

bool sampleRiverAt(const WaterBody& body,
                   float worldX,
                   float worldZ,
                   float& outElevation,
                   float& outDepth,
                   float& outFoam,
                   Vec3& outFlow) {
    const size_t n = body.riverPoints.size();
    if (n < 2) {
        return false;
    }

    float bestDistSq = std::numeric_limits<float>::max();
    bool hit = false;
    const size_t segCount = body.riverClosed ? n : (n - 1);

    for (size_t i = 0; i < segCount; ++i) {
        const WaterRiverPoint& a = body.riverPoints[i];
        const WaterRiverPoint& b = body.riverPoints[(i + 1) % n];

        const float abx = b.position.x - a.position.x;
        const float abz = b.position.z - a.position.z;
        const float abLenSq = abx * abx + abz * abz;
        if (abLenSq < 1e-6f) {
            continue;
        }
        const float t = std::clamp(((worldX - a.position.x) * abx +
                                    (worldZ - a.position.z) * abz) / abLenSq, 0.0f, 1.0f);
        const float cx = a.position.x + abx * t;
        const float cz = a.position.z + abz * t;
        const float dx = worldX - cx;
        const float dz = worldZ - cz;
        const float distSq = dx * dx + dz * dz;
        const float halfW = 0.5f * (a.width + (b.width - a.width) * t);

        if (distSq <= halfW * halfW && distSq < bestDistSq) {
            bestDistSq = distSq;
            hit = true;
            outElevation = a.position.y + (b.position.y - a.position.y) * t;
            const float centerDepth = a.depth + (b.depth - a.depth) * t;
            const float bankFactor = std::sqrt(distSq) / (std::max)(halfW, 1e-4f);
            outDepth = centerDepth * (1.0f - bankFactor * bankFactor);
            outFoam = a.foamPotential + (b.foamPotential - a.foamPotential) * t;

            const float speed = a.flowSpeed + (b.flowSpeed - a.flowSpeed) * t;
            const float invLen = 1.0f / std::sqrt(abLenSq);
            outFlow = Vec3(abx * invLen * speed, 0.0f, abz * invLen * speed);
        }
    }
    return hit;
}

} // namespace

namespace {

// One sampler per wave set at the world's time, built on first use: the time
// phase of every mode is paid once per call, not once per point.
using SamplerCache = std::vector<std::unique_ptr<WaterWaveSetSampler>>;

WaterQuerySample queryWithSets(const WaterWorld& world,
                               const WaterWaveSetTable& sets,
                               SamplerCache& samplers,
                               const Vec3& worldPos,
                               const WaterQueryOptions& options) {
    WaterQuerySample result;

    if (options.expectedLayoutVersion != 0 &&
        options.expectedLayoutVersion != world.layoutVersion()) {
        result.layoutMismatch = true;
        return result;
    }

    if (options.respectClipVolumes) {
        for (const WaterBody& body : world.bodies()) {
            if (!body.enabled || body.kind != WaterBodyKind::Volume ||
                body.volumeMode != WaterVolumeMode::Clip) {
                continue;
            }
            if (insideBounds3D(body, worldPos)) {
                result.clipped = true;
                return result;
            }
        }
    }

    const double timeSec = world.timeSeconds();
    int bestPriority = std::numeric_limits<int>::min();

    for (const WaterBody& body : world.bodies()) {
        if (!body.enabled) {
            continue;
        }
        if (body.kind == WaterBodyKind::Volume && body.volumeMode == WaterVolumeMode::Clip) {
            continue;
        }

        float baseElev = body.elevation;
        float depth = body.defaultDepth;
        float riverFoam = 0.0f;
        Vec3 flow(0.0f);

        if (body.kind == WaterBodyKind::River) {
            if (!insideBoundsXZ(body, worldPos.x, worldPos.z)) {
                continue;
            }
            if (!sampleRiverAt(body, worldPos.x, worldPos.z, baseElev, depth, riverFoam, flow)) {
                continue;
            }
        } else if (body.kind == WaterBodyKind::Volume) {
            if (!insideBounds3D(body, worldPos)) {
                continue;
            }
            baseElev = body.boundsMax.y;
            depth = (std::max)(0.0f, body.boundsMax.y - worldPos.y);
        } else {
            if (!insideBoundsXZ(body, worldPos.x, worldPos.z)) {
                continue;
            }
        }

        // Prefer higher priority; break ties by higher surface elevation.
        if (result.valid &&
            (body.inputPriority < bestPriority ||
             (body.inputPriority == bestPriority && baseElev < result.surfaceElevation))) {
            continue;
        }

        // W1: the waves of the body's wave set, i.e. the long and mid bands
        // of the same h0 the GPU FFT animates. Rivers keep no CPU wave (their
        // ribbon ripple is a few cm of shading), volumes have none.
        float waveH = 0.0f;
        float waveFoam = 0.0f;
        Vec3 waveN(0.0f, 1.0f, 0.0f);
        int waveSet = -1;
        if (options.includeWaves) {
            waveSet = sets.setForBody(body.id);
            if (waveSet >= 0) {
                const size_t si = static_cast<size_t>(waveSet);
                if (samplers.size() < sets.sets.size()) samplers.resize(sets.sets.size());
                if (!samplers[si]) {
                    samplers[si] = std::make_unique<WaterWaveSetSampler>(sets.sets[si], timeSec);
                }
                const WaterWaveSurface surf = samplers[si]->sample(worldPos.x, worldPos.z);
                waveH = static_cast<float>(surf.height);
                waveN = surf.normal;
                waveFoam = static_cast<float>(surf.foam);
            }
        }

        result.valid = true;
        result.bodyId = body.id;
        result.bodyKind = body.kind;
        result.surfaceElevation = baseElev;
        result.waveHeight = waveH;
        result.height = baseElev + waveH;
        result.depth = depth;
        result.waveSet = waveSet;
        result.foam = std::clamp((std::max)(riverFoam, waveFoam) * body.foam.amount * 4.0f,
                                 0.0f, 1.0f);
        result.normal = waveN;
        result.flowVelocity = flow;
        result.submerged = (worldPos.y < result.height);
        bestPriority = body.inputPriority;
    }

    return result;
}

} // namespace

WaterQuerySample queryWaterAt(const WaterWorld& world,
                              const Vec3& worldPos,
                              const WaterQueryOptions& options) {
    const std::shared_ptr<const WaterWaveSetTable> sets = acquireWaterWaveSets(world);
    SamplerCache samplers;
    return queryWithSets(world, *sets, samplers, worldPos, options);
}

void queryWaterBatch(const WaterWorld& world,
                     const std::vector<Vec3>& worldPositions,
                     std::vector<WaterQuerySample>& out,
                     const WaterQueryOptions& options) {
    const std::shared_ptr<const WaterWaveSetTable> sets = acquireWaterWaveSets(world);
    SamplerCache samplers;
    out.resize(worldPositions.size());
    for (size_t i = 0; i < worldPositions.size(); ++i) {
        out[i] = queryWithSets(world, *sets, samplers, worldPositions[i], options);
    }
}

float sampleWaterHeightAt(const WaterWorld& world,
                          float worldX,
                          float worldZ,
                          bool* outFound) {
    const WaterQuerySample sample = queryWaterAt(world, Vec3(worldX, 0.0f, worldZ));
    if (outFound) {
        *outFound = sample.valid;
    }
    return sample.valid ? sample.height : 0.0f;
}

} // namespace Water
