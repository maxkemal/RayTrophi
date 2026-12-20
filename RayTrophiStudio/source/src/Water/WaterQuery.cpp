#include "Water/WaterQuery.h"

#include "Water/WaterSpectrum.h"

#include <algorithm>
#include <cmath>
#include <limits>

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

// Deterministic multi-band directional wave baseline (double-precision phase).
// Replaced/augmented by GPU cascade readback in Phase 2/5 while keeping the
// exact same query contract for buoyancy and submersion checks.
void evaluateWaveBaseline(const WaterWaveSpectrumDesc& w,
                          float depthMeters,
                          float x,
                          float z,
                          double timeSec,
                          float& outHeight,
                          Vec3& outNormal,
                          float& outFoam) {
    // ★ Still four analytic sines, NOT the GPU FFT (W1 replaces this with the
    //   same spectrum and phases). Only the SIZE is tied to the physical sea:
    //   the band weights below give sigma = 0.415 * amp, so amp = 0.6 * Hm0
    //   makes 4 sigma match the spectrum's Hm0 for this body.
    const float physicalAmp = static_cast<float>(
        0.6 * waterSpectrumHm0(makeSpectrumInput(w, depthMeters)) *
        static_cast<double>(w.heightScale));
    if (physicalAmp <= 1e-5f) {
        outHeight = 0.0f;
        outNormal = Vec3(0.0f, 1.0f, 0.0f);
        outFoam = 0.0f;
        return;
    }

    const double t = timeSec * static_cast<double>(w.timeScale);
    const float cosD = std::cos(w.windDirectionRad);
    const float sinD = std::sin(w.windDirectionRad);

    struct Band {
        float dirAngleOffset;
        float wavelength;
        float relAmp;
        float speedMul;
    };
    static constexpr Band kBands[4] = {
        { 0.00f, 18.0f, 0.50f, 1.00f},
        { 0.35f,  9.5f, 0.25f, 1.25f},
        {-0.42f,  4.8f, 0.15f, 1.55f},
        { 0.78f,  2.4f, 0.10f, 1.95f},
    };

    const float freqScale = (std::max)(w.frequencyScale, 0.05f);
    double h = 0.0;
    double dHx = 0.0;
    double dHz = 0.0;
    double crestEnergy = 0.0;

    for (const Band& b : kBands) {
        const float ca = std::cos(b.dirAngleOffset);
        const float sa = std::sin(b.dirAngleOffset);
        const float dx = cosD * ca - sinD * sa;
        const float dz = sinD * ca + cosD * sa;
        const double k = 6.283185307179586 / static_cast<double>(b.wavelength / freqScale);
        const double omega = std::sqrt(9.81 * k) * static_cast<double>(b.speedMul);
        const double phase = k * (static_cast<double>(dx) * static_cast<double>(x) +
                                  static_cast<double>(dz) * static_cast<double>(z)) - omega * t;
        const double amp = static_cast<double>(physicalAmp * b.relAmp);
        const double s = std::sin(phase);
        const double c = std::cos(phase);
        h += amp * s;
        dHx += amp * k * static_cast<double>(dx) * c;
        dHz += amp * k * static_cast<double>(dz) * c;
        if (s > 0.55) {
            crestEnergy += (s - 0.55) * static_cast<double>(b.relAmp);
        }
    }

    outHeight = static_cast<float>(h);
    const Vec3 n(static_cast<float>(-dHx), 1.0f, static_cast<float>(-dHz));
    const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    outNormal = (len > 1e-6f) ? Vec3(n.x / len, n.y / len, n.z / len) : Vec3(0.0f, 1.0f, 0.0f);
    outFoam = static_cast<float>(std::clamp(crestEnergy * 2.2, 0.0, 1.0));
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

WaterQuerySample queryWaterAt(const WaterWorld& world,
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

        float waveH = 0.0f;
        float waveFoam = 0.0f;
        Vec3 waveN(0.0f, 1.0f, 0.0f);
        if (options.includeWaves && body.kind != WaterBodyKind::Volume) {
            evaluateWaveBaseline(body.waves, body.defaultDepth, worldPos.x, worldPos.z, timeSec,
                                 waveH, waveN, waveFoam);
        }

        result.valid = true;
        result.bodyId = body.id;
        result.bodyKind = body.kind;
        result.surfaceElevation = baseElev;
        result.waveHeight = waveH;
        result.height = baseElev + waveH;
        result.depth = depth;
        result.foam = std::clamp((std::max)(riverFoam, waveFoam) * body.foam.amount * 4.0f,
                                 0.0f, 1.0f);
        result.normal = waveN;
        result.flowVelocity = flow;
        result.submerged = (worldPos.y < result.height);
        bestPriority = body.inputPriority;
    }

    return result;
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
