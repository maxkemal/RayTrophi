#include "Water/WaterFalls.h"

#include "Water/WaterDynamicWaves.h"
#include "Water/WaterRiverFlow.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Water {

namespace {

constexpr float kTau = 6.28318531f;

// Deterministic 0..1 per (seed, channel): a rebuilt mesh is the same mesh.
float hash01(uint32_t seed, uint32_t channel) {
    uint32_t h = seed * 374761393u + channel * 668265263u + 1274126177u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xffffffu) / 16777215.0f;
}

float smooth01(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

void addCurtain(const RiverCurve& curve, const RiverFall& fall, WaterFallMeshData& out) {
    const uint32_t cols = static_cast<uint32_t>(std::clamp(std::ceil(fall.width / 0.5f), 4.0f, 40.0f));
    const uint32_t rows = static_cast<uint32_t>(std::clamp(std::ceil(fall.drop / 0.4f), 6.0f, 48.0f));
    const uint32_t first = static_cast<uint32_t>(out.vertices.size());
    for (uint32_t r = 0; r <= rows; ++r) {
        const float s = static_cast<float>(r) / static_cast<float>(rows);
        const RiverRing k = curve.at(fall.alongLip + (fall.alongBase - fall.alongLip) * s);
        const float fallen = (std::max)(k.fallen, 0.0f); // guards pow()
        const float level = std::sqrt(k.tangent.x * k.tangent.x + k.tangent.z * k.tangent.z);
        const Vec3 fwd(k.right.z, 0.0f, -k.right.x);
        const float nl = 1.0f / (std::max)(std::sqrt(level * level + k.tangent.y * k.tangent.y), 1e-4f);
        // Perpendicular to the fall line, away from the rock.
        const Vec3 normal(-fwd.x * k.tangent.y * nl, level * nl, -fwd.z * k.tangent.y * nl);
        const float half = 0.5f * k.width * (1.0f + 0.08f * std::clamp(fallen / 6.0f, 0.0f, 1.0f));
        for (uint32_t c = 0; c <= cols; ++c) {
            const float lat = (2.0f * static_cast<float>(c) / static_cast<float>(cols) - 1.0f) * half;
            // Leaves the main sheet slowly at the lip; uneven, so it never reads as a copy.
            const float loose = 0.03f + 0.10f * std::pow(fallen, 0.7f) *
                                (0.6f + 0.8f * hash01(c + 131u * r, static_cast<uint32_t>(curve.bodyId)));
            const float lift = (std::min)(loose, 0.55f) * smooth01(0.0f, 0.15f, s);
            WaterFallVertex v;
            v.posKind[0] = k.center.x + k.right.x * lat + normal.x * lift;
            v.posKind[1] = k.center.y + normal.y * lift;
            v.posKind[2] = k.center.z + k.right.z * lat + normal.z * lift;
            v.posKind[3] = 0.0f;
            v.a[0] = k.tangent.x; v.a[1] = k.tangent.y; v.a[2] = k.tangent.z;
            v.a[3] = (std::max)(k.fallSeconds, 0.0f);
            v.b[0] = normal.x; v.b[1] = normal.y; v.b[2] = normal.z;
            v.b[3] = fallen;
            v.c[0] = lat; v.c[1] = half; v.c[2] = fall.unitDischarge; v.c[3] = fall.strength;
            out.vertices.push_back(v);
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t i = first + r * (cols + 1u) + c;
            out.indices.insert(out.indices.end(), {i, i + cols + 1u, i + 1u, i + 1u, i + cols + 1u, i + cols + 2u});
        }
    }
}

// Cards this fall gets at the full (cinematic) count.
uint32_t cardCount(const RiverFall& f) {
    return static_cast<uint32_t>(std::clamp(f.strength * (10.0f + 5.0f * f.width + 3.0f * f.drop), 4.0f, 120.0f));
}

void addCard(const RiverFall& f, uint32_t index, uint32_t salt, WaterFallMeshData& out) {
    const uint32_t seed = index * 7919u + salt;
    const bool splash = (index % 5u) < 2u;
    const float out01 = hash01(seed, 1u), up01 = hash01(seed, 2u), size01 = hash01(seed, 3u);
    float forward, up, size, life;
    if (splash) {
        // Thrown up where the sheet strikes, falls back within its own flight.
        up = f.impactSpeed * (0.16f + 0.20f * up01);
        forward = f.impactSpeed * (0.04f + 0.16f * out01);
        size = 0.22f + 0.05f * f.impactSpeed * (0.5f + size01);
        life = 2.0f * up / 9.81f + 0.25f;
    } else {
        // Fine mist carried out by the air the fall drags down.
        up = 0.15f + 0.07f * f.impactSpeed * up01;
        forward = 0.25f + 0.12f * f.impactSpeed * out01;
        size = (std::min)(0.5f + 0.16f * f.drop, 3.2f) * (0.7f + 0.6f * size01);
        life = 2.2f + 2.4f * hash01(seed, 4u);
    }
    const float phase = hash01(seed, 5u);
    const float angle = std::atan2(f.right.z, f.right.x);
    const uint32_t first = static_cast<uint32_t>(out.vertices.size());
    for (uint32_t k = 0; k < 4u; ++k) {
        WaterFallVertex v;
        v.posKind[0] = f.base.x; v.posKind[1] = f.base.y; v.posKind[2] = f.base.z;
        v.posKind[3] = splash ? 2.0f : 1.0f;
        v.a[0] = f.forward.x * forward; v.a[1] = up; v.a[2] = f.forward.z * forward;
        v.a[3] = life;
        v.b[0] = (k & 1u) ? 1.0f : -1.0f;
        v.b[1] = (k & 2u) ? 1.0f : -1.0f;
        v.b[2] = size;
        v.b[3] = phase;
        v.c[0] = f.base.y; v.c[1] = 0.5f * f.width; v.c[2] = angle; v.c[3] = f.strength;
        out.vertices.push_back(v);
    }
    out.indices.insert(out.indices.end(), {first, first + 1u, first + 2u, first + 2u, first + 1u, first + 3u});
}

} // namespace

WaterFallMeshData buildFallMesh(const RiverCurve& curve) {
    WaterFallMeshData out;
    for (const RiverFall& f : curve.falls) addCurtain(curve, f, out);
    out.curtainIndices = static_cast<uint32_t>(out.indices.size());
    uint32_t most = 0;
    for (const RiverFall& f : curve.falls) most = (std::max)(most, cardCount(f));
    // Step k of `most` gives fall f a card when its own count crosses k: every
    // prefix holds each fall's proportional share.
    for (uint32_t k = 0; k < most; ++k) {
        for (size_t i = 0; i < curve.falls.size(); ++i) {
            const uint64_t n = cardCount(curve.falls[i]);
            const uint32_t before = static_cast<uint32_t>(k * n / most);
            if (static_cast<uint32_t>((k + 1ull) * n / most) > before) {
                addCard(curve.falls[i], before, static_cast<uint32_t>(i) * 104729u, out);
                ++out.sprayCards;
            }
        }
    }
    return out;
}

float fallSprayShare(WaterQualityTier tier) {
    switch (tier) {
        case WaterQualityTier::CinematicRT: return 1.0f;
        case WaterQualityTier::GameRaster: return 0.5f;
        case WaterQualityTier::Mobile: return 0.25f;
    }
    return 0.5f;
}

void appendPlungeSources(const WaterWorld& world, double waterTime, float cameraX, float cameraZ,
                         float reach, std::vector<WaterWakeSource>& out) {
    constexpr size_t kMaxPlungeSources = 16;
    const size_t limit = out.size() + kMaxPlungeSources;
    for (const auto& curve : acquireRiverCurves(world)->curves) {
        for (size_t i = 0; i < curve->falls.size(); ++i) {
            const RiverFall& f = curve->falls[i];
            const float r = reach + f.width;
            if (f.strength < 0.1f || std::fabs(f.base.x - cameraX) > r || std::fabs(f.base.z - cameraZ) > r) continue;
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::ceil(f.width / 1.6f), 1.0f, 6.0f));
            for (uint32_t k = 0; k < n && out.size() < limit; ++k) {
                const uint32_t seed = k + 17u * static_cast<uint32_t>(i);
                const float lat = ((static_cast<float>(k) + 0.5f) / static_cast<float>(n) - 0.5f) * f.width * 0.9f;
                // The sheet strikes in pulses, each strand at its own rhythm.
                const double hz = 0.7 + 0.8 * hash01(seed, 11u);
                const double turns = waterTime * hz + hash01(seed, 12u);
                const float a = static_cast<float>((turns - std::floor(turns)) * kTau);
                const float depth = 0.05f + 0.16f * f.strength;
                WaterWakeSource s;
                s.id = waterWakeId(WaterWakeKind::Plunge, (curve->bodyId << 16) ^ (static_cast<uint64_t>(i) << 8) ^ k);
                s.x = f.base.x + f.right.x * lat + f.forward.x * 0.3f;
                s.z = f.base.z + f.right.z * lat + f.forward.z * 0.3f;
                s.radius = 0.35f + 0.35f * f.strength;
                s.depth = depth * (0.5f + 0.5f * std::sin(a));
                s.depthRate = depth * 0.5f * std::cos(a) * static_cast<float>(hz) * kTau;
                s.time = waterTime;
                out.push_back(s);
            }
        }
    }
}

std::vector<WaterSoundSource> collectWaterSounds(const WaterWorld& world, const Vec3& listener) {
    std::vector<WaterSoundSource> all;
    for (const auto& curve : acquireRiverCurves(world)->curves) {
        const WaterBody* body = world.findBody(curve->bodyId);
        const float volume = body ? std::clamp(body->riverSoundGain, 0.0f, 4.0f) : 0.0f;
        if (volume <= 0.0f) continue;
        for (size_t i = 0; i < curve->falls.size(); ++i) {
            const RiverFall& f = curve->falls[i];
            // Power of the falling water per metre of width, then the width:
            // loudness follows its logarithm, not the power itself.
            const float power = f.unitDischarge * f.drop * f.width;
            const float loud = smooth01(-1.5f, 3.0f, std::log10((std::max)(power, 1e-3f)));
            // Heard along the whole width, not from one point in its middle.
            const float lat = std::clamp((listener.x - f.base.x) * f.right.x + (listener.z - f.base.z) * f.right.z,
                                         -0.4f * f.width, 0.4f * f.width);
            WaterSoundSource s;
            s.key = (curve->bodyId << 16) | (i + 1u);
            s.position = Vec3(f.base.x + f.right.x * lat, f.base.y + 0.5f, f.base.z + f.right.z * lat);
            s.gain = volume * (0.12f + 0.75f * loud);
            s.pitch = 1.25f - 0.6f * loud;
            s.minDistance = 2.0f + 6.0f * loud;
            s.maxDistance = 60.0f + 340.0f * loud;
            s.fall = true;
            all.push_back(s);
        }
        // The nearest stretch of running water within earshot.
        constexpr float kEarshot = 45.0f;
        if (listener.x < curve->minX - kEarshot || listener.x > curve->maxX + kEarshot ||
            listener.z < curve->minZ - kEarshot || listener.z > curve->maxZ + kEarshot) continue;
        float best = kEarshot * kEarshot;
        const RiverRing* near_ = nullptr;
        for (const RiverRing& r : curve->rings) {
            if (r.inFall) continue;
            const float dx = r.center.x - listener.x, dy = r.center.y - listener.y, dz = r.center.z - listener.z;
            const float d = dx * dx + dy * dy + dz * dz;
            if (d < best) { best = d; near_ = &r; }
        }
        if (!near_) continue;
        float rough = 0.0f;
        if (const auto field = RiverFlowRegistry::global().findFor(*curve)) {
            const float u = near_->along / (std::max)(curve->length, 1e-3f);
            for (float cross : {0.2f, 0.5f, 0.8f}) rough = (std::max)(rough, field->sample(u, cross).foam);
        }
        const float lively = smooth01(0.3f, 3.0f, near_->speed) * (0.45f + 0.55f * rough);
        if (lively < 0.02f) continue;
        WaterSoundSource s;
        s.key = curve->bodyId << 16;
        s.position = near_->center;
        s.gain = volume * 0.30f * lively;
        s.pitch = 1.55f - 0.25f * rough;
        s.minDistance = (std::max)(1.5f, 0.35f * near_->width);
        s.maxDistance = kEarshot;
        all.push_back(s);
    }
    auto heard = [&](const WaterSoundSource& s) {
        const float dx = s.position.x - listener.x, dy = s.position.y - listener.y, dz = s.position.z - listener.z;
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        return d >= s.maxDistance ? 0.0f : s.gain * s.minDistance / (std::max)(d, s.minDistance);
    };
    all.erase(std::remove_if(all.begin(), all.end(), [&](const auto& s) { return heard(s) < 0.002f; }), all.end());
    std::sort(all.begin(), all.end(), [&](const auto& a, const auto& b) { return heard(a) > heard(b); });
    if (all.size() > kWaterMaxSoundSources) all.resize(kWaterMaxSoundSources);
    return all;
}

} // namespace Water
