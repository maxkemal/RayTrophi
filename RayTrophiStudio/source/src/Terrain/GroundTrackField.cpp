#include "Terrain/GroundTrackField.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace Terrain {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMaxBermM = 0.25f;

std::string toLowerAscii(const char* s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        out.push_back(static_cast<char>(std::tolower(*p)));
    }
    return out;
}

float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

} // namespace

// Calibrated for compacted forest track / dirt road / wet mud / snow at ~53-65 kPa
// (1.5t-1.8t 4x4, b = 0.28 m, R = 0.40 m, AT block-tread tire):
//   dry_soil:  ~1.0 cm sink, 0.65-0.80 peak net traction coeff
//   damp_soil: ~4.5 cm sink, 0.45-0.55 peak net traction coeff
//   snow:      ~10.0 cm sink, ~0.36 peak net traction coeff
//   wet_mud:   ~17.9 cm sink, 0.25-0.35 peak net traction coeff
//   rock:      0.0 cm sink,  0.80+ peak net traction coeff
SoilParams soilDry() {
    SoilParams s;
    s.name = "dry_soil";
    s.kc = 140000.0f;
    s.kphi = 6000000.0f;
    s.n = 1.0f;
    s.cohesion = 4500.0f;
    s.frictionDeg = 33.0f;
    s.shearModulusK = 0.012f;
    s.baseMoisture = 0.10f;
    return s;
}

SoilParams soilDamp() {
    SoilParams s;
    s.name = "damp_soil";
    s.kc = 56000.0f;
    s.kphi = 700000.0f;
    s.n = 0.85f;
    s.cohesion = 3000.0f;
    s.frictionDeg = 25.0f;
    s.shearModulusK = 0.014f;
    s.baseMoisture = 0.45f;
    return s;
}

SoilParams soilWetMud() {
    SoilParams s;
    s.name = "wet_mud";
    s.kc = 18000.0f;
    s.kphi = 152000.0f;
    s.n = 0.70f;
    s.cohesion = 2200.0f;
    s.frictionDeg = 18.0f;
    s.shearModulusK = 0.018f;
    s.baseMoisture = 0.88f;
    return s;
}

SoilParams soilRock() {
    SoilParams s;
    s.name = "rock";
    s.kc = 0.0f;
    s.kphi = 1.0e9f;
    s.n = 1.0f;
    s.cohesion = 8000.0f;
    s.frictionDeg = 40.0f;
    s.shearModulusK = 0.008f;
    s.baseMoisture = 0.0f;
    return s;
}

SoilParams soilSnow() {
    SoilParams s;
    s.name = "snow";
    s.kc = 28000.0f;
    s.kphi = 320000.0f;
    s.n = 0.82f;
    s.cohesion = 2400.0f;
    s.frictionDeg = 20.0f;
    s.shearModulusK = 0.016f;
    s.baseMoisture = 0.60f;
    return s;
}

bool soilFromName(const char* soilName, SoilParams& outSoil) {
    const std::string low = toLowerAscii(soilName);
    if (low == "dry_soil") {
        outSoil = soilDry();
        return true;
    }
    if (low == "damp_soil") {
        outSoil = soilDamp();
        return true;
    }
    if (low == "wet_mud") {
        outSoil = soilWetMud();
        return true;
    }
    if (low == "rock") {
        outSoil = soilRock();
        return true;
    }
    if (low == "snow") {
        outSoil = soilSnow();
        return true;
    }
    return false;
}

bool isValidSoilName(const char* soilName) {
    const std::string low = toLowerAscii(soilName);
    return low == "auto" || low == "dry_soil" || low == "damp_soil" ||
           low == "wet_mud" || low == "rock" || low == "snow";
}

SoilParams blendSoil(const SoilParams& a, const SoilParams& b, float weightB) {
    const float t = std::clamp(weightB, 0.0f, 1.0f);
    if (t <= 1e-5f) {
        return a;
    }
    if (t >= 1.0f - 1e-5f) {
        return b;
    }
    SoilParams out;
    out.name = (t >= 0.5f) ? b.name : a.name;
    // Blend stiffness smoothly even when one side is rigid rock (avoid 1e9 spike).
    const float kphiA = std::min(a.kphi, 2.0e7f);
    const float kphiB = std::min(b.kphi, 2.0e7f);
    out.kc = lerpf(a.kc, b.kc, t);
    out.kphi = lerpf(kphiA, kphiB, t);
    out.n = lerpf(a.n, b.n, t);
    out.cohesion = lerpf(a.cohesion, b.cohesion, t);
    out.frictionDeg = lerpf(a.frictionDeg, b.frictionDeg, t);
    out.shearModulusK = lerpf(a.shearModulusK, b.shearModulusK, t);
    out.baseMoisture = lerpf(a.baseMoisture, b.baseMoisture, t);
    return out;
}

bool soilFromLayerName(const char* layerName, SoilParams& outSoil) {
    const std::string low = toLowerAscii(layerName);
    if (low.empty()) {
        return false;
    }
    if (low.find("mud") != std::string::npos || low.find("camur") != std::string::npos ||
        low.find("swamp") != std::string::npos || low.find("wet") != std::string::npos) {
        outSoil = soilWetMud();
        return true;
    }
    if (low.find("snow") != std::string::npos || low.find("kar") != std::string::npos) {
        outSoil = soilSnow();
        return true;
    }
    if (low.find("forest") != std::string::npos || low.find("grass") != std::string::npos ||
        low.find("moss") != std::string::npos || low.find("humus") != std::string::npos ||
        low.find("damp") != std::string::npos || low.find("orman") != std::string::npos) {
        outSoil = soilDamp();
        return true;
    }
    if (low.find("dirt") != std::string::npos || low.find("soil") != std::string::npos ||
        low.find("road") != std::string::npos || low.find("gravel") != std::string::npos ||
        low.find("sand") != std::string::npos || low.find("yol") != std::string::npos) {
        outSoil = soilDry();
        return true;
    }
    if (low.find("rock") != std::string::npos || low.find("stone") != std::string::npos ||
        low.find("cliff") != std::string::npos || low.find("asphalt") != std::string::npos ||
        low.find("kaya") != std::string::npos) {
        outSoil = soilRock();
        return true;
    }
    return false;
}

GroundTrackField::GroundTrackField(SoilParams soil) : soil_(soil) {}

void GroundTrackField::setSoil(const SoilParams& soil) {
    soil_ = soil;
}

float GroundTrackField::bekkerSinkageForSoil(const SoilParams& soil,
                                             float pressurePa,
                                             float widthM,
                                             float maxSinkageM) {
    if (!std::isfinite(pressurePa) || !std::isfinite(widthM) ||
        pressurePa <= 0.0f || widthM <= 1e-4f || soil.n <= 1e-4f) {
        return 0.0f;
    }
    if (soil.kphi >= 1.0e8f) {
        return 0.0f; // Rigid rock surface does not sink.
    }
    const float kEq = (soil.kc / widthM) + soil.kphi;
    if (kEq <= 1e-4f) {
        return 0.0f;
    }
    const float z = std::pow(pressurePa / kEq, 1.0f / soil.n);
    const float cap = std::max(0.0f, std::min(kMaxPhysicalSinkageM, maxSinkageM));
    return std::clamp(z, 0.0f, cap);
}

float GroundTrackField::bekkerSinkage(float pressurePa, float widthM) const {
    return bekkerSinkageForSoil(soil_, pressurePa, widthM);
}

float GroundTrackField::janosiShearPaForSoil(const SoilParams& soil,
                                             float normalStressPa,
                                             float shearDispM) {
    if (!std::isfinite(normalStressPa) || !std::isfinite(shearDispM) ||
        normalStressPa < 0.0f || shearDispM <= 0.0f || soil.shearModulusK <= 1e-5f) {
        return 0.0f;
    }
    const float tanPhi = std::tan(soil.frictionDeg * (kPi / 180.0f));
    const float tauMax = soil.cohesion + normalStressPa * tanPhi;
    return tauMax * (1.0f - std::exp(-shearDispM / soil.shearModulusK));
}

float GroundTrackField::janosiShearPa(float normalStressPa, float shearDispM) const {
    return janosiShearPaForSoil(soil_, normalStressPa, shearDispM);
}

void GroundTrackField::worldToTileCell(float worldX, float worldZ,
                                       int32_t& tx, int32_t& tz,
                                       int& cx, int& cz) {
    const int64_t gx = static_cast<int64_t>(std::floor(worldX / kCellSizeM));
    const int64_t gz = static_cast<int64_t>(std::floor(worldZ / kCellSizeM));
    const int64_t n = static_cast<int64_t>(kTileCells);
    tx = static_cast<int32_t>(gx >= 0 ? (gx / n) : ((gx - n + 1) / n));
    tz = static_cast<int32_t>(gz >= 0 ? (gz / n) : ((gz - n + 1) / n));
    cx = static_cast<int>(gx - static_cast<int64_t>(tx) * n);
    cz = static_cast<int>(gz - static_cast<int64_t>(tz) * n);
}

GroundTrackField::Tile& GroundTrackField::ensureTile(int32_t tx, int32_t tz) {
    return tiles_[TileKey{tx, tz}];
}

TrackCell GroundTrackField::sample(float worldX, float worldZ) const {
    if (!std::isfinite(worldX) || !std::isfinite(worldZ)) {
        return TrackCell{};
    }
    int32_t tx = 0, tz = 0;
    int cx = 0, cz = 0;
    worldToTileCell(worldX, worldZ, tx, tz, cx, cz);
    auto it = tiles_.find(TileKey{tx, tz});
    if (it == tiles_.end()) {
        return TrackCell{};
    }
    return it->second.cells[static_cast<size_t>(cz * kTileCells + cx)];
}

WheelTrackFeedback GroundTrackField::stampWheel(const WheelContact& c) {
    return stampWheel(c, soil_);
}

WheelTrackFeedback GroundTrackField::stampWheel(const WheelContact& c, const SoilParams& soil) {
    WheelTrackFeedback fb;
    if (!std::isfinite(c.worldX) || !std::isfinite(c.worldZ) ||
        !std::isfinite(c.loadN) || !std::isfinite(c.widthM) ||
        !std::isfinite(c.radiusM) || !std::isfinite(c.dt) ||
        c.loadN <= 0.0f || c.widthM <= 1e-3f || c.radiusM <= 1e-3f || c.dt <= 0.0f) {
        return fb;
    }

    const float fLen = std::hypot(c.forwardX, c.forwardZ);
    const float fx = (fLen > 1e-5f) ? (c.forwardX / fLen) : 0.0f;
    const float fz = (fLen > 1e-5f) ? (c.forwardZ / fLen) : 1.0f;
    const float rx = -fz;
    const float rz = fx;

    const float patchLen = std::clamp(c.radiusM * 0.62f, kCellSizeM, c.radiusM);
    const float patchArea = c.widthM * patchLen;
    const float pressurePa = c.loadN / patchArea;

    // Physical cap: sinkage never exceeds half the wheel radius (or global 25 cm ceiling).
    const float wheelSinkCap = std::min(kMaxPhysicalSinkageM, c.radiusM * 0.5f);
    const float targetSink = bekkerSinkageForSoil(soil, pressurePa, c.widthM, wheelSinkCap);
    const float slip = std::clamp(std::fabs(c.slipRatio), 0.0f, 1.0f);
    // Janosi-Hanamoto shear mobilization with mild high-slip softening that always retains
    // at least 75% of peak shear at slip = 1.0 (spec requires >= 60%).
    const float peakShearPa = janosiShearPaForSoil(soil, pressurePa, patchLen);
    const float shearDisp = std::max(0.008f, slip * patchLen);
    const float baseShearPa = janosiShearPaForSoil(soil, pressurePa, shearDisp);
    const float postPeakFactor = (slip > 0.25f)
                                     ? lerpf(1.0f, 0.78f, std::clamp((slip - 0.25f) / 0.75f, 0.0f, 1.0f))
                                     : 1.0f;
    const float shearPa = baseShearPa * postPeakFactor;

    fb.sinkageM = targetSink;
    fb.peakTractionN = peakShearPa * patchArea;
    fb.tractionN = shearPa * patchArea;
    fb.rollingDragN = (targetSink <= 1e-6f)
                          ? 0.0f
                          : (((soil.kc + soil.kphi * c.widthM) *
                              std::pow(targetSink, soil.n + 1.0f)) /
                             (soil.n + 1.0f)) *
                                0.065f;

    if (targetSink <= 1e-6f) {
        return fb; // Rigid rock: zero rut deformation.
    }

    const float halfW = c.widthM * 0.5f;
    const float halfL = patchLen * 0.5f;
    const float bermBand = kCellSizeM * 2.0f;
    const int radiusCells = static_cast<int>(
        std::ceil((std::max)(halfW + bermBand, halfL) / kCellSizeM));

    // Frame-rate-independent asymptotic approach so 60 Hz and 120 Hz match within < 5%.
    const float sinkRate = 1.0f - std::exp(-c.dt * 24.0f);
    const float compactRate = 1.0f - std::exp(-c.dt * 4.5f);
    // Rate-limit extra slip-induced digging so spinning in place does not slam into the cap
    // within 1-2 seconds.
    constexpr float kMaxSlipDigRateMps = 0.025f;
    const float maxSlipAdd = kMaxSlipDigRateMps * c.dt;

    float totalAddedSink = 0.0f;
    int bermCellCount = 0;

    for (int dz = -radiusCells; dz <= radiusCells; ++dz) {
        for (int dx = -radiusCells; dx <= radiusCells; ++dx) {
            const float ox = static_cast<float>(dx) * kCellSizeM;
            const float oz = static_cast<float>(dz) * kCellSizeM;
            const float localLat = ox * rx + oz * rz;
            const float localFwd = ox * fx + oz * fz;
            if (std::fabs(localFwd) > halfL) {
                continue;
            }
            const float absLat = std::fabs(localLat);
            const float wx = c.worldX + ox;
            const float wz = c.worldZ + oz;

            if (absLat <= halfW) {
                int32_t tx = 0, tz = 0;
                int cx = 0, cz = 0;
                worldToTileCell(wx, wz, tx, tz, cx, cz);
                TrackCell& cell =
                    ensureTile(tx, tz).cells[static_cast<size_t>(cz * kTileCells + cx)];
                const float profile = 1.0f - (absLat / (halfW + 1e-5f)) * 0.12f;
                const float baseForLoad = std::clamp(targetSink * profile, 0.0f, wheelSinkCap);
                const float maxForLoad = std::clamp(
                    targetSink * profile * (1.0f + 0.12f * slip), 0.0f, wheelSinkCap);
                // First pass reaches ~65% of baseForLoad; subsequent passes deepen with diminishing
                // increments and converge asymptotically. Extra slip digging is rate-limited.
                const float baseRemaining = std::max(0.0f, baseForLoad - cell.sinkage);
                const float stepGain = sinkRate * (0.65f + 0.35f * (1.0f - cell.compaction));
                float add = baseRemaining * std::clamp(stepGain, 0.0f, 1.0f);
                if (add <= 0.0f && maxForLoad > cell.sinkage) {
                    add = std::min(maxForLoad - cell.sinkage, maxSlipAdd);
                }
                if (add > 0.0f) {
                    cell.sinkage = std::min(maxForLoad, cell.sinkage + add);
                    totalAddedSink += add;
                }
                cell.compaction = std::clamp(
                    cell.compaction + (1.0f - cell.compaction) * compactRate, 0.0f, 1.0f);
                cell.moisture = std::max(cell.moisture, soil.baseMoisture);
            } else if (absLat <= halfW + bermBand) {
                ++bermCellCount;
            }
        }
    }

    if (totalAddedSink > 0.0f && bermCellCount > 0) {
        const float bermInc =
            std::min(0.04f, (totalAddedSink * 0.65f) / static_cast<float>(bermCellCount));
        for (int dz = -radiusCells; dz <= radiusCells; ++dz) {
            for (int dx = -radiusCells; dx <= radiusCells; ++dx) {
                const float ox = static_cast<float>(dx) * kCellSizeM;
                const float oz = static_cast<float>(dz) * kCellSizeM;
                const float localLat = ox * rx + oz * rz;
                const float localFwd = ox * fx + oz * fz;
                if (std::fabs(localFwd) > halfL) {
                    continue;
                }
                const float absLat = std::fabs(localLat);
                if (absLat > halfW && absLat <= halfW + bermBand) {
                    int32_t tx = 0, tz = 0;
                    int cx = 0, cz = 0;
                    worldToTileCell(c.worldX + ox, c.worldZ + oz, tx, tz, cx, cz);
                    TrackCell& cell =
                        ensureTile(tx, tz).cells[static_cast<size_t>(cz * kTileCells + cx)];
                    cell.berm = std::clamp(cell.berm + bermInc, 0.0f, kMaxBermM);
                    cell.moisture = std::max(cell.moisture, soil.baseMoisture * 0.85f);
                }
            }
        }
    }

    return fb;
}

void GroundTrackField::clear() {
    tiles_.clear();
}

size_t GroundTrackField::memoryBytes() const {
    return tiles_.size() * static_cast<size_t>(kTileCells * kTileCells) * sizeof(TrackCell);
}

} // namespace Terrain
