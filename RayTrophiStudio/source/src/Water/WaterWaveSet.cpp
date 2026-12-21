#include "Water/WaterWaveSet.h"

#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace Water {

namespace {

constexpr double kTau = 6.28318530717958647692;

uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// Highest wave index (per axis) a CPU-query cascade can hold: the band edges
// (with their 1.15 cross-fade) sit at |k| = 16.4 dk for cascades 1..3.
constexpr int kCpuModeIndexLimit = 17;
constexpr uint32_t kCpuFirstCascade = 1;
constexpr double kCpuVarianceKept = 0.9996;
constexpr size_t kCpuMaxModes = 3072;

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t hashKey(const WaterWaveSetKey& k) {
    uint64_t h = 1469598103934665603ull;
    const WaterWaveSpectrumDesc& w = k.waves;
    const float f[] = {w.windSpeedMps, w.windDirectionRad, w.fetchKm, w.heightScale,
                       w.choppiness, w.timeScale, w.swellHm0Meters, w.swellPeriodSeconds,
                       w.swellDirectionRad, k.depthMeters, k.jacobianThreshold, k.foamDecayRate};
    h = fnv1a(h, f, sizeof(f));
    h = fnv1a(h, &w.seed, sizeof(w.seed));
    return h;
}

std::mutex g_cacheMutex;
const WaterWorld* g_cacheWorld = nullptr;
std::shared_ptr<const WaterWaveSetTable> g_cache;

} // namespace

bool WaterWaveSetKey::operator==(const WaterWaveSetKey& o) const {
    const WaterWaveSpectrumDesc& a = waves;
    const WaterWaveSpectrumDesc& b = o.waves;
    return a.windSpeedMps == b.windSpeedMps && a.windDirectionRad == b.windDirectionRad &&
           a.fetchKm == b.fetchKm && a.heightScale == b.heightScale &&
           a.choppiness == b.choppiness && a.timeScale == b.timeScale && a.seed == b.seed &&
           a.swellHm0Meters == b.swellHm0Meters &&
           a.swellPeriodSeconds == b.swellPeriodSeconds &&
           a.swellDirectionRad == b.swellDirectionRad && depthMeters == o.depthMeters &&
           jacobianThreshold == o.jacobianThreshold && foamDecayRate == o.foamDecayRate;
}

int WaterWaveSetTable::setForBody(uint64_t bodyId) const {
    for (const auto& p : bodyToSet) {
        if (p.first == bodyId) return static_cast<int>(p.second);
    }
    return -1;
}

const WaterWaveSet* WaterWaveSetTable::setFor(uint64_t bodyId) const {
    const int s = setForBody(bodyId);
    return (s >= 0 && static_cast<size_t>(s) < sets.size()) ? &sets[static_cast<size_t>(s)] : nullptr;
}

bool waterBodyIsSpectral(const WaterBody& body) {
    return body.enabled &&
           (body.kind == WaterBodyKind::Ocean || body.kind == WaterBodyKind::Lake);
}

WaterWaveSetKey makeWaterWaveSetKey(const WaterBody& body) {
    WaterWaveSetKey k;
    k.waves = body.waves;
    // Fields that never reach the FFT must not split sets.
    k.waves.inheritAtmosphere = false;
    k.waves.shoalingStrength = 0.0f;
    k.waves.swashStrength = 0.0f;
    k.waves.microRippleStrength = 0.0f;
    k.waves.microRippleScale = 0.0f;
    if (k.waves.swellHm0Meters <= 0.0f) {
        k.waves.swellHm0Meters = 0.0f;
        k.waves.swellPeriodSeconds = 0.0f;
        k.waves.swellDirectionRad = 0.0f;
    }
    k.depthMeters = (std::max)(body.defaultDepth, 1.0f);
    k.jacobianThreshold = body.foam.jacobianThreshold;
    k.foamDecayRate = body.foam.decayRate;
    return k;
}

double waterWaveModePhase(uint32_t seed, uint32_t cascade, int ix, int iy) {
    uint32_t h = lowbias32(static_cast<uint32_t>(iy) + 0x85ebca6bU);
    h = lowbias32(h ^ static_cast<uint32_t>(ix));
    h = lowbias32(h ^ (cascade + 0x9E3779B9U));
    h = lowbias32(h ^ seed);
    return static_cast<double>(h >> 8) * (1.0 / 16777216.0);
}

bool waterWaveModeH0(const WaterSpectrumInput& in,
                     double heightScale,
                     uint32_t seed,
                     uint32_t cascade,
                     int ix,
                     int iy,
                     WaterH0Texel& out) {
    out = WaterH0Texel{};
    if ((ix == 0 && iy == 0) || cascade >= kWaterSpectrumCascades) return false;
    const WaterCascadeBand& band = kWaterCascadeBands[cascade];
    const double dk = kTau / band.patchSizeMeters;
    const double kx = ix * dk;
    const double kz = iy * dk;
    const double kLen = std::sqrt(kx * kx + kz * kz);
    const double w2 = waterCascadeBandWeightSquared(band, kLen);
    if (w2 <= 1e-10) return false;
    const double p = waterWaveSpectrumK(kx, kz, in);
    if (!(p > 0.0)) return false;
    // |h0| = sqrt(P / 2) dk: the Hermitian pair gives height variance P dk^2
    // (W0 contract, section 3.x of WATER_V4_ARCHITECTURE_PLAN.md).
    const double amp = std::sqrt(p * 0.5 * w2) * dk * heightScale;
    if (!(amp > 0.0)) return false;
    const double phase = kTau * waterWaveModePhase(seed, cascade, ix, iy);
    const double omega = waterDispersionOmega(kLen, in.depthMeters, in.gravity);
    out.re = static_cast<float>(amp * std::cos(phase));
    out.im = static_cast<float>(amp * std::sin(phase));
    out.cycles = static_cast<float>(std::floor(omega * kWaterLoopSeconds / kTau + 0.5));
    return true;
}

void buildWaterH0Grid(const WaterWaveSetKey& key,
                      uint32_t cascade,
                      uint32_t resolution,
                      WaterH0Texel* out) {
    const int n = static_cast<int>(resolution);
    const int halfN = n / 2;
    const WaterSpectrumInput in = makeSpectrumInput(key.waves, key.depthMeters);
    const double hs = (std::max)(static_cast<double>(key.waves.heightScale), 0.0);
    for (int y = 0; y < n; ++y) {
        const int iy = (y <= halfN) ? y : y - n;
        for (int x = 0; x < n; ++x) {
            const int ix = (x <= halfN) ? x : x - n;
            WaterH0Texel& t = out[static_cast<size_t>(y) * n + x];
            // Nyquist rows have no distinct -k partner and would leak an
            // imaginary part into the real height.
            if (ix == halfN || iy == halfN) {
                t = WaterH0Texel{};
                continue;
            }
            waterWaveModeH0(in, hs, key.waves.seed, cascade, ix, iy, t);
        }
    }
}

double waterWaveLoopTime(double waterTimeSeconds, float timeScale) {
    double t = std::fmod(waterTimeSeconds * static_cast<double>(timeScale), kWaterLoopSeconds);
    if (t < 0.0) t += kWaterLoopSeconds;
    return t;
}

namespace {

void buildCpuModes(WaterWaveSet& set) {
    const WaterSpectrumInput in = makeSpectrumInput(set.key.waves, set.key.depthMeters);
    const double hs = (std::max)(static_cast<double>(set.key.waves.heightScale), 0.0);
    std::vector<WaterWaveMode> all;
    double total = 0.0;
    for (uint32_t c = kCpuFirstCascade; c < kWaterSpectrumCascades; ++c) {
        const double dk = kTau / kWaterCascadeBands[c].patchSizeMeters;
        for (int iy = -kCpuModeIndexLimit; iy <= kCpuModeIndexLimit; ++iy) {
            for (int ix = -kCpuModeIndexLimit; ix <= kCpuModeIndexLimit; ++ix) {
                WaterH0Texel t;
                if (!waterWaveModeH0(in, hs, set.key.waves.seed, c, ix, iy, t)) continue;
                WaterWaveMode m;
                m.ix = ix;
                m.iy = iy;
                m.cascade = c;
                m.kx = ix * dk;
                m.kz = iy * dk;
                const double kLen = std::sqrt(m.kx * m.kx + m.kz * m.kz);
                m.knx = m.kx / kLen;
                m.knz = m.kz / kLen;
                m.cycles = t.cycles;
                m.re = t.re;
                m.im = t.im;
                total += 2.0 * (m.re * m.re + m.im * m.im);
                all.push_back(m);
            }
        }
    }
    std::sort(all.begin(), all.end(), [](const WaterWaveMode& a, const WaterWaveMode& b) {
        return a.re * a.re + a.im * a.im > b.re * b.re + b.im * b.im;
    });
    double kept = 0.0;
    set.modes.clear();
    for (const WaterWaveMode& m : all) {
        if (total > 0.0 && kept >= kCpuVarianceKept * total) break;
        if (set.modes.size() >= kCpuMaxModes) break;
        kept += 2.0 * (m.re * m.re + m.im * m.im);
        set.modes.push_back(m);
    }
    set.modeVarianceKept = (total > 0.0) ? kept / total : 1.0;
}

} // namespace

std::shared_ptr<const WaterWaveSetTable> buildWaterWaveSets(const WaterWorld& world) {
    auto table = std::make_shared<WaterWaveSetTable>();
    table->layoutVersion = world.layoutVersion();
    for (const WaterBody& body : world.bodies()) {
        if (!waterBodyIsSpectral(body)) continue;
        const WaterWaveSetKey key = makeWaterWaveSetKey(body);
        int found = -1;
        for (size_t i = 0; i < table->sets.size(); ++i) {
            if (table->sets[i].key == key) {
                found = static_cast<int>(i);
                break;
            }
        }
        if (found < 0 && table->sets.size() < kWaterMaxWaveSets) {
            WaterWaveSet set;
            set.index = static_cast<uint32_t>(table->sets.size());
            set.key = key;
            set.stats = computeWaterSpectrumStats(key.waves, key.depthMeters, 128u);
            buildCpuModes(set);
            set.contentHash = hashKey(key);
            table->sets.push_back(std::move(set));
            found = static_cast<int>(table->sets.size() - 1);
        } else if (found < 0) {
            table->overflowBodies.push_back(body.id);
            found = 0;
        }
        table->sets[static_cast<size_t>(found)].bodyIds.push_back(body.id);
        table->bodyToSet.emplace_back(body.id, static_cast<uint32_t>(found));
    }
    return table;
}

std::shared_ptr<const WaterWaveSetTable> acquireWaterWaveSets(const WaterWorld& world) {
    std::lock_guard<std::mutex> lock(g_cacheMutex);
    if (g_cache && g_cacheWorld == &world && g_cache->layoutVersion == world.layoutVersion()) {
        return g_cache;
    }
    std::shared_ptr<const WaterWaveSetTable> fresh = buildWaterWaveSets(world);
    if (!fresh->overflowBodies.empty() &&
        (!g_cache || g_cache->overflowBodies != fresh->overflowBodies)) {
        std::fprintf(stderr,
                     "[Water] %zu spectral bodies need their own sea but only %u wave sets "
                     "exist on this platform; they use set 0's waves (water.status "
                     "wave_sets.overflow_body_ids)\n",
                     fresh->overflowBodies.size(), kWaterMaxWaveSets);
    }
    g_cache = fresh;
    g_cacheWorld = &world;
    return g_cache;
}

namespace {
constexpr int kTableL = kCpuModeIndexLimit;
constexpr int kTableW = 2 * kTableL + 1;
} // namespace

// e^{i n dk x} for n in [-L, L], per cascade and axis: one sin/cos per table,
// the rest by recurrence (17 steps of double rounding ~1e-15).
struct WaterWaveSetSampler::Tables {
    double xr[kWaterSpectrumCascades * kTableW];
    double xi[kWaterSpectrumCascades * kTableW];
    double zr[kWaterSpectrumCascades * kTableW];
    double zi[kWaterSpectrumCascades * kTableW];
};

WaterWaveSetSampler::WaterWaveSetSampler(const WaterWaveSet& set, double waterTimeSeconds)
    : set_(&set) {
    const double loopTime = waterWaveLoopTime(waterTimeSeconds, set.key.waves.timeScale);
    const double cyclesToPhase = loopTime / kWaterLoopSeconds;
    const size_t n = set.modes.size();
    re_.resize(n); im_.resize(n);
    kx_.resize(n); kz_.resize(n); knx_.resize(n); knz_.resize(n);
    jx_.resize(n); jz_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const WaterWaveMode& m = set.modes[i];
        // Same phase as the GPU: 2 pi fract(cycles t / T); h0 e^{-i phi}.
        const double tp = m.cycles * cyclesToPhase;
        const double phi = kTau * (tp - std::floor(tp));
        const double c = std::cos(phi);
        const double sn = std::sin(phi);
        re_[i] = m.re * c + m.im * sn;
        im_[i] = m.im * c - m.re * sn;
        kx_[i] = m.kx;
        kz_[i] = m.kz;
        knx_[i] = m.knx;
        knz_[i] = m.knz;
        jx_[i] = static_cast<uint16_t>(m.cascade * kTableW + (m.ix + kTableL));
        jz_[i] = static_cast<uint16_t>(m.cascade * kTableW + (m.iy + kTableL));
    }
}

void WaterWaveSetSampler::fillTables(double x0, double z0, Tables& t) const {
    for (uint32_t c = kCpuFirstCascade; c < kWaterSpectrumCascades; ++c) {
        const double dk = kTau / kWaterCascadeBands[c].patchSizeMeters;
        auto fill = [&](double pos, double* r, double* im) {
            const double cr = std::cos(dk * pos);
            const double ci = std::sin(dk * pos);
            r[kTableL] = 1.0;
            im[kTableL] = 0.0;
            for (int k = 1; k <= kTableL; ++k) {
                const double pr = r[kTableL + k - 1], pi = im[kTableL + k - 1];
                r[kTableL + k] = pr * cr - pi * ci;
                im[kTableL + k] = pr * ci + pi * cr;
                r[kTableL - k] = r[kTableL + k];
                im[kTableL - k] = -im[kTableL + k];
            }
        };
        fill(x0, t.xr + c * kTableW, t.xi + c * kTableW);
        fill(z0, t.zr + c * kTableW, t.zi + c * kTableW);
    }
}

void WaterWaveSetSampler::displacementAtRest(double x0, double z0, double& dx, double& dz) const {
    Tables t;
    fillTables(x0, z0, t);
    double sx = 0.0, sz = 0.0;
    const size_t n = re_.size();
    for (size_t i = 0; i < n; ++i) {
        const double xr = t.xr[jx_[i]], xi = t.xi[jx_[i]];
        const double zr = t.zr[jz_[i]], zi = t.zi[jz_[i]];
        const double er = xr * zr - xi * zi;
        const double ei = xr * zi + xi * zr;
        const double sIm = re_[i] * ei + im_[i] * er;
        sx += knx_[i] * sIm;
        sz += knz_[i] * sIm;
    }
    const double chop = static_cast<double>(set_->key.waves.choppiness);
    dx = -2.0 * chop * sx;
    dz = -2.0 * chop * sz;
}

void WaterWaveSetSampler::evaluateAtRest(double x0, double z0, WaterWaveEval& out) const {
    out = WaterWaveEval{};
    Tables t;
    fillTables(x0, z0, t);
    double h = 0.0, sx = 0.0, sz = 0.0, hx = 0.0, hz = 0.0;
    double dxx = 0.0, dxz = 0.0, dzz = 0.0;
    const size_t n = re_.size();
    for (size_t i = 0; i < n; ++i) {
        const double xr = t.xr[jx_[i]], xi = t.xi[jx_[i]];
        const double zr = t.zr[jz_[i]], zi = t.zi[jz_[i]];
        // e^{i k.x} from the tables, then S = a e^{i k.x}.
        const double er = xr * zr - xi * zi;
        const double ei = xr * zi + xi * zr;
        const double sRe = re_[i] * er - im_[i] * ei;
        const double sIm = re_[i] * ei + im_[i] * er;
        // h = 2 Re S, D = 2 Re(i k^ S) = -2 k^ Im S; d/dx of 2 Re(a e^{i theta})
        // = -2 kx Im S; d/dx of -2 knx Im S = -2 knx kx Re S.
        h += sRe;
        sx += knx_[i] * sIm;
        sz += knz_[i] * sIm;
        hx += kx_[i] * sIm;
        hz += kz_[i] * sIm;
        dxx += knx_[i] * kx_[i] * sRe;
        dxz += knx_[i] * kz_[i] * sRe; // == knz kx Re S (k^x kz = k^z kx)
        dzz += knz_[i] * kz_[i] * sRe;
    }
    const double chop = static_cast<double>(set_->key.waves.choppiness);
    out.height = 2.0 * h;
    out.dispX = -2.0 * chop * sx;
    out.dispZ = -2.0 * chop * sz;
    out.dHdx = -2.0 * hx;
    out.dHdz = -2.0 * hz;
    out.dDxdx = -2.0 * chop * dxx;
    out.dDxdz = -2.0 * chop * dxz;
    out.dDzdx = out.dDxdz;
    out.dDzdz = -2.0 * chop * dzz;
}

void evaluateWaveSetAtRest(const WaterWaveSet& set, double x0, double z0,
                           double loopTime, WaterWaveEval& out) {
    // loopTime is already scaled and wrapped: undo the scale for the sampler.
    const double ts = static_cast<double>(set.key.waves.timeScale);
    const WaterWaveSetSampler sampler(set, ts > 0.0 ? loopTime / ts : 0.0);
    sampler.evaluateAtRest(x0, z0, out);
}

WaterWaveSurface sampleWaveSetSurface(const WaterWaveSet& set, double x, double z,
                                      double waterTimeSeconds, int iterations) {
    return WaterWaveSetSampler(set, waterTimeSeconds).sample(x, z, iterations);
}

WaterWaveSurface WaterWaveSetSampler::sample(double x, double z, int iterations) const {
    const WaterWaveSet& set = *set_;
    WaterWaveSurface out;
    // Fixed point x0 = x - D(x0); converges like the wave steepness, so a
    // couple of steps reach a millimetre. Only D is needed until the last step.
    double x0 = x;
    double z0 = z;
    for (int i = 0; i < iterations; ++i) {
        double dx = 0.0, dz = 0.0;
        displacementAtRest(x0, z0, dx, dz);
        const double nx = x - dx;
        const double nz = z - dz;
        const double step = std::fabs(nx - x0) + std::fabs(nz - z0);
        x0 = nx;
        z0 = nz;
        if (step < 1e-3) break;
    }
    WaterWaveEval e;
    evaluateAtRest(x0, z0, e);
    out.restX = x0;
    out.restZ = z0;
    out.residualMeters = std::hypot(x0 + e.dispX - x, z0 + e.dispZ - z);
    out.height = e.height;
    // Tangents of the displaced surface P(x0, z0) = (x0 + Dx, h, z0 + Dz).
    const double tx[3] = {1.0 + e.dDxdx, e.dHdx, e.dDzdx};
    const double tz[3] = {e.dDxdz, e.dHdz, 1.0 + e.dDzdz};
    double n[3] = {tz[1] * tx[2] - tz[2] * tx[1],
                   tz[2] * tx[0] - tz[0] * tx[2],
                   tz[0] * tx[1] - tz[1] * tx[0]};
    if (n[1] < 0.0) {
        n[0] = -n[0];
        n[1] = -n[1];
        n[2] = -n[2];
    }
    const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    out.normal = (len > 1e-9)
        ? Vec3(static_cast<float>(n[0] / len), static_cast<float>(n[1] / len),
               static_cast<float>(n[2] / len))
        : Vec3(0.0f, 1.0f, 0.0f);
    out.jacobian = (1.0 + e.dDxdx) * (1.0 + e.dDzdz) - e.dDxdz * e.dDzdx;
    // Same fold measure as water_fft_combine.comp, gated to crests by the
    // set's height sigma.
    const double sigma = (std::max)(0.25 * set.stats.hm0Grid, 1e-4);
    const double tCrest = std::clamp((e.height - 0.5 * sigma) / sigma, 0.0, 1.0);
    const double crest = tCrest * tCrest * (3.0 - 2.0 * tCrest);
    const double fold = std::clamp((static_cast<double>(set.key.jacobianThreshold) - out.jacobian) * 3.0,
                                   0.0, 1.0);
    out.foam = fold * crest;
    return out;
}

} // namespace Water
