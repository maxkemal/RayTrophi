#pragma once

// Water V4 wave sets (W1): ONE sea for the GPU and the CPU.
//
// Every spectral body (Ocean, Lake) is assigned a wave set. A set owns the
// complex amplitudes h0(k) of all its modes, generated on the CPU from the
// integers (seed, cascade, kx index, ky index) - never from a texture
// coordinate - so:
//   * the GPU FFT animates exactly these modes (uploaded when they change),
//   * the CPU wave query sums the long and mid bands of the SAME modes
//     (boats, buoyancy, characters ride the wave that is drawn),
//   * 64^2 (Android) and 128^2 (desktop) draw the same long waves.
//
// Thread contract: acquireWaterWaveSets() reads WaterWorld and must be called
// on the thread that edits the world (the main/frame thread). The returned
// table is immutable; hand the shared_ptr to worker threads freely.

#include "Water/WaterSpectrum.h"
#include "Water/WaterTypes.h"
#include "Vec3.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Water {

class WaterWorld;
struct WaterBody;

// GPU texture layers are sets x cascades; Android carries fewer sets.
#if defined(__ANDROID__)
inline constexpr uint32_t kWaterMaxWaveSets = 2;
#else
inline constexpr uint32_t kWaterMaxWaveSets = 4;
#endif
inline constexpr uint32_t kWaterWaveLayers = kWaterMaxWaveSets * kWaterSpectrumCascades;

// One h0 texel as the spectrum shader reads it (std430 vec4):
// re, im = h0(k) in metres; cycles = omega quantised to whole cycles of
// kWaterLoopSeconds (the phase at loop time t is 2 pi fract(cycles t / T)).
struct WaterH0Texel {
    float re = 0.0f;
    float im = 0.0f;
    float cycles = 0.0f;
    float pad = 0.0f;
};
static_assert(sizeof(WaterH0Texel) == 16, "WaterH0Texel must match the std430 vec4 in water_fft_spectrum.comp");

// The parameters that change a set's GPU buffer or its CPU modes. Bodies with
// equal keys share one set (an archipelago of lakes costs one FFT).
struct WaterWaveSetKey {
    WaterWaveSpectrumDesc waves;
    float depthMeters = 15.0f; // clamped >= 1 like the spectrum
    float jacobianThreshold = 0.85f;
    float foamDecayRate = 0.45f;
    bool operator==(const WaterWaveSetKey& o) const;
};

// A mode of the CPU query (long + mid bands).
struct WaterWaveMode {
    int ix = 0;        // wave index on the cascade grid
    int iy = 0;
    uint32_t cascade = 1;
    double kx = 0.0;
    double kz = 0.0;
    double knx = 0.0; // k / |k|
    double knz = 0.0;
    double cycles = 0.0;
    double re = 0.0;
    double im = 0.0;
};

struct WaterWaveSet {
    uint32_t index = 0;
    WaterWaveSetKey key;
    std::vector<uint64_t> bodyIds;
    WaterSpectrumStats stats; // at 128^2, heightScale applied
    // Cascades 1..3 (lambda > 4.5 m), pruned to the strongest modes holding
    // modeVarianceKept of their variance. Cascade 0 (capillary/detail) is
    // not in the CPU query: its sigma is stats.cascadeSigma[0].
    std::vector<WaterWaveMode> modes;
    double modeVarianceKept = 1.0;
    // Changes whenever the GPU buffer of this set must be rebuilt.
    uint64_t contentHash = 0;
};

struct WaterWaveSetTable {
    uint64_t layoutVersion = 0;
    std::vector<WaterWaveSet> sets;
    std::vector<std::pair<uint64_t, uint32_t>> bodyToSet; // body id -> set index
    // Spectral bodies beyond kWaterMaxWaveSets distinct seas. They are drawn
    // and queried with set 0 (K12: was a silent drop of the body's waves).
    std::vector<uint64_t> overflowBodies;
    // Returns -1 when the body has no set (river, volume, disabled, unknown).
    int setForBody(uint64_t bodyId) const;
    const WaterWaveSet* setFor(uint64_t bodyId) const;
};

std::shared_ptr<const WaterWaveSetTable> acquireWaterWaveSets(const WaterWorld& world);
// Pure builder (no cache): what acquireWaterWaveSets() returns for `world`.
std::shared_ptr<const WaterWaveSetTable> buildWaterWaveSets(const WaterWorld& world);

bool waterBodyIsSpectral(const WaterBody& body);
WaterWaveSetKey makeWaterWaveSetKey(const WaterBody& body);

// Phase of mode (ix, iy) of `cascade`, in [0, 1). Integer hash only.
double waterWaveModePhase(uint32_t seed, uint32_t cascade, int ix, int iy);

// h0 of one mode; false (and zero) for DC, Nyquist rows and modes outside the
// cascade band. Identical for every grid resolution that contains (ix, iy).
bool waterWaveModeH0(const WaterSpectrumInput& in,
                     double heightScale,
                     uint32_t seed,
                     uint32_t cascade,
                     int ix,
                     int iy,
                     WaterH0Texel& out);

// The GPU upload of one set and cascade: res x res texels in unshifted DFT
// order (index 0 = DC), row-major.
void buildWaterH0Grid(const WaterWaveSetKey& key,
                      uint32_t cascade,
                      uint32_t resolution,
                      WaterH0Texel* out);

// Water time -> the scaled, wrapped loop time the GPU uses for this set.
double waterWaveLoopTime(double waterTimeSeconds, float timeScale);

struct WaterWaveEval {
    double height = 0.0;
    double dispX = 0.0; // horizontal displacement, choppiness applied
    double dispZ = 0.0;
    double dHdx = 0.0;
    double dHdz = 0.0;
    double dDxdx = 0.0;
    double dDxdz = 0.0;
    double dDzdx = 0.0;
    double dDzdz = 0.0;
};

// Sum of the set's CPU modes at REST position (x0, z0).
void evaluateWaveSetAtRest(const WaterWaveSet& set, double x0, double z0,
                           double loopTime, WaterWaveEval& out);

struct WaterWaveSurface {
    double height = 0.0;       // metres above the body elevation
    Vec3 normal = Vec3(0.0f, 1.0f, 0.0f);
    double jacobian = 1.0;     // < threshold = folding crest
    double foam = 0.0;         // crest foam 0..1 from the fold
    double restX = 0.0;        // rest position whose displaced point is (x, z)
    double restZ = 0.0;
    double residualMeters = 0.0; // |x0 + D(x0) - x| after the iterations
};

// Surface over world (x, z): inverts the horizontal displacement (fixed
// point, `iterations` steps) so the height is that of the DISPLACED surface,
// i.e. the one the vertex shader draws.
WaterWaveSurface sampleWaveSetSurface(const WaterWaveSet& set, double x, double z,
                                      double waterTimeSeconds, int iterations = 4);

// One wave set frozen at one water time: the time phase of every mode is
// applied once here, so each evaluation costs only complex multiplies (the
// position phase comes from per-axis tables, no sin/cos per mode). Build one
// per (set, time) and sample many points with it.
class WaterWaveSetSampler {
public:
    WaterWaveSetSampler(const WaterWaveSet& set, double waterTimeSeconds);
    // Sum of the set's CPU modes at REST position (x0, z0).
    void evaluateAtRest(double x0, double z0, WaterWaveEval& out) const;
    // Surface over world (x, z), horizontal displacement inverted.
    WaterWaveSurface sample(double x, double z, int iterations = 4) const;
    const WaterWaveSet& set() const { return *set_; }

    // Horizontal displacement only (the inversion steps need nothing else).
    void displacementAtRest(double x0, double z0, double& dx, double& dz) const;

private:
    struct Tables;
    void fillTables(double x0, double z0, Tables& t) const;

    const WaterWaveSet* set_;
    // Structure of arrays over the set's modes (contiguous for the hot loop).
    std::vector<double> re_; // h0 e^{-i phi(t)}
    std::vector<double> im_;
    std::vector<double> kx_, kz_, knx_, knz_;
    std::vector<uint16_t> jx_, jz_; // table columns: cascade * (2L+1) + (index + L)
};


} // namespace Water
