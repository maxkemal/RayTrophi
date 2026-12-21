#pragma once

// Water V4 wave spectrum, evaluated on the CPU only (W1).
//
// WaterWaveSet.cpp turns this density into the h0 modes the GPU FFT animates
// and the CPU wave query sums, so there is ONE sea. The stats below say, in
// metres, what the GPU should produce (significant wave height per cascade):
// a sea that is quietly 40 % too small looks plausible and nobody reports it.

#include "Water/WaterTypes.h"

#include <array>
#include <cstdint>

namespace Water {

// One FFT cascade: periodic patch plus the wavenumber band it owns. The bands
// overlap only inside smooth cross-fades whose squared weights sum to one, so
// the cascades together carry the spectrum exactly once.
struct WaterCascadeBand {
    float patchSizeMeters;
    float kMin; // rad/m, 0 = no low cut
    float kMax; // rad/m, >= 500 = no high cut
};

// Four cascades since W1: the 1024 m patch carries long swell, which in a
// 256 m tile could not exist (and repeated every 256 m, K6).
inline constexpr uint32_t kWaterSpectrumCascades = 4;
inline constexpr std::array<WaterCascadeBand, kWaterSpectrumCascades> kWaterCascadeBands = {{
    {  16.0f, 1.40f,   1000.0f},
    {  64.0f, 0.35f,    1.40f},
    { 256.0f, 0.0875f,  0.35f},
    {1024.0f, 0.00f,    0.0875f},
}};

// Wave phases are quantised to whole cycles of this period, so water time can
// wrap to [0, period) without a visible seam (W0 decision, plan section 3).
inline constexpr double kWaterLoopSeconds = 3600.0;

struct WaterSpectrumInput {
    float windSpeedMps = 8.0f;
    float windDirectionRad = 0.0f;
    float fetchKm = 120.0f;
    float depthMeters = 15.0f;
    float gravity = 9.81f;
    // Swell component (0 m = none). swellNorm is filled by makeSpectrumInput:
    // the JONSWAP shape scale that integrates to (swellHm0 / 4)^2.
    float swellHm0Meters = 0.0f;
    float swellPeriodSeconds = 12.0f;
    float swellDirectionRad = 0.0f;
    double swellNorm = 0.0;
};

WaterSpectrumInput makeSpectrumInput(const WaterWaveSpectrumDesc& waves, float depthMeters);

// Linear dispersion with finite depth: omega = sqrt(g k tanh(k h)).
double waterDispersionOmega(double k, double depthMeters, double g);

// JONSWAP S(omega) with TMA finite-depth correction, m^2 s.
double waterJonswapTmaOmega(double omega, const WaterSpectrumInput& in);

// Directional wavenumber density P(kx, kz) in m^4 (integral over the k plane =
// height variance): wind sea + swell.
double waterWaveSpectrumK(double kx, double kz, const WaterSpectrumInput& in);

// Cascade cross-fade weight for |k| (squared weights of all cascades sum to 1).
double waterCascadeBandWeightSquared(const WaterCascadeBand& band, double kLen);

struct WaterSpectrumStats {
    // 4 * sqrt(integral S d omega), no grid, no capillary damping: the sea state
    // the parameters ask for.
    double hm0Spectrum = 0.0;
    // 4 * sqrt(sum of the discrete GPU modes): what the FFT grid can carry.
    // Measured 4 sigma(h) of the GPU buffer is compared against THIS number.
    double hm0Grid = 0.0;
    std::array<double, kWaterSpectrumCascades> cascadeSigma{}; // metres, after heightScale
    double peakPeriodSeconds = 0.0;     // wind sea
    double peakWavelengthMeters = 0.0;  // wind sea, depth-corrected
    double swellWavelengthMeters = 0.0; // 0 without swell
    double heightScale = 1.0;
};

// heightScale is applied to every height number in the result.
WaterSpectrumStats computeWaterSpectrumStats(const WaterWaveSpectrumDesc& waves,
                                             float depthMeters,
                                             uint32_t fftResolution);

// Cheap 1D estimate (no grid sum) for per-query use: 4 * sqrt(integral S).
double waterSpectrumHm0(const WaterSpectrumInput& in);

// Conversion only: the GPU height Hm0 a pre-version-5 file produced with its
// `amplitude` value (old normalisation: unnormalised spreading, no dw/dk/k
// Jacobian). Used once while loading so an old scene keeps its wave height.
double legacyAmplitudeGridHm0(const WaterWaveSpectrumDesc& waves,
                              float legacyAmplitude,
                              float depthMeters,
                              uint32_t fftResolution);

} // namespace Water
