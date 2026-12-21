#include "Water/WaterSpectrum.h"

#include <algorithm>
#include <cmath>

namespace Water {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTau = 6.28318530717958647692;

double smoothstep(double e0, double e1, double x) {
    const double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

double clampedDepth(double depth) { return (std::max)(depth, 0.25); }

constexpr double kLnGamma = 1.1939224684724346; // ln(3.3), JONSWAP peak enhancement

// Unscaled JONSWAP shape omega^-5 exp(-1.25 (wp/w)^4) gamma^r. Written with
// products and one log instead of pow(): the h0 build evaluates it for every
// mode of four 128^2 grids whenever a wave parameter changes.
double jonswapShape(double omega, double omegaP) {
    if (omega <= 1e-6) return 0.0;
    const double sigma = (omega <= omegaP) ? 0.07 : 0.09;
    const double d = (omega - omegaP) / (sigma * omegaP);
    const double r = std::exp(-0.5 * d * d);
    const double q = omegaP / omega;
    const double q2 = q * q;
    const double w2 = omega * omega;
    return std::exp(-1.25 * q2 * q2 + r * kLnGamma) / (w2 * w2 * omega);
}

double jonswapCore(double omega, const WaterSpectrumInput& in) {
    if (omega <= 1e-6) return 0.0;
    const double g = in.gravity;
    const double V = (std::max)(static_cast<double>(in.windSpeedMps), 0.5);
    const double F = (std::max)(static_cast<double>(in.fetchKm) * 1000.0, 10.0);
    const double alpha = 0.076 * std::pow((V * V) / (F * g), 0.22);
    const double omegaP = 22.0 * std::pow((g * g) / (V * F), 1.0 / 3.0);
    return alpha * g * g * jonswapShape(omega, omegaP);
}

double swellOmegaP(const WaterSpectrumInput& in) {
    return kTau / (std::max)(static_cast<double>(in.swellPeriodSeconds), 1.0);
}

double swellCore(double omega, const WaterSpectrumInput& in) {
    if (in.swellNorm <= 0.0) return 0.0;
    return in.swellNorm * jonswapShape(omega, swellOmegaP(in));
}

// cos^{2s}(dtheta / 2) spreading normalised over the circle; s = 16 is a
// typical narrow swell (most energy within +-25 degrees).
constexpr double kSwellSpreadS = 16.0;
double swellSpreading(double dTheta) {
    static const double norm = std::exp(std::lgamma(kSwellSpreadS + 1.0) -
                                        std::lgamma(kSwellSpreadS + 0.5)) /
                               (2.0 * std::sqrt(kPi));
    const double c = std::cos(0.5 * dTheta);
    return norm * std::pow(c * c, kSwellSpreadS);
}

double tmaFactor(double omega, double depth, double g) {
    const double omegaH = omega * std::sqrt(clampedDepth(depth) / g);
    if (omegaH <= 1.0) return 0.5 * omegaH * omegaH;
    if (omegaH < 2.0) {
        const double t = 2.0 - omegaH;
        return 1.0 - 0.5 * t * t;
    }
    return 1.0;
}

double peakOmega(const WaterSpectrumInput& in) {
    const double g = in.gravity;
    const double V = (std::max)(static_cast<double>(in.windSpeedMps), 0.5);
    const double F = (std::max)(static_cast<double>(in.fetchKm) * 1000.0, 10.0);
    return 22.0 * std::pow((g * g) / (V * F), 1.0 / 3.0);
}

// Pre-version-5 GPU density: S(omega) * TMA * (2/pi)(0.15 + 0.85 cos^2), no
// Jacobian. Kept only for legacyAmplitudeGridHm0().
double legacyDensityK(double kx, double kz, const WaterSpectrumInput& in) {
    const double kLen = std::sqrt(kx * kx + kz * kz);
    if (kLen < 1e-5) return 0.0;
    const double omega = waterDispersionOmega(kLen, in.depthMeters, in.gravity);
    const double c = (std::max)((kx * std::cos(in.windDirectionRad) +
                                 kz * std::sin(in.windDirectionRad)) / kLen, 0.0);
    const double directional = (2.0 / kPi) * (0.15 + 0.85 * c * c);
    return (std::max)(jonswapCore(omega, in) * tmaFactor(omega, in.depthMeters, in.gravity) *
                          directional * std::exp(-kLen * kLen * 0.0004),
                      0.0);
}

template <typename Density>
double gridVariance(const WaterCascadeBand& band, uint32_t n, Density density,
                    bool squaredWeight) {
    const int N = static_cast<int>(n);
    const int halfN = N / 2;
    const double dk = kTau / band.patchSizeMeters;
    double sum = 0.0;
    for (int y = 0; y < N; ++y) {
        const int iy = (y <= halfN) ? y : y - N;
        if (iy == halfN || iy == -halfN) continue; // Nyquist rows carry no energy
        for (int x = 0; x < N; ++x) {
            const int ix = (x <= halfN) ? x : x - N;
            if (ix == halfN || ix == -halfN) continue;
            if (ix == 0 && iy == 0) continue;
            const double kx = ix * dk;
            const double kz = iy * dk;
            const double kLen = std::sqrt(kx * kx + kz * kz);
            const double w2 = waterCascadeBandWeightSquared(band, kLen);
            if (w2 <= 0.0) continue;
            sum += density(kx, kz) * (squaredWeight ? w2 : w2 * w2);
        }
    }
    return sum * dk * dk;
}

} // namespace

WaterSpectrumInput makeSpectrumInput(const WaterWaveSpectrumDesc& waves, float depthMeters) {
    WaterSpectrumInput in;
    in.windSpeedMps = waves.windSpeedMps;
    in.windDirectionRad = waves.windDirectionRad;
    in.fetchKm = waves.fetchKm;
    in.depthMeters = (std::max)(depthMeters, 1.0f);
    in.swellHm0Meters = (std::max)(waves.swellHm0Meters, 0.0f);
    in.swellPeriodSeconds = waves.swellPeriodSeconds;
    in.swellDirectionRad = waves.swellDirectionRad;
    in.swellNorm = 0.0;
    if (in.swellHm0Meters > 0.0f) {
        // Scale the unit shape so the DEEP-water swell has the requested Hm0;
        // TMA then lowers it in shallow water, as a real swell shoals.
        const double wp = swellOmegaP(in);
        const int steps = 128;
        const double lo = std::log(0.4 * wp);
        const double hi = std::log(6.0 * wp);
        double sum = 0.0;
        double prevW = std::exp(lo);
        double prevS = jonswapShape(prevW, wp);
        for (int i = 1; i <= steps; ++i) {
            const double w = std::exp(lo + (hi - lo) * i / steps);
            const double s = jonswapShape(w, wp);
            sum += 0.5 * (s + prevS) * (w - prevW);
            prevW = w;
            prevS = s;
        }
        const double target = (in.swellHm0Meters / 4.0) * (in.swellHm0Meters / 4.0);
        in.swellNorm = (sum > 0.0) ? target / sum : 0.0;
    }
    return in;
}

double waterDispersionOmega(double k, double depthMeters, double g) {
    return std::sqrt(g * k * std::tanh((std::min)(k * clampedDepth(depthMeters), 20.0)));
}

double waterJonswapTmaOmega(double omega, const WaterSpectrumInput& in) {
    return (jonswapCore(omega, in) + swellCore(omega, in)) *
           tmaFactor(omega, in.depthMeters, in.gravity);
}

double waterWaveSpectrumK(double kx, double kz, const WaterSpectrumInput& in) {
    const double kLen = std::sqrt(kx * kx + kz * kz);
    if (kLen < 1e-5) return 0.0;
    const double g = in.gravity;
    const double omega = waterDispersionOmega(kLen, in.depthMeters, g);
    if (omega <= 1e-6) return 0.0;
    const double kh = (std::min)(kLen * clampedDepth(in.depthMeters), 20.0);
    const double sech = 1.0 / std::cosh(kh);
    const double dOmegaDk = g * (std::tanh(kh) + kh * sech * sech) / (2.0 * omega);
    const double c = (std::max)((kx * std::cos(in.windDirectionRad) +
                                 kz * std::sin(in.windDirectionRad)) / kLen, 0.0);
    // Normalised: integral over theta of (0.15 + 0.85 cos^2_+) = 0.725 pi.
    const double spreading = (0.15 + 0.85 * c * c) / (0.725 * kPi);
    double directional = jonswapCore(omega, in) * spreading;
    if (in.swellNorm > 0.0) {
        const double theta = std::atan2(kz, kx);
        directional += swellCore(omega, in) * swellSpreading(theta - in.swellDirectionRad);
    }
    const double damping = std::exp(-kLen * kLen * 0.0004);
    return (std::max)(directional * tmaFactor(omega, in.depthMeters, g) * dOmegaDk / kLen *
                          damping,
                      0.0);
}

double waterCascadeBandWeightSquared(const WaterCascadeBand& band, double kLen) {
    double w = 1.0;
    if (kLen < 1e-5) return 0.0;
    if (band.kMin > 0.0f) w *= smoothstep(band.kMin * 0.85, band.kMin * 1.15, kLen);
    if (band.kMax > 0.0f && band.kMax < 500.0f)
        w *= 1.0 - smoothstep(band.kMax * 0.85, band.kMax * 1.15, kLen);
    return w;
}

double waterSpectrumHm0(const WaterSpectrumInput& in) {
    double wp = peakOmega(in);
    if (in.swellNorm > 0.0) wp = (std::min)(wp, swellOmegaP(in));
    // Log-spaced trapezoid from 0.3 wp to 30 rad/s covers > 99.9 % of the energy.
    const int steps = 128;
    const double lo = std::log(0.3 * wp);
    const double hi = std::log((std::max)(30.0, 4.0 * wp));
    double sum = 0.0;
    double prevW = std::exp(lo);
    double prevS = waterJonswapTmaOmega(prevW, in);
    for (int i = 1; i <= steps; ++i) {
        const double w = std::exp(lo + (hi - lo) * i / steps);
        const double s = waterJonswapTmaOmega(w, in);
        sum += 0.5 * (s + prevS) * (w - prevW);
        prevW = w;
        prevS = s;
    }
    return 4.0 * std::sqrt((std::max)(sum, 0.0));
}

WaterSpectrumStats computeWaterSpectrumStats(const WaterWaveSpectrumDesc& waves,
                                             float depthMeters,
                                             uint32_t fftResolution) {
    WaterSpectrumStats st;
    const WaterSpectrumInput in = makeSpectrumInput(waves, depthMeters);
    const double hs = (std::max)(static_cast<double>(waves.heightScale), 0.0);
    st.heightScale = hs;
    st.hm0Spectrum = waterSpectrumHm0(in) * hs;
    const uint32_t n = (std::max)(fftResolution, 8u);
    double total = 0.0;
    for (uint32_t c = 0; c < kWaterSpectrumCascades; ++c) {
        const double var = gridVariance(
            kWaterCascadeBands[c], n,
            [&in](double kx, double kz) { return waterWaveSpectrumK(kx, kz, in); },
            /*squaredWeight*/ true);
        st.cascadeSigma[c] = std::sqrt(var) * hs;
        total += var;
    }
    st.hm0Grid = 4.0 * std::sqrt(total) * hs;
    const double wp = peakOmega(in);
    st.peakPeriodSeconds = kTau / wp;
    // Deep-water wavelength at the peak, corrected for depth by one fixed-point pass.
    double k = wp * wp / in.gravity;
    for (int i = 0; i < 8; ++i) {
        k = wp * wp / (in.gravity * std::tanh((std::min)(k * clampedDepth(in.depthMeters), 20.0)));
    }
    st.peakWavelengthMeters = kTau / k;
    if (in.swellNorm > 0.0) {
        const double ws = swellOmegaP(in);
        double ks = ws * ws / in.gravity;
        for (int i = 0; i < 8; ++i) {
            ks = ws * ws / (in.gravity * std::tanh((std::min)(ks * clampedDepth(in.depthMeters), 20.0)));
        }
        st.swellWavelengthMeters = kTau / ks;
    }
    return st;
}

double legacyAmplitudeGridHm0(const WaterWaveSpectrumDesc& waves,
                              float legacyAmplitude,
                              float depthMeters,
                              uint32_t fftResolution) {
    // The three cascades those files were made with.
    static constexpr WaterCascadeBand kLegacyBands[3] = {
        {16.0f, 1.40f, 1000.0f}, {64.0f, 0.35f, 1.40f}, {256.0f, 0.00f, 0.35f}};
    const WaterSpectrumInput in = makeSpectrumInput(waves, depthMeters);
    const uint32_t n = (std::max)(fftResolution, 8u);
    double total = 0.0;
    for (uint32_t c = 0; c < 3; ++c) {
        // Old shader: h0 = xi * sqrt(P) * amplitude * dk * 0.7071 * mask, xi a
        // complex Gaussian with unit variance PER COMPONENT, so |h0|^2 averages
        // amplitude^2 dk^2 P mask^2 and the Hermitian pair doubles the height
        // variance (measured in a numpy replica: 4 sigma = 1.33 x the single sum).
        total += 2.0 * gridVariance(
            kLegacyBands[c], n,
            [&in](double kx, double kz) { return legacyDensityK(kx, kz, in); },
            /*squaredWeight*/ false);
    }
    return 4.0 * std::sqrt(total) * (std::max)(static_cast<double>(legacyAmplitude), 0.0);
}

} // namespace Water
