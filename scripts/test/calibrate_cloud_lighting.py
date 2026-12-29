"""Offline B1 cloud lighting calibration (docs/dev/AJAN_KOORDINASYON.md B1 step 1).

Computes a Monte Carlo multi-scattering slab reference at sun elevations 45/10/3 deg
for fair-weather cumulus (tau_v=8) and overcast stratus (tau_v=45), then evaluates
the current cloud_rt.glsl Wrenninge octave + diffusion tail + powder model against
the reference and fits improved coefficients.

Usage:
    python -B scripts/test/calibrate_cloud_lighting.py
"""
from __future__ import annotations

import math
import numpy as np

PI = math.pi
ISO = 1.0 / (4.0 * PI)


def phase_hg(g: float, mu: np.ndarray | float) -> np.ndarray | float:
    g2 = g * g
    return (1.0 - g2) / (4.0 * PI * np.power(np.maximum(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5))


def sample_hg(g: float, rng: np.random.Generator, n: int) -> np.ndarray:
    u = rng.random(n)
    if abs(g) < 1e-4:
        return 1.0 - 2.0 * u
    s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
    return np.clip((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0)


def mc_slab_sun_profile(
    tau_total: float,
    sun_elev_deg: float,
    view_mu: float = 0.0,
    n_bins: int = 12,
    n_rays: int = 16000,
    g: float = 0.85,
    albedo: float = 0.995,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (tau_along_sun_centers, normalized_inscatter_vs_tau) from a plane-parallel slab.

    Uses forward analog random walk starting at optical depths z*tau_total inside [0, tau_total]
    to estimate total multiply-scattered direct-sun radiance escaping toward the sun/zenith.
    """
    rng = np.random.default_rng(seed)
    sin_s = max(math.sin(math.radians(sun_elev_deg)), 0.05)
    cos_s = math.sqrt(max(1.0 - sin_s * sin_s, 0.0))
    sun_dir = np.array([cos_s, sin_s, 0.0], dtype=np.float64)

    # Stratify depth bins along optical thickness toward the sun.
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers_z = 0.5 * (edges[:-1] + edges[1:])
    tau_sun = (1.0 - centers_z) * tau_total / sin_s

    radiance = np.zeros(n_bins, dtype=np.float64)
    per_bin = max(256, n_rays // n_bins)

    # Backward adjoint random walk from scattering depth z toward sun illumination:
    # at each collision, score sun NEE weighted by HG phase and Beer transmittance to top.
    for bi, z0 in enumerate(centers_z):
        z = np.full(per_bin, z0 * tau_total, dtype=np.float64)
        # Initial direction: viewing upward (zenith-side) or tilted
        dy = np.full(per_bin, max(min(view_mu, 0.95), -0.95), dtype=np.float64)
        dx = np.sqrt(np.maximum(1.0 - dy * dy, 0.0))
        dz = np.zeros(per_bin, dtype=np.float64)
        weight = np.ones(per_bin, dtype=np.float64)
        alive = np.ones(per_bin, dtype=bool)
        acc = 0.0

        for bounce in range(24):
            idx = np.where(alive)[0]
            if idx.size == 0:
                break
            # Next-event estimation toward the sun at current scattering depth
            mu_s = dx[idx] * sun_dir[0] + dy[idx] * sun_dir[1] + dz[idx] * sun_dir[2]
            tau_to_top = np.maximum(0.0, tau_total - z[idx]) / sin_s
            nee = weight[idx] * albedo * np.exp(-tau_to_top) * phase_hg(g, mu_s)
            acc += float(np.sum(nee))

            # Sample free flight
            step = -np.log(np.maximum(rng.random(idx.size), 1e-7))
            z_next = z[idx] + dy[idx] * step
            inside = (z_next > 0.0) & (z_next < tau_total)
            z[idx] = z_next
            alive[idx[~inside]] = False

            keep = idx[inside]
            if keep.size == 0:
                break
            weight[keep] *= albedo
            # Russian roulette after bounce 8
            if bounce >= 8:
                survive = rng.random(keep.size) < 0.85
                weight[keep[survive]] /= 0.85
                alive[keep[~survive]] = False
                keep = keep[survive]
                if keep.size == 0:
                    break

            # Rotate direction by HG scattering angle
            cos_t = sample_hg(g, rng, keep.size)
            sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
            phi = 2.0 * PI * rng.random(keep.size)
            cp, sp = np.cos(phi), np.sin(phi)

            ox, oy, oz = dx[keep], dy[keep], dz[keep]
            use_z = np.abs(oy) > 0.9
            ux = np.where(use_z, 0.0, -oz)
            uy = np.where(use_z, oz, 0.0)
            uz = np.where(use_z, -oy, ox)
            ulen = np.maximum(np.sqrt(ux * ux + uy * uy + uz * uz), 1e-8)
            ux /= ulen
            uy /= ulen
            uz /= ulen
            vx = oy * uz - oz * uy
            vy = oz * ux - ox * uz
            vz = ox * uy - oy * ux

            dx[keep] = ox * cos_t + (ux * cp + vx * sp) * sin_t
            dy[keep] = oy * cos_t + (uy * cp + vy * sp) * sin_t
            dz[keep] = oz * cos_t + (uz * cp + vz * sp) * sin_t

        radiance[bi] = acc / float(per_bin)

    return tau_sun, radiance


def model_cloud_rt(
    tau: np.ndarray,
    mu: float,
    ms_a: float,
    ms_b: float,
    ms_c: float,
    diff_amp: float,
    diff_k: float,
    powder_amp: float,
    powder_k: float,
    sigma: float = 0.015,
    albedo: float = 0.995,
    g: float = 0.85,
) -> np.ndarray:
    """Exact replica of cloud_rt.glsl lines 1018-1042."""
    S = np.zeros_like(tau)
    a = 1.0
    b = 1.0
    full = float(phase_hg(g, mu))
    for oc in range(3):
        ph = ISO + (full - ISO) * (ms_c ** oc)
        S += a * np.exp(-tau * b) * ph
        a *= ms_a * albedo
        b *= ms_b
    S += ISO * diff_amp * (1.0 - np.exp(-0.125 * tau)) / (1.0 + diff_k * tau) * (albedo ** 3)
    powder = 1.0 - np.exp(-sigma * powder_k)
    S *= 1.0 + (powder - 1.0) * (powder_amp * (0.5 - 0.5 * mu))
    return S


def fit_params(datasets: list[tuple[str, float, np.ndarray, np.ndarray, float]]) -> tuple[float, ...]:
    """Coordinate search in log-error space across all sun angles & regimes."""
    # Baseline (current cloud_rt.glsl)
    best = (0.50, 0.50, 0.50, 0.50, 0.10, 0.60, 80.0)

    baseline_errs = []
    for _, _, tau, ref, mu in datasets:
        p0 = model_cloud_rt(tau, mu, 0.50, 0.50, 0.50, 0.50, 0.10, 0.60, 80.0)
        baseline_errs.append(math.sqrt(float(np.mean((np.log1p(p0) - np.log1p(ref)) ** 2))))

    def loss(params: tuple[float, ...]) -> float:
        ms_a, ms_b, ms_c, diff_amp, diff_k, powder_amp, powder_k = params
        ratios = []
        for idx, (_, _, tau, ref, mu) in enumerate(datasets):
            pred = model_cloud_rt(tau, mu, ms_a, ms_b, ms_c, diff_amp, diff_k, powder_amp, powder_k)
            e = math.sqrt(float(np.mean((np.log1p(np.maximum(pred, 0.0)) - np.log1p(np.maximum(ref, 0.0))) ** 2)))
            ratios.append(e / max(baseline_errs[idx], 1e-6))
        # Minimize mean relative error plus a penalty on any single angle regressing.
        return float(np.mean(ratios)) + 0.5 * max(0.0, max(ratios) - 0.99)

    best_loss = loss(best)
    bounds = [
        (0.35, 0.85),   # ms_a
        (0.30, 0.80),   # ms_b
        (0.25, 0.75),   # ms_c
        (0.20, 2.20),   # diff_amp
        (0.02, 0.35),   # diff_k
        (0.00, 0.80),   # powder_amp
        (20.0, 140.0),  # powder_k
    ]
    steps = [0.08, 0.08, 0.08, 0.25, 0.04, 0.12, 18.0]

    for _ in range(5):
        for i in range(len(best)):
            lo, hi = bounds[i]
            for delta in (-steps[i], steps[i]):
                cand = list(best)
                cand[i] = min(hi, max(lo, cand[i] + delta))
                cand_t = tuple(cand)
                val = loss(cand_t)
                if val < best_loss:
                    best = cand_t
                    best_loss = val
        steps = [s * 0.55 for s in steps]
    return best


def rmse_rel(pred: np.ndarray, ref: np.ndarray) -> float:
    denom = np.maximum(ref, 1e-3)
    return float(np.sqrt(np.mean(((pred - ref) / denom) ** 2))) * 100.0


def main() -> None:
    regimes = [
        ("fair_weather_cumulus", 8.0),
        ("overcast", 45.0),
    ]
    elevs = [45.0, 10.0, 3.0]
    datasets = []
    for r_idx, (rname, tau_v) in enumerate(regimes):
        for e_idx, elev in enumerate(elevs):
            # View looking slightly upward into cloud flank (mu = -0.35 * cos)
            mu = 0.25 * math.cos(math.radians(elev))
            tau, ref = mc_slab_sun_profile(
                tau_v, elev, view_mu=0.5, n_bins=12, n_rays=14000, seed=100 + r_idx * 10 + e_idx
            )
            datasets.append((rname, elev, tau, ref, mu))

    baseline = (0.50, 0.50, 0.50, 0.50, 0.10, 0.60, 80.0)
    tuned = fit_params(datasets)

    print("Baseline (cloud_rt.glsl):",
          f"A={baseline[0]:.3f} B={baseline[1]:.3f} C={baseline[2]:.3f} "
          f"diffAmp={baseline[3]:.3f} diffK={baseline[4]:.3f} "
          f"powderAmp={baseline[5]:.3f} powderK={baseline[6]:.1f}")
    print("Tuned    (B1 fitted):   ",
          f"A={tuned[0]:.3f} B={tuned[1]:.3f} C={tuned[2]:.3f} "
          f"diffAmp={tuned[3]:.3f} diffK={tuned[4]:.3f} "
          f"powderAmp={tuned[5]:.3f} powderK={tuned[6]:.1f}")
    print()
    print(f"{'Regime':<22} {'Sun°':>5} {'Before logRMSE':>15} {'After logRMSE':>14} {'Delta%':>9}")
    print("-" * 70)
    for rname, elev, tau, ref, mu in datasets:
        p0 = model_cloud_rt(tau, mu, *baseline)
        p1 = model_cloud_rt(tau, mu, *tuned)
        e0 = math.sqrt(float(np.mean((np.log1p(p0) - np.log1p(ref)) ** 2)))
        e1 = math.sqrt(float(np.mean((np.log1p(p1) - np.log1p(ref)) ** 2)))
        delta = (e1 - e0) / max(e0, 1e-6) * 100.0
        print(f"{rname:<22} {elev:>5.1f} {e0:>15.4f} {e1:>14.4f} {delta:>+8.1f}%")


if __name__ == "__main__":
    main()
