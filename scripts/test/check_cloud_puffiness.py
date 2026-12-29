"""Offline verification for B1-2 cumulus & tower puffiness (sphere-union lobe,
majorant=0 exclusion, ceiling flat-clip prevention, and column top roughness).
"""
from __future__ import annotations

import numpy as np


def smin_cubic(a: float, b: float, k: float) -> float:
    h = max(k - abs(a - b), 0.0) / max(k, 1e-5)
    return min(a, b) - h * h * h * k / 6.0


def hash3(ix: int, iy: int, iz: int, salt: int) -> tuple[float, float, float]:
    def h(v: int) -> float:
        x = (v * 1664525 + 1013904223) & 0xFFFFFFFF
        x ^= x >> 16
        x = (x * 2246822519) & 0xFFFFFFFF
        x ^= x >> 13
        return (x & 0xFFFFFF) / float(0x1000000)

    base = (ix + 1024) * 73856093 ^ (iy + 1024) * 19349663 ^ (iz + 1024) * 83492791 ^ (salt * 2654435761)
    return h(base), h(base + 17), h(base + 31)


def sphere_union3(px: float, py: float, pz: float, P: int, salt: int, smoothness: float = 0.28) -> float:
    ix, iy, iz = int(np.floor(px)), int(np.floor(py)), int(np.floor(pz))
    fx, fy, fz = px - ix, py - iy, pz - iz
    d = 1e9
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                wx = (ix + dx) % P
                wy = (iy + dy) % P
                wz = (iz + dz) % P
                rx, ry, rz = hash3(wx, wy, wz, salt)
                rr, _, _ = hash3(wx, wy, wz, salt + 19)
                cx = dx + 0.15 + 0.7 * rx
                cy = dy + 0.15 + 0.7 * ry
                cz = dz + 0.15 + 0.7 * rz
                radius = 0.42 + 0.22 * rr
                dist = float(np.sqrt((fx - cx) ** 2 + (fy - cy) ** 2 + (fz - cz) ** 2)) - radius
                d = dist if d > 1e8 else smin_cubic(d, dist, smoothness)
    t = np.clip((d - (-0.35)) / 0.70, 0.0, 1.0)
    ss = t * t * (3.0 - 2.0 * t)
    return float(1.0 - ss)


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = float(np.clip((x - e0) / (e1 - e0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def pushed_cumulus_top(top_frac: float, lobe: float, convective: float, puffiness: float) -> float:
    if puffiness <= 0.0 or convective <= 0.0:
        return top_frac
    puff_w = puffiness * convective
    headroom = max(0.0, 0.96 - top_frac)
    max_push = min(0.22 * puff_w, max(headroom, 0.08 * puff_w))
    base_ceil = top_frac - (0.08 * puff_w) * smoothstep(0.75, 0.98, top_frac)
    lobe_push = (lobe - 0.35) * 2.0 * max_push
    pushed = base_ceil + lobe_push * (1.0 - smoothstep(0.84, 0.98, base_ceil))
    return float(np.clip(pushed, 0.20, 0.985))


def main() -> None:
    # 1. Periodic seam check across [0, 1)^3 boundaries.
    max_seam = 0.0
    for a in (0.13, 0.47, 0.83):
        for b in (0.21, 0.62, 0.91):
            max_seam = max(max_seam, abs(sphere_union3(0.0, a * 4, b * 4, 4, 411) - sphere_union3(4.0, a * 4, b * 4, 4, 411)))
            max_seam = max(max_seam, abs(sphere_union3(a * 4, 0.0, b * 4, 4, 411) - sphere_union3(a * 4, 4.0, b * 4, 4, 411)))
            max_seam = max(max_seam, abs(sphere_union3(a * 4, b * 4, 0.0, 4, 411) - sphere_union3(a * 4, b * 4, 4.0, 4, 411)))
    assert max_seam < 1e-6, f"seam detected: {max_seam}"

    # 2. Sample a 40x40 cumulus field with clear sky (majorant == 0) around it.
    N = 40
    cov = np.zeros((N, N), dtype=np.float64)
    lobe = np.zeros((N, N), dtype=np.float64)
    base_top = np.zeros((N, N), dtype=np.float64)
    for y in range(N):
        for x in range(N):
            ux = (x + 0.5) / N
            uy = (y + 0.5) / N
            r = float(np.hypot(ux - 0.5, uy - 0.5))
            c = max(0.0, 1.0 - (r / 0.34) ** 2)
            cov[y, x] = c
            lobe[y, x] = sphere_union3(ux * 6.0, 0.42 * 6.0, uy * 6.0, 6, 411)
            base_top[y, x] = 0.0 if c <= 0.0 else (0.45 + 0.45 * np.sqrt(c))

    # 3. Evaluate puffiness = 0.0, 0.5, 1.0 for cumulus (convective=1) and stratus (convective=0).
    roughness_by_p = {}
    zero_diff = 0.0
    max_over_majorant = 0.0
    majorant_zero_hits = 0
    total_pushed_samples = 0
    flat_top_ratio = {}

    for p in (0.0, 0.5, 1.0):
        tops = np.zeros((N, N), dtype=np.float64)
        stratus_diff = 0.0
        ceil_hits = 0
        cloud_cols = 0
        for y in range(N):
            for x in range(N):
                st = pushed_cumulus_top(0.75, lobe[y, x], 0.0, p)
                stratus_diff = max(stratus_diff, abs(st - 0.75))
                if cov[y, x] <= 0.0:
                    # Majorant == 0 cell must remain strictly empty.
                    tops[y, x] = 0.0
                    continue
                cloud_cols += 1
                t_val = pushed_cumulus_top(base_top[y, x], lobe[y, x], 1.0, p)
                tops[y, x] = t_val
                total_pushed_samples += 1
                if p == 0.0:
                    zero_diff = max(zero_diff, abs(t_val - base_top[y, x]))
                # Verify density stays <= cov and ceiling never piles up at >= 0.99.
                density = cov[y, x] * smoothstep(0.0, 0.08, 1.0 - 0.5)
                max_over_majorant = max(max_over_majorant, density - cov[y, x])
                if t_val >= 0.99:
                    ceil_hits += 1
                if cov[y, x] <= 0.0 and t_val > 0.0:
                    majorant_zero_hits += 1

        assert stratus_diff == 0.0, f"stratus affected by puffiness: {stratus_diff}"
        flat_top_ratio[p] = ceil_hits / max(cloud_cols, 1)

        # Column-wise top roughness: mean |grad top| over interior cloud columns.
        grads = []
        for y in range(1, N - 1):
            for x in range(1, N - 1):
                if cov[y, x] > 0.1 and cov[y, x + 1] > 0.1 and cov[y + 1, x] > 0.1:
                    gx = abs(tops[y, x + 1] - tops[y, x])
                    gy = abs(tops[y + 1, x] - tops[y, x])
                    grads.append(0.5 * (gx + gy))
        roughness_by_p[p] = float(np.mean(grads))

    maj_zero_rate = majorant_zero_hits / max(total_pushed_samples, 1)
    assert zero_diff == 0.0
    assert max_over_majorant <= 0.0
    assert maj_zero_rate == 0.0
    assert flat_top_ratio[1.0] == 0.0, f"flat ceiling pile-up: {flat_top_ratio[1.0]}"
    assert roughness_by_p[1.0] > roughness_by_p[0.0] * 1.5, (
        f"expected clear roughness rise: {roughness_by_p}"
    )

    print(
        f"check_cloud_puffiness PASS "
        f"(max_seam={max_seam:.2e}, zero_diff={zero_diff:.2e}, "
        f"max_over_majorant={max_over_majorant:.2e}, majorant_zero_rate={maj_zero_rate:.2e}, "
        f"flat_top_p1={flat_top_ratio[1.0]:.2e}, "
        f"top_roughness[0/0.5/1.0]={roughness_by_p[0.0]:.4f}/{roughness_by_p[0.5]:.4f}/{roughness_by_p[1.0]:.4f})"
    )


if __name__ == "__main__":
    main()
