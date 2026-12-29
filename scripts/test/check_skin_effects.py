"""D-1 verification suite: muscle-driven skin correctives (<=12 blendshapes/leg).

Checks all D-1 acceptance gates on unseen gallop and kick clips (synthetic
joint-angle grid training, no animation samples), comparing B (SkinEffects + HorseCorrectives volume/edge,
no old bulge) against A (existing HorseCorrectives + old MusclePose bulge).

Usage:
    python -B scripts/test/check_skin_effects.py
    python -B scripts/test/check_skin_effects.py --self-test
"""
import argparse
import json
import pathlib
import sys
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))

import body_cage as bc
import body_viewer as bv
import rig_motion as rm
from horse_correctives import HorseCorrectives
from muscle_pose import MusclePose
import skin_effects as se

# D-1 acceptance thresholds (do not relax)
MAX_SHAPES_PER_LEG = 12
MAX_MEAN_ERR_MM = 2.0
MAX_PEAK_ERR_MM = 8.0
MAX_KICK_PEAK_ERR_MM = 10.0  # D-1L acceptance decision; gallop remains 8 mm
MIN_VOLUME_PCT = 98.8
MIN_GALLOP_REGION_MM = 5.0
MAX_REST_MM = 1e-4
MAX_RUNTIME_S = 60.0
JITTER_EPS_MM = 0.01

EXPECTED_SURFACE_MUSCLES = {
    "gluteus_medius",
    "gluteus_superficialis",
    "tensor_fasciae_latae",
    "biceps_femoris",
    "semitendinosus",
    "vastus_lateralis",
    "gastrocnemius",
    "extensor_digitorum_longus",
}


def evaluate_gates(metrics):
    """Evaluate all D-1 gates on a metrics dict; return list of failure strings."""
    failures = []
    if metrics["shapes_per_leg"] > MAX_SHAPES_PER_LEG:
        failures.append(f"shapes_per_leg={metrics['shapes_per_leg']} > {MAX_SHAPES_PER_LEG}")
    if metrics["rest_approx_mm"] > MAX_REST_MM or metrics["rest_full_mm"] > MAX_REST_MM:
        failures.append(
            f"rest delta non-zero: approx={metrics['rest_approx_mm']:.4f}mm, full={metrics['rest_full_mm']:.4f}mm"
        )
    if set(metrics["surface_muscles"]) != EXPECTED_SURFACE_MUSCLES:
        failures.append(f"surface_muscles mismatch: {sorted(metrics['surface_muscles'])}")
    if not metrics["angle_only_ok"]:
        failures.append("coefficients not purely angle-driven / order-independent")
    if not metrics["muscle_pose_api_ok"]:
        failures.append("MusclePose targets()/coefficients()/apply() compatibility failed")

    for clip in ("gallop", "kick"):
        c = metrics["clips"][clip]
        if c["active_mean_err_mm"] > MAX_MEAN_ERR_MM:
            failures.append(f"{clip} active_mean_err={c['active_mean_err_mm']:.3f}mm > {MAX_MEAN_ERR_MM}mm")
        peak_limit = MAX_KICK_PEAK_ERR_MM if clip == "kick" else MAX_PEAK_ERR_MM
        if c["max_err_mm"] > peak_limit:
            failures.append(f"{clip} max_err={c['max_err_mm']:.3f}mm > {peak_limit}mm")
        if c["vol_min_b_pct"] < MIN_VOLUME_PCT:
            failures.append(f"{clip} vol_min_B={c['vol_min_b_pct']:.2f}% < {MIN_VOLUME_PCT}%")
        if c["pinched_max_b"] > c["pinched_max_a"] or c["pinched_sum_b"] > c["pinched_sum_a"]:
            failures.append(
                f"{clip} pinched B ({c['pinched_max_b']}/{c['pinched_sum_b']}) > A ({c['pinched_max_a']}/{c['pinched_sum_a']})"
            )
        if c["jitter_mean_b_mm"] > c["jitter_mean_a_mm"] + JITTER_EPS_MM:
            failures.append(
                f"{clip} jitter_mean B={c['jitter_mean_b_mm']:.3f}mm > A={c['jitter_mean_a_mm']:.3f}mm"
            )
        if c["jitter_max_b_mm"] > c["jitter_max_a_mm"] + JITTER_EPS_MM:
            failures.append(
                f"{clip} jitter_max B={c['jitter_max_b_mm']:.3f}mm > A={c['jitter_max_a_mm']:.3f}mm"
            )

    gal_reg = metrics["clips"]["gallop"]["region_peaks_mm"]
    for req in ("hip_croup", "caudal_thigh"):
        if gal_reg[req] < MIN_GALLOP_REGION_MM:
            failures.append(f"gallop {req}={gal_reg[req]:.2f}mm < {MIN_GALLOP_REGION_MM}mm")

    if metrics["elapsed_s"] > MAX_RUNTIME_S:
        failures.append(f"runtime={metrics['elapsed_s']:.2f}s > {MAX_RUNTIME_S}s")
    return failures


def run_self_test():
    """Verify evaluate_gates rejects corrupted inputs (synthetic fault injection)."""
    base_clip = dict(
        active_mean_err_mm=0.5,
        all_mean_err_mm=0.05,
        max_err_mm=3.0,
        vol_min_a_pct=99.1,
        vol_min_b_pct=99.1,
        pinched_max_a=60,
        pinched_max_b=58,
        pinched_sum_a=400,
        pinched_sum_b=380,
        jitter_mean_a_mm=4.0,
        jitter_mean_b_mm=4.0,
        jitter_max_a_mm=55.0,
        jitter_max_b_mm=55.0,
        region_peaks_mm=dict(hip_croup=10.0, caudal_thigh=12.0, lateral_thigh=11.0, crus_achilles=9.0),
    )
    good = dict(
        shapes_per_leg=12,
        rest_approx_mm=0.0,
        rest_full_mm=0.0,
        surface_muscles=sorted(EXPECTED_SURFACE_MUSCLES),
        angle_only_ok=True,
        muscle_pose_api_ok=True,
        clips=dict(gallop=dict(base_clip), kick=dict(base_clip)),
        elapsed_s=30.0,
    )
    assert evaluate_gates(good) == [], f"Good fixture failed: {evaluate_gates(good)}"

    # Fault 1: zero/tiny gallop region effect (< 5 mm)
    bad_zero = json.loads(json.dumps(good))
    bad_zero["clips"]["gallop"]["region_peaks_mm"]["hip_croup"] = 0.0
    assert any("hip_croup" in f for f in evaluate_gates(bad_zero)), "Failed to catch zero hip_croup effect"

    # Fault 2: > 12 shapes per leg
    bad_shapes = json.loads(json.dumps(good))
    bad_shapes["shapes_per_leg"] = 13
    assert any("shapes_per_leg" in f for f in evaluate_gates(bad_shapes)), "Failed to catch >12 shapes/leg"

    # Fault 3: clip-specific peak thresholds (kick 10 mm, gallop 8 mm)
    bad_err = json.loads(json.dumps(good))
    bad_err["clips"]["kick"]["max_err_mm"] = 10.5
    assert any("max_err" in f for f in evaluate_gates(bad_err)), "Failed to catch kick max_err > 10mm"
    near = json.loads(json.dumps(good))
    near["clips"]["kick"]["max_err_mm"] = 9.5
    assert evaluate_gates(near) == [], "D-1L kick threshold must accept 9.5mm"
    near["clips"]["gallop"]["max_err_mm"] = 9.5
    assert any("gallop max_err" in f for f in evaluate_gates(near)), "Gallop 8mm gate relaxed"

    # Fault 4: non-zero rest delta
    bad_rest = json.loads(json.dumps(good))
    bad_rest["rest_approx_mm"] = 0.5
    assert any("rest delta" in f for f in evaluate_gates(bad_rest)), "Failed to catch non-zero rest delta"

    # Fault 5: volume < 98.8%
    bad_vol = json.loads(json.dumps(good))
    bad_vol["clips"]["gallop"]["vol_min_b_pct"] = 98.5
    assert any("vol_min_B" in f for f in evaluate_gates(bad_vol)), "Failed to catch volume < 98.8%"

    print("SELF-TEST PASS: all 5 fault-injection checks rejected as expected.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run synthetic fault-injection self-tests")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()

    t0 = time.perf_counter()
    body = json.loads((rm.ASSETS / "bodies/horse.json").read_text(encoding="utf-8"))
    rig = bv.Recorder(json.loads((rm.ASSETS / f"rigs/{body['rig']}.json").read_text(encoding="utf-8")))
    cage = bc.make(rig, body)
    points, weights, quads = cage["points"], cage["weights"], np.array(cage["faces"])
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    rest_areas = bv.areas(points, quads)
    full_vol = bc.volume(points, cage["faces"])
    size = lambda q: np.einsum("ij,ij->i", q[tris[:, 0]], np.cross(q[tris[:, 1]], q[tris[:, 2]])).sum() / 6

    tissue = json.loads((rm.ASSETS / "tissues/horse.json").read_text(encoding="utf-8"))
    old_mp = MusclePose(rig, body, cage, tissue)
    hc = HorseCorrectives(rig, cage, old_mp)
    effects = se.SkinEffects(rig, body, cage)

    print(f"Grid: {effects.grid_pose_count} synthetic poses; rig-limit overflow={effects.grid_limit_overflow_deg:.9f} deg")
    assert effects.grid_limit_overflow_deg < 1e-6, "angle grid exceeds rig limits"
    targets = list(effects.targets())
    active_mask = np.zeros(len(points), dtype=bool)
    for side in ("left", "right"):
        active_mask[effects._side_bindings[side]["skin_ids"]] = True

    # Rest pose check
    rest_m = np.array([np.c_[np.eye(3), np.zeros(3)] for _ in rig.names], dtype=float)
    rest_full_mm = float(np.linalg.norm(effects.full_delta(rest_m), axis=1).max() * 1000.0)
    rest_approx_mm = float(np.linalg.norm(effects.apply(rest_m) - effects.points, axis=1).max() * 1000.0)

    # MusclePose API & angle-only determinism check
    solved = bv.clips(rig, ["gallop", "kick"])
    sample_m = bv.matrices(rig, solved["gallop"]["frames"][10])
    c1 = effects.coefficients(sample_m)
    c2 = effects.coefficients(sample_m.copy())
    recon = effects.points.copy()
    for w_k, tgt in zip(c1, targets):
        recon[tgt["ids"]] += w_k * tgt["dp"]
    api_diff = float(np.linalg.norm(recon - effects.apply(sample_m), axis=1).max())
    muscle_pose_api_ok = (
        len(targets) == len(c1)
        and all({"label", "ids", "dp", "dn"} <= set(t.keys()) for t in targets)
        and api_diff < 1e-5
    )
    angle_only_ok = bool(np.allclose(c1, c2, atol=1e-12))

    # Regions for gallop movement-magnitude audit
    hip_y, hip_z = rig.rest["left_hind.upper"][1], rig.rest["left_hind.upper"][2]
    knee_y = rig.rest["left_hind.lower"][1]
    hock_y = rig.rest["left_hind.wrist"][1]
    regions = {
        "hip_croup": (points[:, 1] >= hip_y - 0.05) & (points[:, 2] < -0.15) & active_mask,
        "caudal_thigh": (points[:, 1] < hip_y) & (points[:, 1] >= knee_y - 0.05) & (points[:, 2] < hip_z - 0.05) & active_mask,
        "lateral_thigh": (points[:, 1] < hip_y) & (points[:, 1] >= knee_y) & (points[:, 2] >= hip_z - 0.05) & active_mask,
        "crus_achilles": (points[:, 1] < knee_y) & (points[:, 1] >= hock_y - 0.05) & active_mask,
    }

    clip_metrics = {}
    for clip_name in ("gallop", "kick"):
        frames = [bv.matrices(rig, f) for f in solved[clip_name]["frames"]]
        for side in ("left", "right"):
            values = np.array([se._leg_angles_deg(rig, m, side) for m in frames])
            lo, hi = effects.grid_feature_bounds[side]
            below = np.maximum(0, lo-values.min(axis=0))
            above = np.maximum(0, values.max(axis=0)-hi)
            print(f"  [{clip_name}/{side}] angle-domain overflow low/high (hip/stifle/hock deg): "
                  f"{below.round(2).tolist()} / {above.round(2).tolist()}")
        errs_all, errs_act = [], []
        max_err = 0.0
        reg_max = {k: 0.0 for k in regions}
        poses_a, poses_b = [], []
        vol_a, vol_b = [], []
        pinch_a, pinch_b = [], []

        for fi, m in enumerate(frames):
            d_app = effects.apply(m) - effects.points
            mag_app = np.linalg.norm(d_app, axis=1)
            for rname, rmask in regions.items():
                if rmask.any():
                    reg_max[rname] = max(reg_max[rname], float(mag_app[rmask].max()))
            if fi % 3 == 0:
                d_full = effects.full_delta(m)
                diff = np.linalg.norm(d_app - d_full, axis=1)
                errs_all.append(diff)
                errs_act.append(diff[active_mask])
                max_err = max(max_err, float(diff.max()))

            _, base_p, delta_hc, bulge_old = hc.solve(m)
            qa = base_p.copy()
            qa[hc.ids] += delta_hc + bulge_old
            poses_a.append(qa)

            qb = bv.skin(effects.apply(m), weights, m)
            qb[hc.ids] += delta_hc
            poses_b.append(qb)

            vol_a.append(size(qa) / full_vol)
            vol_b.append(size(qb) / full_vol)
            ra = bv.areas(qa, quads) / np.maximum(rest_areas, 1e-9)
            rb = bv.areas(qb, quads) / np.maximum(rest_areas, 1e-9)
            pinch_a.append(int((ra[rest_areas > 1e-7] < 0.3).sum()))
            pinch_b.append(int((rb[rest_areas > 1e-7] < 0.3).sum()))

        pa, pb = np.stack(poses_a), np.stack(poses_b)
        ja = np.linalg.norm(pa[2:] - 2 * pa[1:-1] + pa[:-2], axis=2) * 1000.0
        jb = np.linalg.norm(pb[2:] - 2 * pb[1:-1] + pb[:-2], axis=2) * 1000.0
        clip_metrics[clip_name] = dict(
            all_mean_err_mm=float(np.concatenate(errs_all).mean() * 1000.0),
            active_mean_err_mm=float(np.concatenate(errs_act).mean() * 1000.0),
            max_err_mm=float(max_err * 1000.0),
            vol_min_a_pct=float(min(vol_a) * 100.0),
            vol_min_b_pct=float(min(vol_b) * 100.0),
            pinched_max_a=int(max(pinch_a)),
            pinched_max_b=int(max(pinch_b)),
            pinched_sum_a=int(sum(pinch_a)),
            pinched_sum_b=int(sum(pinch_b)),
            jitter_mean_a_mm=float(ja.mean()),
            jitter_mean_b_mm=float(jb.mean()),
            jitter_max_a_mm=float(ja.max()),
            jitter_max_b_mm=float(jb.max()),
            region_peaks_mm={k: round(v * 1000.0, 2) for k, v in reg_max.items()},
        )

    elapsed_s = time.perf_counter() - t0
    metrics = dict(
        shapes_per_leg=len(targets) // 2,
        total_shapes=len(targets),
        rest_approx_mm=rest_approx_mm,
        rest_full_mm=rest_full_mm,
        surface_muscles=[m["id"] for m in effects._surface_bound],
        angle_only_ok=angle_only_ok,
        muscle_pose_api_ok=muscle_pose_api_ok,
        clips=clip_metrics,
        elapsed_s=round(elapsed_s, 2),
    )

    failures = evaluate_gates(metrics)
    print(f"D-1 SkinEffects Check ({elapsed_s:.2f}s, {metrics['shapes_per_leg']}/leg, {metrics['total_shapes']} total)")
    print(f"  rest: full={rest_full_mm:.4f}mm, approx={rest_approx_mm:.4f}mm | api_ok={muscle_pose_api_ok} | angle_only={angle_only_ok}")
    for clip_name in ("gallop", "kick"):
        c = clip_metrics[clip_name]
        print(
            f"  [{clip_name}] err active_mean={c['active_mean_err_mm']:.3f}mm (all={c['all_mean_err_mm']:.3f}mm) "
            f"max={c['max_err_mm']:.3f}mm | vol B={c['vol_min_b_pct']:.2f}% (A={c['vol_min_a_pct']:.2f}%) | "
            f"pinch B={c['pinched_max_b']}/{c['pinched_sum_b']} (A={c['pinched_max_a']}/{c['pinched_sum_a']}) | "
            f"jitter B={c['jitter_mean_b_mm']:.3f}/{c['jitter_max_b_mm']:.2f} (A={c['jitter_mean_a_mm']:.3f}/{c['jitter_max_a_mm']:.2f})"
        )
        print("    regions (mm): " + ", ".join(f"{k}={v:.2f}" for k, v in c["region_peaks_mm"].items()))

    if failures:
        print("FAIL:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PASS: all D-1 gates satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
