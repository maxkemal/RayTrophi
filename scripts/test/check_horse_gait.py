"""Offline checks for H-1 equine hindlimb gait angles and non-ungulate invariance.

Verifies (<= 20 s):
- Horse hip flexion: walk <= 50 deg, trot <= 50 deg, gallop <= 60 deg
- Horse hip ROM: walk <= 45 deg, trot <= 55 deg, gallop <= 90 deg (sprint reported)
- Stifle-hock correlation >= 0.7 in walk, trot, gallop (reciprocal apparatus)
- Stance foot deviation from target <= 1.0 mm; swing hoof never below ground (>= 0 mm)
- Max per-frame hip step <= pre-H-1 baseline (walk 12.07, trot 8.73, gallop 9.39 deg)
- Red deer (shared ungulate.json) measured and reported
- Dog and wolf poses bit-for-bit identical to pre-H-1 baseline hashes
- --self-test proves checks FAIL on corrupted inputs (legacy lean=22, underground hoof, drift)
"""
import argparse
import copy
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))

import body_viewer as bv  # noqa: E402
import rig_motion as rm  # noqa: E402

HIP_FLEX_LIMITS = {"walk": 50.0, "trot": 50.0, "gallop": 60.0}
HIP_ROM_LIMITS = {"walk": 45.0, "trot": 55.0, "gallop": 90.0}
BASELINE_HIP_STEPS = {"walk": 12.07, "trot": 8.73, "gallop": 9.39}
MIN_STIFLE_HOCK_CORR = 0.70
MAX_GROUND_ERR_MM = 1.0
BASELINE_HASHES = {
    "dog": "895734f239e970ae",
    "wolf": "a2626ca1a9804852",
}


def measure_gait(rig, gait, n_frames=48):
    """Measure hindlimb hip flexion/ROM/step, stifle-hock correlation, ground error, air clearance."""
    rig.log = {}
    poses = rm.measure(rig, gait, n_frames)[0]
    hip_angs, stifle_angs, hock_angs = [], [], []
    min_air_y_mm = 1e9
    max_ground_err_mm = 0.0

    for fi, pos in enumerate(poses):
        _, world = rig.log[id(pos)]
        t = fi / float(n_frames)
        r_hip = world["pelvis"].T @ world["left_hind.upper"]
        hip_deg = float(np.degrees(np.arctan2(r_hip[2, 1], r_hip[1, 1])))
        hip_angs.append(hip_deg)

        p_hip = pos["left_hind.upper"]
        p_knee = pos["left_hind.lower"]
        p_hock = pos["left_hind.wrist"]
        p_toe = pos["left_hind.toe"]
        p_tip = pos["left_hind.tip"]

        u1, u2 = p_hip - p_knee, p_hock - p_knee
        stifle_angs.append(float(np.degrees(np.arccos(
            np.clip(np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2)), -1.0, 1.0)
        ))))
        v1, v2 = p_knee - p_hock, p_toe - p_hock
        hock_angs.append(float(np.degrees(np.arccos(
            np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
        ))))

        phase = (t - gait["touchdown"]["left_hind"]) % 1.0
        target_off, _, _ = rm.paw(gait, "hind", phase)
        if phase < gait["duty"]:
            err = float(np.linalg.norm(p_tip - (rig.rest["left_hind.tip"] + target_off))) * 1000.0
            max_ground_err_mm = max(max_ground_err_mm, err)
        else:
            min_air_y_mm = min(min_air_y_mm, float(p_tip[1]) * 1000.0)

    hip = np.asarray(hip_angs, dtype=float)
    step = float(np.abs(np.diff(np.r_[hip, hip[0]])).max())
    corr = float(np.corrcoef(stifle_angs, hock_angs)[0, 1])
    return dict(
        hip_min=float(hip.min()),
        hip_max=float(hip.max()),
        hip_flex=float(-hip.min()),
        hip_rom=float(np.ptp(hip)),
        hip_step=step,
        stifle_hock_corr=corr,
        ground_err_mm=max_ground_err_mm,
        min_air_y_mm=min_air_y_mm,
    )


def _species_pose_hash(species):
    spec = json.loads((rm.ASSETS / f"rigs/{species}.json").read_text(encoding="utf-8"))
    rig = rm.Rig(spec)
    h = hashlib.sha256()
    for gname in ("walk", "trot", "gallop"):
        poses = rm.measure(rig, rig.motions["gaits"][gname], 48)[0]
        for pos in poses:
            for k in sorted(pos.keys()):
                h.update(np.round(pos[k], 9).tobytes())
    return h.hexdigest()[:16]


def _check_horse_metrics(gname, m):
    errs = []
    if gname in HIP_FLEX_LIMITS and m["hip_flex"] > HIP_FLEX_LIMITS[gname]:
        errs.append(f"horse {gname}: hip flexion {m['hip_flex']:.1f}deg > {HIP_FLEX_LIMITS[gname]}deg")
    if gname in HIP_ROM_LIMITS and m["hip_rom"] > HIP_ROM_LIMITS[gname]:
        errs.append(f"horse {gname}: hip ROM {m['hip_rom']:.1f}deg > {HIP_ROM_LIMITS[gname]}deg")
    if gname in HIP_FLEX_LIMITS and m["stifle_hock_corr"] < MIN_STIFLE_HOCK_CORR:
        errs.append(f"horse {gname}: stifle-hock corr {m['stifle_hock_corr']:.2f} < {MIN_STIFLE_HOCK_CORR}")
    if gname in BASELINE_HIP_STEPS and m["hip_step"] > BASELINE_HIP_STEPS[gname] + 1e-6:
        errs.append(f"horse {gname}: hip step {m['hip_step']:.2f}deg > baseline {BASELINE_HIP_STEPS[gname]}deg")
    if m["ground_err_mm"] > MAX_GROUND_ERR_MM:
        errs.append(f"horse {gname}: ground target err {m['ground_err_mm']:.3f}mm > {MAX_GROUND_ERR_MM}mm")
    if m["min_air_y_mm"] < 0.0:
        errs.append(f"horse {gname}: swing hoof underground {m['min_air_y_mm']:.2f}mm < 0")
    return errs


def _run_self_test():
    spec = json.loads((rm.ASSETS / "rigs/horse.json").read_text(encoding="utf-8"))
    rig = bv.Recorder(spec)
    failures = []

    # 1. Legacy hind_swing_lean=22, hind_reach_lean=-24 must FAIL walk ROM & correlation
    bad_walk = copy.deepcopy(rig.motions["gaits"]["walk"])
    bad_walk["hind_swing_lean"] = 22.0
    bad_walk["hind_reach_lean"] = -24.0
    bad_walk["lift"] /= 0.6
    m_legacy = measure_gait(rig, bad_walk)
    errs_legacy = _check_horse_metrics("walk", m_legacy)
    if not errs_legacy:
        failures.append("self-test legacy_lean failed to catch old walk ROM/correlation")
    print(f"SELFTEST legacy_lean: caught {len(errs_legacy)} errors (rom={m_legacy['hip_rom']:.1f}deg, corr={m_legacy['stifle_hock_corr']:.2f})")

    # 2. Underground swing hoof must FAIL
    bad_air = copy.deepcopy(m_legacy)
    bad_air["min_air_y_mm"] = -5.0
    if not any("underground" in e for e in _check_horse_metrics("walk", bad_air)):
        failures.append("self-test underground_hoof failed")
    print("SELFTEST underground_hoof: caught -5.0mm < 0")

    # 3. Ground error > 1 mm must FAIL
    bad_gnd = copy.deepcopy(m_legacy)
    bad_gnd["ground_err_mm"] = 3.5
    if not any("ground target err" in e for e in _check_horse_metrics("walk", bad_gnd)):
        failures.append("self-test ground_err failed")
    print("SELFTEST ground_err: caught 3.5mm > 1.0mm")

    if failures:
        for f in failures:
            print(f"FAIL {f}")
        raise SystemExit(1)
    print("PASS self-test: all 3 gait corruption checks caught")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify checks fail on bad inputs")
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
        return

    errors = []
    # 1. Horse gaits
    horse_spec = json.loads((rm.ASSETS / "rigs/horse.json").read_text(encoding="utf-8"))
    horse_rig = bv.Recorder(horse_spec)
    horse_summary = {}
    for gname in ("walk", "trot", "gallop", "sprint"):
        m = measure_gait(horse_rig, horse_rig.motions["gaits"][gname])
        horse_summary[gname] = m
        print(
            f"INFO horse {gname:6s}: hip=[{m['hip_min']:.1f}..{m['hip_max']:.1f}] "
            f"flex={m['hip_flex']:.1f}deg rom={m['hip_rom']:.1f}deg step={m['hip_step']:.2f}deg "
            f"corr={m['stifle_hock_corr']:.2f} gnd={m['ground_err_mm']:.3f}mm air_y={m['min_air_y_mm']:.1f}mm"
        )
        if gname in ("walk", "trot", "gallop"):
            errors.extend(_check_horse_metrics(gname, m))

    # 2. Red deer (shares ungulate.json)
    deer_spec = json.loads((rm.ASSETS / "rigs/red_deer.json").read_text(encoding="utf-8"))
    deer_rig = bv.Recorder(deer_spec)
    for gname in ("walk", "trot", "gallop", "sprint"):
        m = measure_gait(deer_rig, deer_rig.motions["gaits"][gname])
        print(
            f"INFO deer  {gname:6s}: hip=[{m['hip_min']:.1f}..{m['hip_max']:.1f}] "
            f"flex={m['hip_flex']:.1f}deg rom={m['hip_rom']:.1f}deg step={m['hip_step']:.2f}deg "
            f"corr={m['stifle_hock_corr']:.2f} gnd={m['ground_err_mm']:.3f}mm air_y={m['min_air_y_mm']:.1f}mm"
        )
        if m["ground_err_mm"] > MAX_GROUND_ERR_MM:
            errors.append(f"deer {gname}: ground target err {m['ground_err_mm']:.3f}mm > {MAX_GROUND_ERR_MM}mm")
        if m["min_air_y_mm"] < 0.0:
            errors.append(f"deer {gname}: swing hoof underground {m['min_air_y_mm']:.2f}mm < 0")

    # 3. Non-ungulate invariance (dog and wolf bit-for-bit identical)
    for sp, expected in BASELINE_HASHES.items():
        got = _species_pose_hash(sp)
        print(f"INFO invariance {sp}: {got} (expected {expected})")
        if got != expected:
            errors.append(f"{sp}: poses changed ({got} != {expected})")

    if errors:
        for e in errors:
            print(f"FAIL {e}")
        raise SystemExit(1)

    w, t, g, s = (horse_summary[k] for k in ("walk", "trot", "gallop", "sprint"))
    print(
        f"PASS horse gait H-1: walk=({w['hip_flex']:.1f}/{w['hip_rom']:.1f}deg,corr={w['stifle_hock_corr']:.2f}) "
        f"trot=({t['hip_flex']:.1f}/{t['hip_rom']:.1f}deg,corr={t['stifle_hock_corr']:.2f}) "
        f"gallop=({g['hip_flex']:.1f}/{g['hip_rom']:.1f}deg,corr={g['stifle_hock_corr']:.2f}) "
        f"sprint=({s['hip_flex']:.1f}/{s['hip_rom']:.1f}deg,corr={s['stifle_hock_corr']:.2f}) "
        f"dog/wolf=bit-exact"
    )


if __name__ == "__main__":
    main()
