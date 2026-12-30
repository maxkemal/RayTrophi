"""Offline, species-aware quadruped motion audit (Q-1). No Studio or C++ build."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSET_REL = Path("RayTrophiStudio/assets/characters")
SOLVER_REL = Path("scripts/character/rig_motion.py")
ACTION_REL = Path("scripts/character/rig_actions.py")
LEGS = ("left_hind", "left_front", "right_hind", "right_front")
PARTS = ("upper", "lower", "wrist", "toe", "tip")
MM_TOL = 1.0  # Existing H-1 stance/ground tolerance; not anatomical ROM.
# A stored rotation taking >= half a turn per sample is ambiguous/discontinuous.
# Smaller rotation/acceleration peaks are ranked, not assigned invented limits.
TURN_TOL = 180.0 - 1e-6


def module_at(root):
    spec = importlib.util.spec_from_file_location("q1_motion", root / SOLVER_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot_head(root, destination):
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "--",
         str(SOLVER_REL.as_posix()), str(ACTION_REL.as_posix()), str((ASSET_REL / "rigs").as_posix()),
         str((ASSET_REL / "motions").as_posix())], cwd=root, text=True).splitlines()
    for name in paths:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=root))
    if not (destination / SOLVER_REL).is_file():
        raise RuntimeError("HEAD solver missing")


def circular_diff(a):
    return (np.roll(a, -1, axis=0) - a + 180.0) % 360.0 - 180.0


def angle3(a, b, c):
    u, v = a - b, c - b
    den = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.degrees(np.arccos(np.clip(np.sum(u*v, axis=-1)/den, -1, 1)))


def planar(a, b, c):
    u, v = a - b, c - b
    return np.degrees(np.arctan2(u[:, 2], u[:, 1]) -
                      np.arctan2(v[:, 2], v[:, 1])) % 360


def correlation(a, b):
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def phase_shift(a, frames):
    i = np.arange(len(a)) + frames
    lo = np.floor(i).astype(int)
    frac = i - lo
    shape = (len(a),) + (1,) * (a.ndim - 1)
    return a[lo % len(a)] * (1-frac.reshape(shape)) + a[(lo+1) % len(a)] * frac.reshape(shape)


def measure_leg(points, local, stance, target, rest, hip_height, step_m, dt, limits, leg, swing_profile=None):
    """All arrays in metres/radians-free matrices; metric records retain peak frames."""
    n = len(points)
    metrics = {}

    def peak(name, values, unit, normalize=None, gate=None, rank=None):
        values = np.asarray(values, dtype=float)
        mask = np.isfinite(values)
        if not mask.any():
            metrics[name] = {"value": None, "frame": None, "unit": unit,
                             "status": "N/A", "score": 0.0}
            return
        idx = int(np.argmax(np.where(mask, values, -np.inf)))
        value = float(values[idx])
        norm = None if normalize is None else value / normalize
        fail = gate is not None and value > gate
        metrics[name] = {"value": value, "frame": idx, "unit": unit,
                         "status": "FAIL" if fail else "REPORT",
                         "normalized": norm, "score": float(rank(value) if rank else
                         (norm if norm is not None else value))}
        if gate is not None:
            metrics[name]["threshold"] = gate

    if not np.isfinite(points).all() or not np.isfinite(local).all():
        invalid = (~np.isfinite(points)).any(axis=(1, 2)) | (~np.isfinite(local)).any(axis=(1, 2, 3))
        peak("nonfinite_pose", invalid.astype(float), "flag", gate=0,
             rank=lambda x: x * 1e9)
        return metrics

    # Consecutive planted samples in a travelling root frame (including last->first).
    foot = points[:, 4]
    delta = np.roll(foot, -1, axis=0) - foot + [0, 0, step_m]
    planted = stance & np.roll(stance, -1)
    peak("stance_slip", np.where(planted, np.linalg.norm(delta, axis=1)*1000, np.nan),
         "mm/frame", hip_height*1000, MM_TOL, lambda x: x/MM_TOL)
    peak("stance_target_error", np.where(stance, np.linalg.norm(foot-target, axis=1)*1000, np.nan),
         "mm", hip_height*1000, MM_TOL, lambda x: x/MM_TOL)
    sole_y = np.minimum(foot[:, 1], points[:, 3, 1] - (rest[3, 1]-rest[4, 1]))
    peak("ground_penetration", np.maximum(0, -sole_y)*1000,
         "mm", hip_height*1000, MM_TOL, lambda x: x/MM_TOL)
    peak("swing_penetration", np.where(~stance, np.maximum(0, -sole_y)*1000, np.nan),
         "mm", hip_height*1000, MM_TOL, lambda x: x/MM_TOL)
    acceler = (np.roll(points, -1, axis=0) - 2*points + np.roll(points, 1, axis=0))
    peak("position_acceleration", np.linalg.norm(acceler, axis=-1).max(axis=1)/(dt*dt),
         "m/s^2", hip_height, rank=lambda x: x/9.81)
    # Relative joint rotation from successive local matrices; geodesic in SO(3).
    rel = np.swapaxes(local, -2, -1) @ np.roll(local, -1, axis=0)
    rot = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1)-1)/2, -1, 1)))
    peak("rotation_step", rot.max(axis=1), "deg/frame", gate=TURN_TOL, rank=lambda x: x/180)
    # SO(3) angular-velocity vector from log map, compared in each joint's parent frame.
    rel_parent = np.roll(local, -1, axis=0) @ np.swapaxes(local, -2, -1)
    skew = np.stack((rel_parent[..., 2, 1]-rel_parent[..., 1, 2],
                     rel_parent[..., 0, 2]-rel_parent[..., 2, 0],
                     rel_parent[..., 1, 0]-rel_parent[..., 0, 1]), axis=-1)
    norm = np.linalg.norm(skew, axis=-1)
    axis = np.divide(skew, norm[..., None], out=np.zeros_like(skew),
                     where=norm[..., None] > 1e-10)
    vel = axis*rot[..., None]/dt
    a = np.linalg.norm(vel-np.roll(vel, 1, axis=0), axis=-1)/dt
    peak("angular_acceleration", a.max(axis=1), "deg/s^2", rank=lambda x: x*dt*dt/180)

    # Match H-1's signed local hip pitch and the canonical rig's planar limits.
    hip = np.degrees(np.arctan2(local[:, 0, 2, 1], local[:, 0, 1, 1]))
    hip = np.degrees(np.unwrap(np.radians(hip)))
    knee = angle3(points[:, 0], points[:, 1], points[:, 2])
    hock = angle3(points[:, 1], points[:, 2], points[:, 3])
    if "hind" in leg:
        angles = {"hind.hip_pitch": hip,
                  "hind.stifle": planar(points[:, 0], points[:, 1], points[:, 2]),
                  "hind.hock": 360-planar(points[:, 1], points[:, 2], points[:, 3])}
        corr = correlation(knee, hock)
        metrics["stifle_hock_corr"] = {"value": corr, "frame": None, "unit": "r",
                "status": "REPORT" if corr is not None else "N/A",
                "score": 0 if corr is None else (1-corr)/2}
    else:
        # Shoulder's scapula endpoint is appended by the caller.
        angles = {"front.shoulder": planar(points[:, 5], points[:, 0], points[:, 1]),
                  "front.elbow": 360-planar(points[:, 0], points[:, 1], points[:, 2]),
                  "front.wrist": planar(points[:, 1], points[:, 2], points[:, 3])}
    if swing_profile is not None and "front" in leg:
        # Signed rest-relative flexion. The carpus uses the actual posed
        # segments, and the digit's local pitch is palmar-positive by the
        # rig convention. Do not gate planted samples or untargeted gaits.
        r = rest[None, :, :]
        r_elbow = float(360-planar(r[:,0], r[:,1], r[:,2])[0])
        r_wrist = float(planar(r[:,1], r[:,2], r[:,3])[0])
        elbow = (r_elbow-angles["front.elbow"]+180) % 360-180
        wrist = (r_wrist-angles["front.wrist"]+180) % 360-180
        digit = np.degrees(np.arctan2(local[:,3,2,1], local[:,3,1,1]))
        peak("front.elbow_swing_flex", np.where(~stance, np.maximum(0,elbow), np.nan), "deg")
        peak("front.toe_swing_curl", np.where(~stance, np.maximum(0,digit), np.nan), "deg")
        peak("front.toe_reverse", np.where(~stance, np.maximum(0,-digit), np.nan),
             "deg", gate=10.0)
        peak("front.wrist_swing_flex", np.where(~stance, np.maximum(0,wrist), np.nan),
             "deg", gate=float(swing_profile["wrist_source_deg"])+15.0)
    for name, series in angles.items():
        unwrapped = np.degrees(np.unwrap(np.radians(series)))
        lo, hi = float(unwrapped.min()), float(unwrapped.max())
        peak(name+"_rom", np.abs(unwrapped-lo), "deg", rank=lambda x: x/180)
        metrics[name+"_rom"].update(min=lo, max=hi)
        peak(name+"_step", np.abs(circular_diff(series)), "deg/frame",
             gate=TURN_TOL, rank=lambda x: x/180)
        if name in limits:
            lo_limit, hi_limit = limits[name]
            miss = np.maximum(lo_limit-series, series-hi_limit)
            peak(name+"_outside", np.maximum(0, miss), "deg", rank=lambda x: x/180)
            peak(name+"_limit_proximity", -np.minimum(series-lo_limit, hi_limit-series),
                 "negative margin deg", rank=lambda x: max(0, x)/180)
    return metrics


def symmetry(left, right, phase_frames, hip):
    # Reflect the opposite limb and phase-align it, relative to its own hip/shoulder.
    a = left[:, 1:5] - left[:, :1]
    b = (right[:, 1:5] - right[:, :1]) * [-1, 1, 1]
    err = np.linalg.norm(a-phase_shift(b, phase_frames), axis=-1).max(axis=1)*1000
    i = int(np.argmax(err))
    return {"value": float(err[i]), "frame": i, "unit": "mm",
            "normalized": float(err[i]/(hip*1000)), "status": "REPORT",
            "score": float(err[i]/(hip*1000))}


def action_module_at(root, motion, fps):
    # rig_actions imports rig_motion by name; bind to the same snapshot as gaits.
    sys.modules["rig_motion"] = motion
    spec = importlib.util.spec_from_file_location("q1_actions", root / ACTION_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.FPS = fps
    return module


def action_peak(values, unit, *, offset=0, scale=None, gate=None, score_scale=None):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    if not valid.any():
        return {"value": None, "frame": None, "unit": unit, "status": "N/A", "score": 0.0}
    j = int(np.argmax(np.where(valid, x, -np.inf)))
    v = float(x[j])
    return {"value": v, "frame": j+offset, "unit": unit,
            "normalized": v/scale if scale else None,
            "status": "FAIL" if gate is not None and v > gate else "REPORT",
            "score": max(0.0, v/(score_scale or gate or scale or 1.0)),
            **({"threshold": gate} if gate is not None else {})}


def sphere_penetration(points, world, names, spheres, hip):
    # Full transformed spheres, not a toe surrogate; record the offending joint.
    if not spheres:
        return action_peak([], "mm")
    ix = [names.index(j) for j, _, _ in spheres]
    offsets = np.array([o for _, o, _ in spheres])
    radii = np.array([r for _, _, r in spheres])
    centers = points[:, ix] + np.einsum("fsij,sj->fsi", world[:, ix], offsets)
    penetration = np.maximum(0, radii-centers[..., 1])*1000
    record = action_peak(penetration.max(axis=1), "mm", scale=hip*1000, gate=MM_TOL)
    if record["frame"] is not None:
        record["joint"] = spheres[int(np.argmax(penetration[record["frame"]]))][0]
    return record


def open_rotation_steps(local):
    """Geodesic steps and vector angular acceleration without an end->start edge."""
    rel = local[1:] @ np.swapaxes(local[:-1], -2, -1)
    step = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1)-1)/2, -1, 1)))
    skew = np.stack((rel[..., 2, 1]-rel[..., 1, 2],
                     rel[..., 0, 2]-rel[..., 2, 0],
                     rel[..., 1, 0]-rel[..., 0, 1]), axis=-1)
    norm = np.linalg.norm(skew, axis=-1)
    axis = np.divide(skew, norm[..., None], out=np.zeros_like(skew),
                     where=norm[..., None] > 1e-10)
    return step, axis*step[..., None]


def flight_metrics(center_y, planted, flight, fps, hip):
    """Declared ballistic interval, excluding endpoint stencils; torso midpoint proxy."""
    if not flight:
        return {}
    t = np.arange(len(center_y))/fps
    inside = (t[1:-1] > flight[0]+1/fps-1e-9) & (t[1:-1] < flight[1]-1/fps+1e-9)
    g = -np.diff(center_y, n=2)*fps*fps
    errors = np.where(inside, abs(g-9.81), np.nan)
    result = {"action_flight_g_error": action_peak(errors, "m/s^2", offset=1, score_scale=9.81)}
    result["action_flight_g_error"]["mean_g"] = float(np.mean(g[inside])) if inside.any() else None
    air = (t > flight[0]) & (t < flight[1])
    result["action_airborne_planted"] = action_peak(np.where(air, planted.sum(axis=1), np.nan),
                                                  "paws", gate=0, score_scale=1)
    i0 = min(len(center_y)-1, max(0, int(round(flight[0]*fps))))
    result["action_jump_height"] = action_peak(np.where(air, center_y-center_y[i0], np.nan)*1000,
                                               "mm", scale=hip*1000)
    return result


def audit_action(rig, act, action, fps):
    solved = action.solve(rig, act)
    n = len(solved)
    hip = float(rig.rest["pelvis"][1])
    names = rig.names
    points = np.array([[f["pos"][j] for j in names] for f in solved])
    world = np.array([[f["world"][j] for j in names] for f in solved])
    digest = hashlib.sha256(points.tobytes()+world.tobytes()).hexdigest()
    overall = {}
    legs = {"body": overall}
    invalid = (~np.isfinite(points)).any(axis=(1, 2)) | (~np.isfinite(world)).any(axis=(1, 2, 3))
    if invalid.any():
        overall["action_nonfinite_pose"] = action_peak(invalid.astype(float), "flag",
                                                       gate=0, score_scale=1e-9)
    else:
        overall["action_body_penetration"] = sphere_penetration(points, world, names, rig.body, hip)
        overall["action_limb_penetration"] = sphere_penetration(points, world, names, rig.limb, hip)
        pos_acc = np.linalg.norm(np.diff(points, n=2, axis=0), axis=-1)*fps*fps
        overall["action_position_acceleration"] = action_peak(pos_acc.max(axis=1), "m/s^2",
                                                               offset=1, scale=hip, score_scale=9.81)
        planted = np.array([[f["planted"][l] for l in LEGS] for f in solved], bool)
        center = (points[:, names.index("chest")]+points[:, names.index("pelvis")])/2
        overall.update(flight_metrics(center[:, 1], planted, act.flight, fps, hip))
        for leg in LEGS:
            m = legs[leg] = {}
            idx = LEGS.index(leg)
            foot = points[:, names.index(leg+".tip")]
            target = np.array([f["wanted"][leg] for f in solved])
            stance = planted[:, idx]
            static = np.linalg.norm(np.diff(target, axis=0), axis=1) < 1e-6
            anchored = stance[1:] & stance[:-1] & static
            m["action_stance_slip"] = action_peak(
                np.where(anchored, np.linalg.norm(np.diff(foot, axis=0), axis=1)*1000, np.nan),
                "mm/frame", offset=1, scale=hip*1000, gate=MM_TOL)
            m["action_stance_target_error"] = action_peak(
                np.where(stance, np.linalg.norm(foot-target, axis=1)*1000, np.nan),
                "mm", scale=hip*1000, gate=MM_TOL)
            joint_names = [leg+"."+k for k in PARTS[:4]]
            local = np.stack([np.swapaxes(world[:, names.index(rig.parent[j])], -1, -2)
                              @ world[:, names.index(j)] for j in joint_names], axis=1)
            step, angular = open_rotation_steps(local)
            m["action_rotation_step"] = action_peak(step.max(axis=1), "deg/frame",
                                                    offset=1, gate=TURN_TOL, score_scale=180)
            m["action_angular_acceleration"] = action_peak(
                np.linalg.norm(np.diff(angular, axis=0), axis=-1).max(axis=1)*fps*fps,
                "deg/s^2", offset=1, score_scale=180*fps*fps)
            angles = [action.leg_angles(f["pos"], f["world"], leg) for f in solved]
            for key in angles[0]:
                series = np.array([a[key] for a in angles])
                unwrapped = np.degrees(np.unwrap(np.radians(series)))
                lo, hi = float(unwrapped.min()), float(unwrapped.max())
                m["action_"+key+"_rom"] = action_peak(abs(unwrapped-lo), "deg", score_scale=180)
                m["action_"+key+"_rom"].update(min=lo,max=hi)
                if key in rig.limits:
                    lo_lim, hi_lim = rig.limits[key]
                    m["action_"+key+"_outside"] = action_peak(
                        np.maximum(0, np.maximum(lo_lim-series, series-hi_lim)), "deg", score_scale=180)
            if leg.endswith("hind"):
                # Anatomical 3D knee/hock relation, same convention as gait; not a failure gate.
                a,b,c,d = [points[:, names.index(j)] for j in joint_names]
                corr = correlation(angle3(a,b,c), angle3(b,c,d))
                m["action_stifle_hock_corr"] = {"value": corr, "frame": None, "unit": "r",
                    "status": "REPORT" if corr is not None else "N/A",
                    "score": 0 if corr is None else (1-corr)/2}
        for limb, trunk in (("front","chest"),("hind","pelvis")):
            ti = names.index(trunk)
            twins = [np.einsum("fji,fj->fi", world[:,ti],
                     points[:,names.index(f"{side}_{limb}.tip")]-points[:,ti])
                     for side in ("left","right")]
            legs["left_"+limb]["action_symmetry"] = action_peak(
                np.linalg.norm(twins[0]*[-1,1,1]-twins[1],axis=1)*1000,
                "mm",scale=hip*1000)
    return {"kind":"action", "frames":n, "seconds":act.seconds, "fps":fps,
            "hip_height_m":hip, "pose_sha256":digest, "legs":legs,
            "declared_flight":list(act.flight) if act.flight else None}


def action_self_test():
    hip = .5
    p = np.zeros((6, 2, 3)); w = np.tile(np.eye(3), (6,2,1,1))
    p[...,1] = .1
    spheres = [("body",[0,0,0],.09)]
    assert sphere_penetration(p,w,["body","leg"],spheres,hip)["value"]==0
    p[2,0,1] = .05
    assert sphere_penetration(p,w,["body","leg"],spheres,hip)["status"]=="FAIL"
    p[4,1,1] = .01
    assert sphere_penetration(p,w,["body","leg"],[("leg",[0,0,0],.03)],hip)["frame"]==4
    step, acc = open_rotation_steps(np.tile(np.eye(3),(6,1,1)))
    assert len(step)==5 and np.max(step)==0
    bad_rot=np.tile(np.eye(3),(6,1,1)); bad_rot[3]=np.diag([1,-1,-1])
    assert action_peak(open_rotation_steps(bad_rot)[0],"deg/frame",gate=TURN_TOL)["status"]=="FAIL"
    assert action_peak([0,4,0],"mm",gate=MM_TOL)["status"]=="FAIL"
    # Moving linearly from start to a distant end is not a seam jump.
    line = np.arange(6)*.1
    assert np.max(np.abs(np.diff(line,n=2))) < 1e-12
    bad = line.copy(); bad[3]+=.3
    assert np.max(np.abs(np.diff(bad,n=2))) > .5
    fps=30
    t=np.arange(31)/fps
    center=1+4*t-9.81*t*t/2
    planted=np.zeros((31,4),bool)
    good=flight_metrics(center,planted,(0,1),fps,hip)
    assert good["action_flight_g_error"]["value"]<1e-8
    broken=flight_metrics(1+4*t-6*t*t/2,planted,(0,1),fps,hip)
    assert broken["action_flight_g_error"]["value"]>3
    planted[12,0]=True
    assert flight_metrics(center,planted,(0,1),fps,hip)["action_airborne_planted"]["status"]=="FAIL"
    assert good["action_jump_height"]["value"]>0
    print("PASS H-3 self-test: transformed body and limb spheres, open seam, flight gravity, airborne contact")


def audit_species(job):
    root, species, frames, action_fps = job
    root = Path(root)
    module = module_at(root)
    path = module.ASSETS / "rigs" / (species + ".json")
    spec = json.loads(path.read_text(encoding="utf-8"))
    rig = module.Rig(spec)
    hip = float(rig.rest["pelvis"][1])
    clips = {}
    for name, gait in sorted(rig.motions["gaits"].items()):
        n = frames * int(gait.get("cycles", 1))
        dt = gait["seconds"]/frames
        # pose outputs local rotations and the precise contact/target; no recomputation
        # of stance phases for the physical gates.
        solved = [module.pose(rig, gait, i/frames, []) for i in range(n)]
        all_points = np.array([[p[j] for j in rig.names] for p, _, _, _ in solved])
        all_locals = np.array([[l.get(j, np.eye(3)) for j in rig.names] for _, _, l, _ in solved])
        digest = hashlib.sha256(all_points.tobytes() + all_locals.tobytes()).hexdigest()
        legs, points_by_leg = {}, {}
        for leg in LEGS:
            parts = PARTS + (("scapula",) if "front" in leg else ())
            names = [f"{leg}.{p}" for p in parts]
            points = all_points[:, [rig.names.index(j) for j in names]]
            local = all_locals[:, [rig.names.index(j) for j in names[:4]]]
            rest = np.array([rig.rest[j] for j in names])
            stance = np.array([q[leg][1] for _, q, _, _ in solved], bool)
            target = np.array([q[leg][0]+rig.rest[f"{leg}.tip"] for _, q, _, _ in solved])
            legs[leg] = measure_leg(points, local, stance, target, rest, hip,
                                    gait["stride"]/frames, dt, rig.limits, leg, gait.get("front_swing"))
            points_by_leg[leg] = points
        for limb in ("front", "hind"):
            left, right = "left_"+limb, "right_"+limb
            if np.isfinite(points_by_leg[left]).all() and np.isfinite(points_by_leg[right]).all():
                phase = (gait["touchdown"][right]-gait["touchdown"][left])*frames
                legs[left]["phase_aligned_symmetry"] = symmetry(
                    points_by_leg[left], points_by_leg[right], phase, hip)
        clips[name] = {"frames": n, "seconds_per_cycle": gait["seconds"],
                       "stride_m":gait["stride"], "speed_mps":gait["stride"]/gait["seconds"],
                       "lift_m":gait["lift"],
                       "hip_height_m": hip, "pose_sha256": digest, "legs": legs}
    if action_fps:
        action = action_module_at(root, module, action_fps)
        for name, act in sorted(action.actions(rig).items()):
            clips["action:"+name] = audit_action(rig, act, action, action_fps)
    return species, clips


def audit(root, frames, action_fps=60, workers=8):
    report = {"schema": 2, "frames_per_cycle": frames, "action_fps":action_fps,
              "species": {}}
    paths = sorted((root / ASSET_REL / "rigs").glob("*.json"))
    species = [p.stem for p in paths
               if json.loads(p.read_text(encoding="utf-8")).get("plan")=="quadruped"]
    jobs = [(str(root), name, frames, action_fps) for name in species]
    if workers > 1 and len(jobs)>1:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            report["species"] = dict(pool.map(audit_species,jobs))
    else:
        report["species"] = dict(map(audit_species,jobs))
    if not report["species"]:
        raise RuntimeError("no quadrupeds measured")
    findings = []
    for animal, clips in report["species"].items():
        for clip, item in clips.items():
            for leg, metrics in item["legs"].items():
                for metric, m in metrics.items():
                    if m["status"] != "N/A":
                        findings.append({"animal": animal, "clip": clip, "leg": leg,
                                         "metric": metric, **m})
    findings.sort(key=lambda x: (x["status"] == "FAIL", x["score"]), reverse=True)
    ranked = [m for m in findings if m["score"] > 0]
    report["failures"] = sum(m["status"] == "FAIL" for m in findings)
    report["top15"] = ranked[:15]
    report["top3_by_measure"] = top_by_measure(findings)
    report["counts"] = {"species": len(report["species"]),
                        "clips": sum(map(len, report["species"].values())),
                        "ranked_metrics": len(ranked),
                        "action_clips":sum(k.startswith("action:") for cs in report["species"].values() for k in cs),
                        "gait_clips":sum(not k.startswith("action:") for cs in report["species"].values() for k in cs)}
    return report


def top_by_measure(findings):
    """Within-measure leaders including legitimate zero-valued measurements."""
    groups = {}
    for item in findings:
        if item["status"] != "N/A":
            groups.setdefault(item["metric"], []).append(item)
    return {metric: sorted(rows, key=lambda m: (m["status"] == "FAIL",
             m["score"], m["value"]), reverse=True)[:3]
            for metric, rows in sorted(groups.items())}


def compare(before, after):
    def flatten(report):
        return {(a, c): item for a, clips in report["species"].items()
                for c, item in clips.items()}
    a, b = flatten(before), flatten(after)
    return {"changed": [[*k] for k in sorted(a.keys() & b.keys())
                        if a[k]["pose_sha256"] != b[k]["pose_sha256"]],
            "added": [list(k) for k in sorted(b.keys()-a.keys())],
            "removed": [list(k) for k in sorted(a.keys()-b.keys())],
            "unchanged": [list(k) for k in sorted(a.keys() & b.keys())
                          if a[k]["pose_sha256"] == b[k]["pose_sha256"]]}


def self_test():
    n = 48
    t = np.arange(n)*2*np.pi/n
    rest = np.array([[.1, .5, 0], [.1, .35, .1], [.1, .2, 0],
                     [.1, .06, -.02], [.1, 0, .03]])
    p = np.tile(rest, (n, 1, 1))
    p[:, 4, 2] = .03
    rot = np.tile(np.eye(3), (n, 4, 1, 1))
    stance = np.ones(n, bool)
    target = p[:, 4].copy()
    limits = {"hind.stifle": [0, 1], "hind.hock": [0, 1]}
    def run(p, r=rot, s=stance):
        return measure_leg(p, r, s, target, rest, .5, 0., .02, limits, "left_hind")
    baseline = run(p)
    bad = p.copy()
    bad[0, 4, 2] += .03
    bad[0, 4, 1] -= .02
    bad[0, 1, 2] += .1
    result = run(bad)
    assert result["stance_slip"]["status"] == "FAIL"
    assert result["stance_target_error"]["status"] == "FAIL"
    assert result["ground_penetration"]["status"] == "FAIL"
    assert result["position_acceleration"]["value"] > baseline["position_acceleration"]["value"]
    assert result["hind.stifle_rom"]["value"] > 0
    assert result["hind.stifle_outside"]["value"] > 0
    assert result["hind.stifle_limit_proximity"]["value"] > 0
    s = stance.copy(); s[0] = False
    assert run(bad, s=s)["swing_penetration"]["status"] == "FAIL"
    nan = p.copy(); nan[0, 0, 0] = np.nan
    assert run(nan)["nonfinite_pose"]["status"] == "FAIL"
    r = rot.copy()
    r[0, 0] = np.diag([1, -1, -1])
    check = run(p, r)
    assert check["rotation_step"]["status"] == "FAIL"
    assert check["hind.hip_pitch_step"]["value"] >= 179
    r[0, 0] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    assert run(p, r)["angular_acceleration"]["value"] > 0
    assert abs(correlation(np.sin(t), np.sin(t))-1) < 1e-10
    assert abs(correlation(np.sin(t), -np.sin(t))+1) < 1e-10
    mirrored = p * [-1, 1, 1]
    assert symmetry(p, mirrored, 0, .5)["value"] < 1e-9
    mirrored[3, 1, 2] += .01
    assert symmetry(p, mirrored, 0, .5)["value"] > 9
    before = {"species": {"x": {"w": {"pose_sha256": "a"}}}}
    after = {"species": {"x": {"w": {"pose_sha256": "b"}}}}
    assert compare(before, after)["changed"] == [["x", "w"]]
    grouped = top_by_measure([
        {"metric": metric, "status": "REPORT", "score": float(value), "value": value}
        for metric in ("slip", "rotation") for value in (0, 3, 1, 2)
    ] + [{"metric": "zero", "status": "REPORT", "score": 0., "value": 0}])
    assert all([m["value"] for m in grouped[k]] == [3, 2, 1]
               for k in ("slip", "rotation"))
    assert grouped["zero"][0]["value"] == 0
    # H-5 injections: independent geometry for wrist and actual toe-local
    # orientation. Same bad poses planted or disabled must not trigger H-5.
    front_rest = np.vstack((rest, [.1,.63,-.03]))
    front = np.tile(front_rest, (n, 1, 1))
    swing = np.zeros(n, bool)
    profile = {"wrist_source_deg": 73.9}
    def front_run(q, local=rot, contact=swing, enabled=profile):
        return measure_leg(q, local, contact, front[:,4], front_rest, .5, 0., .02,
                           {}, "left_front", enabled)
    assert front_run(front)["front.toe_reverse"]["status"] != "FAIL"
    injected = rot.copy()
    x=np.deg2rad(-35)
    injected[4,3]=[[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]]
    assert front_run(front,injected)["front.toe_reverse"]["status"] == "FAIL"
    folded=front.copy()
    x=np.deg2rad(110)
    m=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
    folded[7,3:5] = front[7,2] + (m @ (front[7,3:5]-front[7,2]).T).T
    assert front_run(folded)["front.wrist_swing_flex"]["status"] == "FAIL"
    both=front_run(folded,injected,np.ones(n,bool))
    assert both["front.toe_reverse"]["status"] == "N/A"
    assert both["front.wrist_swing_flex"]["status"] == "N/A"
    assert "front.toe_reverse" not in front_run(front,injected,enabled=None)
    print("PASS H-5 injections: reversed toe, excessive carpal flexion, planted/untargeted guard")
    print("PASS self-test: drift, contact, swing, NaN, ROM, limits, seam rotation, "
          "linear/angular acceleration, correlation, symmetry, comparison")


def print_report(report):
    print("status animal clip leg frame metric value")
    for f in report["top15"]:
        print(f'{f["status"]:6} {f["animal"]:9} {f["clip"]:8} {f["leg"]:11} '
              f'{str(f["frame"]):>4} {f["metric"]:30} {f["value"]:10.4f} {f["unit"]}')
    print("\nWorst three per measure (within-metric rank; zeros retained):")
    for metric, rows in report["top3_by_measure"].items():
        print(metric)
        for f in rows:
            print(f'  {f["status"]:6} {f["animal"]:9} {f["clip"]:8} {f["leg"]:11} '
                  f'{str(f["frame"]):>4} {f["value"]:12.4f} {f["unit"]}')
    print(f'{report["counts"]}; FAIL metrics={report["failures"]}; '
          f'elapsed={report["elapsed_seconds"]:.2f}s')
    if "comparison" in report:
        c = report["comparison"]
        for name in ("changed", "added", "removed", "unchanged"):
            print(name.upper(), len(c[name]), " ".join("/".join(k) for k in c[name]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--action-fps", type=int, default=60)
    ap.add_argument("--gaits-only", action="store_true")
    ap.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    ap.add_argument("--json", action="store_true", help="full JSON on stdout")
    ap.add_argument("--save", type=Path, help="write full JSON snapshot")
    ap.add_argument("--compare", type=Path, help="compare previously saved snapshot")
    ap.add_argument("--head", action="store_true", help="audit git HEAD in a temporary snapshot")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        action_self_test()
        return 0
    if args.action_fps < 15 or args.workers < 1:
        ap.error("--action-fps must be >=15 and workers >=1")
    action_fps=0 if args.gaits_only else args.action_fps
    if args.frames < 8:
        ap.error("--frames must be >= 8")
    if args.head and args.compare:
        ap.error("use --head or --compare, not both")
    start = time.perf_counter()
    if args.head:
        with tempfile.TemporaryDirectory(prefix="rt_codex_q1_") as temp:
            root = Path(temp)
            snapshot_head(ROOT, root)
            report = audit(root,args.frames,action_fps,args.workers)
        report["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                     cwd=ROOT, text=True).strip()
    else:
        report = audit(ROOT,args.frames,action_fps,args.workers)
        report["revision"] = "working-tree"
    report["elapsed_seconds"] = time.perf_counter()-start
    if args.compare:
        old = json.loads(args.compare.read_text(encoding="utf-8"))
        if old["schema"] != report["schema"] or old["frames_per_cycle"] != args.frames or old.get("action_fps") != action_fps:
            ap.error("comparison needs matching schema, frames per cycle and action FPS")
        report["comparison"] = compare(old, report)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.save:
        args.save.write_text(encoded+"\n", encoding="utf-8")
    if args.json:
        print(encoded)
    else:
        print_report(report)
    return int(report["failures"] != 0)


if __name__ == "__main__":
    sys.exit(main())
