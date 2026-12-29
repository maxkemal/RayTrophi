"""Compare C++ BirdBody/BirdPose/RigMotionSolver/RigBodyMotion against bird_rig.py & bird_body.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bird_body import CROW, HAWK, OWL, GULL, DUCK, fly, settle, stand  # noqa: E402
from bird_rig import BirdRig  # noqa: E402


SPECIES = {"crow": CROW, "hawk": HAWK, "owl": OWL, "gull": GULL, "duck": DUCK}


def fk_from_clip(names: list[str], parents: list[int], clip_frames: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reconstruct world (R, p) from local rotation quaternions (x,y,z,w) and local positions."""
    out = []
    for kf in clip_frames:
        world_R = [None] * len(names)
        world_P = [None] * len(names)
        for i, name in enumerate(names):
            qx, qy, qz, qw = kf["rot"][i]
            R_loc = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ], dtype=float)
            p_loc = np.array(kf["pos"][i], dtype=float)
            par = parents[i]
            if par < 0:
                world_R[i] = R_loc
                world_P[i] = p_loc
            else:
                world_R[i] = world_R[par] @ R_loc
                world_P[i] = world_P[par] + world_R[par] @ p_loc
        out.append((np.array(world_R), np.array(world_P)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cpp", type=Path, help="JSON dump produced by bird port harness")
    ap.add_argument("--species", choices=("crow", "hawk", "owl", "gull", "duck"), required=True)
    args = ap.parse_args()

    S = SPECIES[args.species]
    rig = BirdRig(S)
    ref_names, ref_parents = rig.names()
    ref_parts = rig.build()

    cpp = json.loads(args.cpp.read_text(encoding="utf-8"))
    bad = 0

    def check(label: str, ok: bool, detail: str) -> None:
        nonlocal bad
        if not ok:
            bad += 1
        print("PASS" if ok else "FAIL", f"{label}:", detail)

    # 1. Skeleton names & parent order
    check("names", cpp["names"] == ref_names, f"{len(cpp['names'])} vs {len(ref_names)}")
    check("parents", cpp["parents"] == ref_parents, "exact parent array")

    # 2. Parts: positions, triangles, UVs, weights
    for pname, rp in ref_parts.items():
        got = cpp["parts"][pname]
        p = np.array(got["p"], dtype=float)
        uv = np.array(got["uv"], dtype=float)
        tri = np.array(got["t"], dtype=int).reshape(-1, 3)

        w_got = np.zeros((len(p), len(ref_names)), dtype=float)
        for i, row in enumerate(got["w"]):
            for k, val in row:
                w_got[i, k] = val
        w_ref = np.zeros((len(rp["P"]), len(ref_names)), dtype=float)
        for i, row in enumerate(rp["w"]):
            for k, val in row:
                w_ref[i, k] = val

        pos_gap = float(np.linalg.norm(p - rp["P"], axis=1).max()) if len(p) else 0.0
        uv_gap = float(np.abs(uv - rp["uv"]).max()) if len(uv) else 0.0
        w_gap = float(np.abs(w_got - w_ref).max()) if len(p) else 0.0
        tri_ok = bool(np.array_equal(tri, rp["f"]))
        ok = (p.shape == rp["P"].shape) and tri_ok and pos_gap < 1e-5 and uv_gap < 1e-5 and w_gap < 1e-5
        check(
            f"part.{pname}",
            ok,
            f"pos={pos_gap:.2e}m, uv={uv_gap:.2e}, w={w_gap:.2e}, tri={'same' if tri_ok else 'DIFF'}",
        )

    # 3. Pose frames: stand, fly(0;0.35;0.7, p=1), fly(p=0), settle(0;0.25;0.5;0.75;1)
    poses = {
        "stand": rig.frames(rig.stand()),
        "fly_p1_0.00": rig.frames(fly(rig, 0.0, power=1.0)),
        "fly_p1_0.35": rig.frames(fly(rig, 0.35, power=1.0)),
        "fly_p1_0.70": rig.frames(fly(rig, 0.70, power=1.0)),
        "fly_p0_0.00": rig.frames(fly(rig, 0.0, power=0.0)),
    }
    base_stand = rig.stand()
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        poses[f"settle_{u:.2f}"] = rig.frames(settle(rig, u, base_stand))

    for key, ref_frames in poses.items():
        got_frames = cpp["poses"][key]
        ref_R = np.array([r for r, _ in ref_frames], dtype=float)
        ref_O = np.array([o for _, o in ref_frames], dtype=float)
        got_R = np.array([f["R"] for f in got_frames], dtype=float)
        got_O = np.array([f["o"] for f in got_frames], dtype=float)
        r_gap = float(np.abs(got_R - ref_R).max())
        o_gap = float(np.linalg.norm(got_O - ref_O, axis=1).max())
        check(f"pose.{key}", r_gap < 1e-5 and o_gap < 1e-5, f"rot={r_gap:.2e}, pos={o_gap:.2e}m")

    # 4. Clip FK check (catches missing child positionKeys when wing folds/settles!)
    if "clip_settle" in cpp:
        fk = fk_from_clip(ref_names, ref_parents, cpp["clip_settle"]["frames"])
        times = cpp["clip_settle"]["times"]
        dur = cpp["clip_settle"]["seconds"]
        rest_R0 = np.array([r for r, _ in rig.frames(base_stand)], dtype=float)
        max_fk_pos = 0.0
        max_fk_rot = 0.0
        for (wR, wP), t in zip(fk, times):
            u = min(1.0, max(0.0, t / max(1e-6, dur)))
            rf = rig.frames(settle(rig, u, base_stand))
            ref_R = np.array([r for r, _ in rf], dtype=float)
            ref_O = np.array([o for _, o in rf], dtype=float)
            wR_abs = np.einsum("nij,njk->nik", wR, rest_R0)
            max_fk_pos = max(max_fk_pos, float(np.linalg.norm(wP - ref_O, axis=1).max()))
            max_fk_rot = max(max_fk_rot, float(np.abs(wR_abs - ref_R).max()))
        check("clip_settle_fk", max_fk_pos < 1e-4 and max_fk_rot < 1e-4, f"pos={max_fk_pos:.2e}m, rot={max_fk_rot:.2e}")

    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
