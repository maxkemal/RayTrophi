"""Compares the C++ motion solver with the Python reference, joint by joint and frame by frame.

For the running Studio use scripts/test/rt_rig_motion_ipc.py. This one takes a dump from any program
that links RigMotionSolver.cpp and writes {"names", "clips": {motion: [[x, y, z, ...] per frame]}}.
    python check_port.py CPP.json [--tolerance-mm 0.01]
"""
import argparse, json, pathlib, sys
import numpy as np
import rig_actions as ra
import rig_motion as rm


def reference(rig, variation=0., seed=0, mirror=False, cycles=1):
    clips = {k: rm.measure(rig, dict(g, variation=variation, seed=seed, mirror=mirror, cycles=cycles if variation else 1), 48)[0] for k, g in rig.motions["gaits"].items()}
    clips.update({k: [f["pos"] for f in ra.solve(rig, a, mirror)] for k, a in ra.actions(rig).items()})
    return clips


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cpp"); ap.add_argument("--tolerance-mm", type=float, default=.01)
    ap.add_argument("--variation", type=float, default=0.)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--rig", default=str(rm.ASSETS / "rigs/wolf.json")); a = ap.parse_args()
    rig = rm.Rig(json.loads(pathlib.Path(a.rig).read_text(encoding="utf-8")))
    cpp = json.loads(pathlib.Path(a.cpp).read_text(encoding="utf-8")); bad = 0
    if not 1 <= a.cycles <= 64 or not 0 <= a.variation <= 1 or not 0 <= a.seed <= 2147483647:
        ap.error("invalid variation or seed")
    if set(cpp["names"]) != set(rig.names) or len(cpp["names"]) != len(rig.names):
        sys.exit("FAIL invalid joint list")
    for name, frames in reference(rig, a.variation, a.seed, a.mirror, a.cycles).items():
        if name not in cpp["clips"]:
            print(f"FAIL {name}: missing"); bad += 1; continue
        want = np.array([[f[n] for n in cpp["names"]] for f in frames])
        got = np.array(cpp["clips"][name]).reshape(len(cpp["clips"][name]), -1, 3)
        if want.shape != got.shape:
            print(f"FAIL {name}: {got.shape} instead of {want.shape}"); bad += 1; continue
        gap = np.linalg.norm(want - got, axis=2) * 1000; i, j = np.unravel_index(gap.argmax(), gap.shape)
        ok = gap.max() <= a.tolerance_mm; bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: largest gap {gap.max():.6f} mm at frame {i}, {cpp['names'][j]}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
