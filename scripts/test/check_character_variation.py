"""Offline P8 checks for quadruped motion variation, looping and mirroring."""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/character"))
import rig_actions as actions  # noqa: E402
import rig_motion as motion  # noqa: E402


def flatten(frames, names):
    return np.asarray([[p[n] for n in names] for p in frames], dtype=float)


def main():
    spec = json.loads((motion.ASSETS / "rigs/wolf.json").read_text(encoding="utf-8"))
    rig = motion.Rig(spec)
    base = {name: motion.measure(rig, dict(g), 48)[0] for name, g in motion.GAITS.items()}
    varied_a = {name: motion.measure(rig, dict(g, variation=0.7, seed=11, cycles=3), 48)[0]
                for name, g in motion.GAITS.items()}
    varied_b = {name: motion.measure(rig, dict(g, variation=0.7, seed=12, cycles=3), 48)[0]
                for name, g in motion.GAITS.items()}
    names = rig.names
    assert all(np.allclose(flatten(base[k], names), flatten(
        motion.measure(rig, dict(motion.GAITS[k], variation=0, seed=999, cycles=1), 48)[0], names))
               for k in base), "variation=0 must stay seed/cycle independent"
    assert any(not np.allclose(flatten(varied_a[k][:48], names), flatten(base[k], names)) for k in base)
    assert any(not np.allclose(flatten(varied_a[k][:48], names), flatten(varied_b[k][:48], names))
               for k in base)
    assert all(len(varied_a[k]) == 48 * 3 for k in varied_a), "multi-cycle frame count"
    for name, frames in varied_a.items():
        assert np.all(np.isfinite(flatten(frames, names)))
        report = motion.measure(rig, dict(motion.GAITS[name], variation=1, seed=11, cycles=3), 48)[1]
        assert not report["outside_limits"], (name, report["outside_limits"])
        assert report["slip_mm_per_frame"] <= .5, (name, report["slip_mm_per_frame"])

    # Mirror reflects X and swaps paired joint names; actions use the same contract.
    gait = dict(motion.GAITS["walk"], variation=.7, seed=11, cycles=2, mirror=True)
    mirrored = motion.measure(rig, gait, 48)[0]
    plain = motion.measure(rig, dict(gait, mirror=False), 48)[0]
    for frame, source in zip(mirrored, plain):
        for name in names:
            twin = motion.opposite(name)
            assert np.allclose(frame[twin], source[name] * [-1, 1, 1], atol=1e-8)
    for name, act in actions.actions().items():
        plain_action = actions.solve(rig, act)
        mirror_action = actions.solve(rig, act, True)
        for a, b in zip(plain_action, mirror_action):
            for joint in names:
                assert np.allclose(b["pos"][motion.opposite(joint)],
                                   a["pos"][joint] * [-1, 1, 1], atol=1e-8)

    # Keep the public validation limits explicit and reject the old off-by-one.
    source = (ROOT / "RayTrophiStudio/source/src/Animation/RigMotionSolver.cpp").read_text()
    assert "variation < 0 || variation > 1" in source
    assert "cycles < 1 || cycles > 64" in source
    assert "seed < 0" in source
    print("PASS character variation seeds, cycles, limits, slip and mirrored actions")


if __name__ == "__main__":
    main()
