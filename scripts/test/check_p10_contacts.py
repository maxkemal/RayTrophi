"""Offline P10 regression for wolf lie/roll contact spheres."""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/character"))
import body_cage as bc  # noqa: E402
import body_viewer as bv  # noqa: E402
import rig_actions as ra  # noqa: E402
import rig_motion as rm  # noqa: E402


def main():
    body_path = ROOT / "RayTrophiStudio/assets/characters/bodies/wolf.json"
    body = json.loads(body_path.read_text(encoding="utf-8"))
    rig = rm.Rig(json.loads((rm.ASSETS / "rigs/wolf.json").read_text(encoding="utf-8")))
    mesh = bc.make(rig, body)
    points = np.c_[mesh["points"], np.ones(len(mesh["points"]))]
    for name in ("lie", "roll"):
        frames = ra.solve(rig, ra.actions()[name])
        lows = []
        for frame in frames:
            transforms = bv.matrices(rig, (frame["pos"], frame["world"]))
            y = np.sum((mesh["weights"] @ transforms[:, 1, :]) * points, axis=1)
            assert np.isfinite(y).all()
            lows.append(y.min())
        print(name, min(lows) * 1000, "mm at frame", np.argmin(lows))
        assert min(lows) >= -0.005, name
    assert max(row[2] for row in rig.body + rig.limb) <= 0.16
    print("PASS P10 wolf contact spheres: lie/roll penetration <= 5 mm")


if __name__ == "__main__":
    main()
