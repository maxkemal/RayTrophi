"""Verify the P9 contact transform and P2 packed corner arithmetic without a renderer."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "character"))
import rig_motion as rm
import rig_actions as ra


def check_path(rig, gait, slope, radius):
    pitch = rm.pitch(-slope)
    def basis(s):
        return pitch @ rm.rot([0, 1, 0], np.degrees(s / radius) if radius else 0.)
    def centre(s):
        if not radius:
            return pitch @ [0, 0, s]
        return pitch @ [radius * (1 - np.cos(s / radius)), 0, radius * np.sin(s / radius)]
    previous = {}
    worst = 0.
    count = round(gait["seconds"] * 60)
    for k in range(count + 1):
        t = k / count
        p, goals, _, _ = rm.pose(rig, gait, t, [])
        distance = t * gait["stride"]
        for leg, (_, down) in goals.items():
            if not down:
                previous.pop(leg, None)
                continue
            key = leg + ".tip"
            x, y, z = p[key]
            rest = rig.rest[key][2]
            step = z - rest
            target = pitch.T @ (centre(step) + basis(step) @ [x, y, rest])
            # The two-link solve can reach the target only within this annulus.
            hip, knee, wrist = (p[leg + suffix] for suffix in (".upper", ".lower", ".wrist"))
            a, b = np.linalg.norm(knee-hip), np.linalg.norm(wrist-knee)
            delta = wrist + target - p[key] - hip
            length = np.linalg.norm(delta)
            actual = target + delta * (np.clip(length, abs(a-b)+1e-9, a+b-1e-9) / length - 1)
            world = centre(distance) + basis(distance) @ actual
            if leg in previous:
                worst = max(worst, np.linalg.norm(world-previous[leg]) * 1000)
            previous[leg] = world
    return worst


def check_join(rig, source, destination):
    def gait_pose(name, phase):
        p, _, local, root = rm.pose(rig, rm.GAITS[name], phase, [])
        return p, rig.fk(local, root)[1]

    if destination in rm.GAITS:
        end, end_r = gait_pose(destination, 0.)
    else:
        frame = ra.solve(rig, ra.actions()[destination])[0]
        end, end_r = frame["pos"], frame["world"]
    def score(pair):
        p, _ = pair
        return sum(np.linalg.norm(p[k] - end[k]) + int((p[k][1] < .012) != (end[k][1] < .012))
                   for k in (leg + ".tip" for leg in rm.LEGS))
    start, start_r = min((gait_pose(source, i / 48) for i in range(48)), key=score)
    worst = 0.
    previous = start.copy()
    for i in range(1, 21):
        t = i / 20
        w = t*t*(3-2*t)
        def local(r, name):
            p = rig.parent[name]
            return r[p].T @ r[name] if p else r[name]
        rotations = {n: ra.mix(local(start_r, n), local(end_r, n), w) for n in rig.names}
        p, _ = rig.fk(rotations, start["root"]*(1-w) + end["root"]*w)
        for number, leg in enumerate(rm.LEGS):
            early = number in (0, 3)
            phase = np.clip(2*t - (0 if early else 1), 0., 1.)
            u = phase*phase*(3-2*phase)
            key = leg + ".tip"
            goal = start[key]*(1-u) + end[key]*u
            goal[1] += min(.04, np.linalg.norm(end[key]-start[key]))*16*u*u*(1-u)**2
            hip, knee, wrist = (p[leg + suffix] for suffix in (".upper", ".lower", ".wrist"))
            a, b = np.linalg.norm(knee-hip), np.linalg.norm(wrist-knee)
            delta = wrist + goal - p[key] - hip
            length = np.linalg.norm(delta)
            actual = goal + delta * (np.clip(length, abs(a-b)+1e-9, a+b-1e-9) / length - 1)
            if (early and i > 10) or (not early and i <= 10):
                worst = max(worst, np.linalg.norm(previous[key] - actual) * 1000)
            previous[key] = actual
    print(f"{source} -> {destination} hold slip {worst:.6f} mm/frame")
    assert worst <= .5


def check_shapes():
    rest = np.array([[.1, 1, 2], [3, .2, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)
    corners = np.array([0, 1, 2, 2, 1, 3])
    delta = np.array([[0, .002, 0], [.1, 0, -.2], [0, 0, .1]], dtype=np.float32)
    vertices = [1, 1, 3]
    weights = np.array([.5, .3, .7], dtype=np.float32)
    cpu = rest.copy()
    np.add.at(cpu, vertices, delta * weights[:, None])
    gpu_reference = rest[corners].copy()
    for v, d, w in zip(vertices, delta, weights):
        gpu_reference[corners == v] += d * w
    assert np.max(np.abs(cpu[corners] - gpu_reference)) < 5e-5
    # Existing skinning.comp transforms normals directly, unlike inverse transpose.
    m = np.diag([2., 1., 1.])
    n = np.array([1., 1., 0.])
    a, b = m @ n, np.linalg.inv(m).T @ n
    angle = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    print(f"PASS sparse corner reference. Normal difference for scale (2,1,1): {angle:.4f} deg")


if __name__ == "__main__":
    check_shapes()
    rig = rm.Rig(json.loads((rm.ASSETS / "rigs/wolf.json").read_text(encoding="utf-8")))
    check_join(rig, "walk", "gallop")
    check_join(rig, "gallop", "leap")
    for slope, radius in [(20, 0), (0, 3), (0, -3), (20, 3)]:
        slips = {name: check_path(rig, gait, slope, radius) for name, gait in rm.GAITS.items()}
        print(slope, radius, {name: round(x, 6) for name, x in slips.items()})
        assert max(slips.values()) <= .5
