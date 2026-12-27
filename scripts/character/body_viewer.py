"""Skins the body mesh with every gait and action, measures the deformation and writes a 3D viewer.

    python body_viewer.py BODY.json --out DIR [--stills]
"""
import argparse, base64, json, pathlib
import numpy as np
import body_cage as bc
import rig_actions as ra
import rig_motion as rm


class Recorder(rm.Rig):
    """Keeps the rotations of every solved pose; the gait code hands back positions only."""
    def __init__(self, spec):
        super().__init__(spec); self.log = {}

    def fk(self, local, root):
        pos, world = super().fk(local, root); self.log[id(pos)] = (pos, world); return pos, world


def clips(rig):
    out = {}
    for name, gait in rig.motions["gaits"].items():
        rig.log = {}; poses = rm.measure(rig, gait, 48)[0]
        out[name] = dict(seconds=gait["seconds"], stride=gait["stride"], loop=True, frames=[rig.log[id(p)] for p in poses])
    for name, act in ra.actions(rig).items():
        rig.log = {}; out[name] = dict(seconds=act.seconds, stride=0, loop=False, frames=[(f["pos"], f["world"]) for f in ra.solve(rig, act)][::2])
    return out


def matrices(rig, frame):
    pos, world = frame
    return np.array([np.c_[world[n], pos[n] - world[n] @ rig.rest[n]] for n in rig.names])


def skin(points, weights, m):
    h = np.c_[points, np.ones(len(points))]; return np.einsum("vb,bij,vj->vi", weights, m, h)


def areas(points, quads):
    p = points[quads]; return .5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)


def pack(a, kind):
    return base64.b64encode(np.asarray(a, kind).tobytes()).decode()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("body"); ap.add_argument("--out", required=True); ap.add_argument("--stills", action="store_true")
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    body = json.loads(pathlib.Path(a.body).read_text(encoding="utf-8"))
    rig = Recorder(json.loads((rm.ASSETS / f"rigs/{body['rig']}.json").read_text(encoding="utf-8")))
    m = bc.make(rig, body); points, weights, quads = m["points"], m["weights"], np.array(m["faces"]); solved = clips(rig)
    rest, full = areas(points, quads), bc.volume(points, m["faces"]); report = {}
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    size = lambda q: np.einsum("ij,ij->i", q[tris[:, 0]], np.cross(q[tris[:, 1]], q[tris[:, 2]])).sum() / 6
    for name, clip in solved.items():
        volume, tight, low = [], (0, 0), 0
        for k in range(0, len(clip["frames"]), max(1, len(clip["frames"]) // 16)):
            q = skin(points, weights, matrices(rig, clip["frames"][k])); r = areas(q, quads) / np.maximum(rest, 1e-9)
            volume.append(size(q) / full); tight = max(tight, (float((r[rest > 1e-7] < .3).mean()), k)); low = min(low, q[:, 1].min())
        report[name] = dict(volume=[round(min(volume), 3), round(max(volume), 3)], pinched_quads_percent=round(tight[0] * 100, 2), pinched_frame=tight[1], lowest_mm=round(low * 1000, 1))
    for name, row in report.items():
        print(name, json.dumps(row))
    e = body["eye"]; extra = [(*bc.ball(np.array(e["center"]) * [s, 1, 1], e["radius"]), "head", 1) for s in (1, -1)] + [(*c, 2) for c in bc.claws(body)]
    names = rig.names; P, W, N, C = [points], [weights], [bc.normals(points, m["faces"])], [np.zeros(len(points))]; T = [tris]; base = len(points)
    for p, f, bone, colour in extra:
        w = np.zeros((len(p), len(names))); w[:, names.index(bone)] = 1; t = np.array([[g[0], g[k], g[k + 1]] for g in f for k in range(1, len(g) - 1)])
        n = p - p.mean(0); P.append(p); W.append(w); N.append(n / np.linalg.norm(n, axis=1)[:, None]); C.append(np.full(len(p), colour)); T.append(t + base); base += len(p)
    P, W, N, C, T = np.vstack(P), np.vstack(W), np.vstack(N), np.concatenate(C), np.vstack(T)
    if a.stills:
        for name, frame in (("walk", 12), ("sprint", 4), ("sprint", 26), ("lie", 90), ("roll", 80), ("leap", 26)):
            q = skin(P, W, matrices(rig, solved[name]["frames"][frame])); bc.write_obj(out / f"pose_{name}_{frame}.obj", q, T.tolist())
    order = np.argsort(-W, axis=1)[:, :4]
    data = dict(e=pack(m["lines"], "u2"), p=pack(P, "f4"), n=pack(N, "f4"), c=pack(C, "f4"), t=pack(T, "u2"), j=pack(order, "u1"), w=pack(np.take_along_axis(W, order, 1), "f4"),
                bones=len(names), parents=[names.index(rig.parent[n]) if rig.parent[n] else -1 for n in names], rest=[round(float(x), 4) for n in names for x in rig.rest[n]],
                clips={k: dict(seconds=c["seconds"], stride=c["stride"], loop=c["loop"], count=len(c["frames"]), m=pack([matrices(rig, f) for f in c["frames"]], "f4")) for k, c in solved.items()})
    page = pathlib.Path(__file__).with_name("body_viewer.html").read_text(encoding="utf-8")
    (out / "viewer.html").write_text(page.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")


if __name__ == "__main__":
    main()
