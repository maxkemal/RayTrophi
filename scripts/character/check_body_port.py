"""Compares the C++ body generator with the Python reference, vertex by vertex.

It takes a dump from any program that links BodyCage.cpp and RigMotionSolver.cpp and writes
{"names", PART: {"p": points, "n": normals, "t": triangles, "w": [[joint, weight]..], and for Body the fur map "f", "d", "c"}}.
    python check_body_port.py CPP.json [--body wolf]
"""
import argparse, json, pathlib, sys
import numpy as np
import body_cage as bc
import rig_motion as rm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cpp"); ap.add_argument("--body", default="wolf"); a = ap.parse_args()
    body = json.loads((rm.ASSETS / f"bodies/{a.body}.json").read_text(encoding="utf-8"))
    rig = rm.Rig(json.loads((rm.ASSETS / f"rigs/{body['rig']}.json").read_text(encoding="utf-8")))
    cpp = json.loads(pathlib.Path(a.cpp).read_text(encoding="utf-8")); m = bc.make(rig, body); bad = 0
    def check(label, ok, text):
        nonlocal bad
        bad += not ok; print("PASS" if ok else "FAIL", label + ":", text)
    normal = bc.normals(m["points"], m["faces"]); hair = bc.fur(rig, body, m, normal); order = [rig.names.index(n) for n in cpp["names"]]
    def compare(name, points, triangles, weights, normals=None):
        got = cpp[name]; p = np.array(got["p"])
        if p.shape != points.shape:
            return check(name, False, f"{p.shape} points instead of {points.shape}")
        w = np.zeros((len(p), len(order)))
        for i, row in enumerate(got["w"]):
            for k, v in row:
                w[i, k] = v
        gap = np.linalg.norm(p - points, axis=1).max() * 1000; share = np.abs(w - weights[:, order]).max(); same = np.array_equal(np.array(got["t"]).reshape(-1, 3), triangles)
        turn = 1.0 if normals is None else (np.array(got["n"]) * normals).sum(1).min()
        check(name, gap < 1e-3 and share < 1e-5 and same and turn > .999, f"{len(p)} points, gap {gap:.1e} mm, weights {share:.1e}, triangles {'same' if same else 'DIFFERENT'}")
    fan = lambda faces, base=0: [[f[0] + base, f[k] + base, f[k + 1] + base] for f in faces for k in range(1, len(f) - 1)]
    for group, name in enumerate(bc.SKIN):
        used, faces = bc.split(m, group); compare(name, m["points"][used], np.array(fan(faces)), m["weights"][used], normal[used])
        if group == 0:
            gaps = [np.abs(np.array(cpp[name][key]) - want[used]).max() for key, want in zip("fdc", hair)]
            check("Fur map", max(gaps) < 1e-4, "length, direction, colour gap " + ", ".join(f"{g:.1e}" for g in gaps))
    e = body["eye"]; loose = dict(Teeth=bc.teeth(body), Pupils=bc.pupils(body), Claws=[(v, f, bone) for v, f, bone in bc.claws(body)])
    loose["Eyes"] = [(*bc.ball(np.array(e["center"]) * [s, 1, 1], e["radius"]), bone) for s, bone in ((1, "left_eye"), (-1, "right_eye"))]
    v, f, w = bc.tongue(rig, body); loose["Tongue"] = [(v, f, w)]
    for name, parts in loose.items():
        P, T, W = [], [], []; base = 0
        for v, f, bone in parts:
            f = [q[::-1] for q in f] if bc.volume(v - v.mean(0), f) < 0 else f
            w = np.zeros((len(v), len(rig.names)))
            for i in range(len(v)):
                for n, share in (bone[i] if isinstance(bone, list) else {bone if bone in rig.names else "head": 1.0}).items():
                    w[i, rig.names.index(n)] = share
            P.append(v); T += fan(f, base); W.append(w); base += len(v)
        compare(name, np.vstack(P), np.array(T), np.vstack(W))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
