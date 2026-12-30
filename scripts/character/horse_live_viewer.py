"""One page with the whole horse in motion: skeleton, muscles, skin, every gait and action.

    python horse_live_viewer.py OUT.html

Motion comes from the reference solver (same as Studio). Muscle geometry and KAS-2 solved bound endpoint skin come from review archives. The runtime only interpolates offline endpoints and carries them by skin weights; effort follows foot contact.
"""
import base64, json, pathlib, sys
import numpy as np
from scipy.spatial import cKDTree
import anatomy_mesh as am, body_cage as bc, body_viewer as bv, rig_motion as rm, rig_actions as ra

import soft_swing as ss

ROOT = pathlib.Path(__file__).resolve().parents[2]; CAP = ROOT / "docs/dev/.captures"
b64 = lambda a, k: base64.b64encode(np.ascontiguousarray(np.asarray(a), dtype=k).tobytes()).decode()


def normals(p, t):
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], f)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def four(w):
    k = np.argsort(-w, axis=1)[:, :4]; v = np.take_along_axis(w, k, 1); v = v / v.sum(1, keepdims=True)
    q = np.floor(v * 255).astype(int); q[:, 0] += 255 - q.sum(1); return k, q


def region(p):
    ease = lambda u: (lambda c: c * c * (3 - 2 * c))(np.clip(u, 0, 1))
    hind = ease((-p[:, 2] + .05) / .35); front = ease((p[:, 2] - .05) / .35) * ease((1.15 - p[:, 2]) / .3); left = ease(p[:, 0] / .16 + .5)
    return np.c_[front * left, front * (1 - left), hind * left, hind * (1 - left)] * 255


def part(p0, p1, tris, idx, w, **more):
    return dict(n=len(p0), p0=b64(p0, "<f4"), p1=b64(p1, "<f4"), n0=b64(np.c_[normals(p0, tris) * 127, np.zeros(len(p0))], "i1"),
                n1=b64(np.c_[normals(p1, tris) * 127, np.zeros(len(p0))], "i1"), t=b64(tris, "<u4"), i=b64(idx, "u1"), w=b64(w, "u1"),
                r=b64(region(p0), "u1"), **more)


def hair(rig, p, t, body):
    """Ribbons for the forelock, mane and tail; each strand follows the joints beside it."""
    rng = np.random.default_rng(4); nrm = normals(p, t); P, N, W, I, T = [], [], [], [], []; order = rig.names; R = rig.rest
    def strand(points, side, wide, joints, shares, shade):
        k = len(points); at = sum(map(len, P)); half = np.linspace(1, .15, k)[:, None] * wide * side
        P.append(np.stack([points - half, points + half], 1).reshape(-1, 3)); tang = np.gradient(points, axis=0); n = np.cross(tang, side); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        N.append(np.repeat(n, 2, 0)); I.append(np.repeat(joints, 2, 0)); W.append(np.repeat(shares, 2, 0)); C.append(np.full(2 * k, shade))
        for j in range(k - 1):
            a = at + 2 * j; T.extend([(a, a + 1, a + 2), (a + 1, a + 3, a + 2)])
    C = []; tail = ["tail.1", "tail.2", "tail.3", "tail.4", "tail.tip"]; line = np.array([R[n] for n in tail])
    ids = [order.index(n) for n in tail]
    for _ in range(1500):
        u = rng.uniform(.25, 3.9); j = int(u); f = u - j; root = line[j] * (1 - f) + line[j + 1] * f; d = rng.normal(size=3) * [1, .4, .7]; d /= np.linalg.norm(d)
        root = root + d * .022; end = np.array([root[0] * 1.0 + d[0] * .055, rng.uniform(.38, .62), line[-1][2] - .03 + d[2] * .06 + rng.normal() * .012]); s = np.linspace(0, 1, 9)[:, None]
        mid = root + (end - root) * [.6, .28, .75] + [0, 0, -.03]; pts = (1 - s) ** 2 * root + 2 * s * (1 - s) * mid + s * s * end; g = np.minimum(3.999, u + s[:, 0] * (4 - u) * 1.2)
        a = g.astype(int); q = np.floor((g - a) * 255).astype(int); z = 0 * a
        strand(pts, np.array([np.cos(rng.uniform(0, 3.1)), 0, .6]), .0022, np.c_[np.take(ids, a), np.take(ids, a + 1), z, z], np.c_[255 - q, q, z, z], rng.uniform(.1, 1))
    neck = ["chest", "neck.1", "neck.2", "neck.3", "head"]; top = {}
    crest = np.where((np.abs(p[:, 0]) < .012) & (nrm[:, 1] > .25) & (p[:, 2] > R["chest"][2] - .02) & (p[:, 1] > R["neck.1"][1] + .05))[0]
    crest = crest[(p[crest][:, 1] < p[:, 1].max() - .1)]; z0, z1 = p[crest][:, 2].min(), R["head"][2] + .06; tree = cKDTree(p)
    crest = crest[p[crest][:, 2] < z1]; wide = np.argsort(p[crest][:, 2]); crest = crest[wide]
    for _ in range(1500):
        r = p[rng.choice(crest)] + [rng.uniform(-.008, .014), .002, rng.uniform(-.012, .012)]; long = rng.uniform(.15, .27) * (.6 + .4 * np.sin(np.pi * (r[2] - z0) / (z1 - z0))); pts = [r]
        step = np.array([.5, .55, 0]); fall = np.array([.18, -1, rng.normal() * .10 - .10])
        for i in range(8):
            step = step * .45 + fall * .55; q = pts[-1] + step / np.linalg.norm(step) * long / 8; v = tree.query(q)[1]; gap = (q - p[v]) @ nrm[v]; pts.append(q + nrm[v] * max(0, .010 - gap))
        v = tree.query(np.array(pts[:1]))[1]; w = SKIN[v].repeat(9, 0); idx, wq = four(w)
        strand(np.array(pts), np.array([.1, .1, 1.]), .0024, idx, wq, rng.uniform(.1, 1))
    P, N, T = np.vstack(P), np.vstack(N), np.array(T); n8 = b64(np.c_[N * 127, np.zeros(len(N))], "i1")
    return dict(n=len(P), p0=b64(P, "<f4"), p1=b64(P, "<f4"), n0=n8, n1=n8, t=b64(T, "<u4"), i=b64(np.vstack(I), "u1"), w=b64(np.vstack(W), "u1"), r=b64(np.zeros((len(P), 4)), "u1"), c=b64(np.concatenate(C) * 255, "u1"))


def main():
    global SKIN
    out = pathlib.Path(sys.argv[1]); rig = bv.Recorder(json.loads((rm.ASSETS / "rigs/horse.json").read_text("utf8")))
    body = json.loads((rm.ASSETS / "bodies/horse.json").read_text("utf8"))
    # KAS-2 round 2 uses the exact ÖNB-1/GÖZ-1 reference and solved
    # KAS-2 endpoints anatomically. Core joint-band weights are the same as
    # body_cage.make. The rest displacement is zero around the new eye.
    skin_source = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else CAP / "onb1b_review/kas2_viewer.npz"
    with np.load(skin_source, allow_pickle=False) as solved:
        p = solved["rest_base_points"].astype(float); t = solved["rest_triangles"].astype(int)
        w = solved["rest_weights"].astype(float)
        p0, p1 = solved["rest_effort0_points"].astype(float), solved["rest_effort1_points"].astype(float)
        s0, s1 = solved["rest_support0_points"].astype(float), solved["rest_support1_points"].astype(float)
    if len(w) != len(p) or t.max() >= len(p):
        raise ValueError("ÖNB-1 skin topology/weights mismatch")
    w = ss.tight_joints(rig,p,w,body); SKIN = w; idx, wq = four(w)
    dark = np.clip(np.maximum((.115-p[:,1])/.02,0),0,1)
    parts = dict(skin=part(p0,p1,t,idx,wq,c=b64(dark*255,"u1")))
    # Unified muscle/filler support from the same solve, not a painted or
    # fabricated fascia shell. Runtime linearly previews two offline endpoints.
    parts["fascia"] = part(s0,s1,t,idx,wq)

    g = np.load(CAP / "kat2_layer_review/layer_geometry.npz"); base = np.load(CAP / "kat2_layer_review/base_fixed.npz")
    mw = (base["weights"][g["refs"]] * g["bary"][..., None]).sum(1); count = len(g["rest0"]); mw = ss.tight_joints(rig, g["rest0"].astype(float), np.vstack([mw, mw])[:count], body)
    on = (g["triangles"] < int(g["outer_count"])).all(1); mt = g["triangles"][on]; n = len(mt); group = np.zeros(count, int); group[mt.ravel()] = np.repeat(g["triangle_group"][on], 3)
    idx, wq = four(mw); parts["muscle"] = part(g["rest0"].astype(float), g["rest1"].astype(float), mt, idx, wq, c=b64((group % 20) * 12, "u1"))

    pos, tri, joint, at = [], [], [], 0
    hind, front = [json.loads((rm.ASSETS / f"anatomy/{n}.json").read_text("utf8")) for n in ("horse", "horse_body")]
    have = {x["id"] for x in front["bones"]}; bones = am.build(rig, front) + am.build(rig, {**hind, "bones": [x for x in hind["bones"] if x["id"] not in have]})
    extra = [x for x in hind["muscle_structure"]["axial_bones"] if x["id"] not in have]
    bones += [x for x in am.build_structure_bones(rig, {**hind, "muscle_structure": {"bone_ids": [], "axial_bones": extra}})]
    for bone in bones:
        pos.append(bone["points"]); tri.append(bone["triangles"] + at); joint += [bone["joint"]] * len(bone["points"]); at += len(bone["points"])
    pos, tri, joint = np.vstack(pos), np.vstack(tri), np.array(joint)
    for name, q, tr, ww in (("skin", p, t, w), ("fascia", p, t, w), ("muscle", g["rest0"].astype(float), mt, mw)):
        parts[name]["s"] = b64(ss.flesh(q, tr, pos, ww, rig.names), "<f4")
        # Four compact anatomical fields; only coefficients change per frame.
        abdominal = ss.abdominal_basis(q,ww,rig.names,body,triangles=tr if name!="muscle" else None)
        if abdominal.shape != (len(q),4,3):raise ValueError("ÖNB-1 basis shape")
        parts[name]["abd"] = [b64(abdominal[:,i],"<f4") for i in range(4)]
    one = lambda j: (np.c_[j, 0 * j, 0 * j, 0 * j], np.c_[0 * j + 255, 0 * j, 0 * j, 0 * j])
    parts["bone"] = part(pos, pos, tri, *one(joint))
    c, r = np.array(body["eye"]["center"]), body["eye"]["radius"]; e = bc.ball(c, r); ep = np.asarray(e[0]); et = np.array([(f[0], f[i], f[i + 1]) for f in e[1] for i in range(1, len(f) - 1)])
    if np.einsum("ij,ij->i", normals(ep, et), ep - c).mean() < 0:
        et = et[:, ::-1]
    parts["eye"] = part(np.vstack([ep, ep * [-1, 1, 1]]), np.vstack([ep, ep * [-1, 1, 1]]), np.vstack([et, et[:, ::-1] + len(ep)]),
                        *one(np.repeat([rig.names.index("left_eye"), rig.names.index("right_eye")], len(ep))))

    parts["hair"] = hair(rig, p, t, body)
    clips = {}; authored_actions = ra.actions(rig)
    for name, clip in bv.clips(rig).items():
        mats = np.array([bv.matrices(rig, f) for f in clip["frames"]]); tips = np.array([[f[0][f"{s}_{l}.tip"][1] for l in ("front", "hind") for s in ("left", "right")] for f in clip["frames"]])
        load = np.clip(1 - (tips - tips.min()) / .05, 0, 1)
        for _ in range(3):
            load = (np.roll(load, 1, 0) + 2 * load + np.roll(load, -1, 0)) / 4
        # Optional visual-only channels authored in the same action data.
        # Simulation does not run in the browser; small presentation effects
        # are layered on the transported offline endpoints.
        act = authored_actions.get(name)
        ts = np.linspace(0,clip["seconds"],len(mats))
        fx = [[float(np.clip(act.get(k,float(t)),0,1)) if act is not None and k in act.c else 0.0
               for k in ("breath","twitch","nostril")] for t in ts]
        loop = bool(clip["loop"] or (name=="idle" and np.max(abs(mats[-1]-mats[0]))<1e-4))
        # A loop's final endpoint duplicates its first keyframe. Remove it only
        # when idle actually closes within the stated tolerance (0.1mm matrix translation).
        if name=="idle" and np.max(abs(mats[-1]-mats[0]))<1e-4 and len(mats)>1:
            mats=mats[:-1]; load=load[:-1]; fx=fx[:-1]
        breath_cfg=body["abdominal_motion"]; independent_hz=0.0 if name in ("gallop","sprint") else breath_cfg["idle_breath_hz" if name=="idle" else "walk_breath_hz"]
        clips[name] = dict(breath_hz=independent_hz, breath_m=breath_cfg["breath_m"], s=clip["seconds"], v=clip["stride"] / clip["seconds"], loop=loop, f=len(mats), m=b64(mats, "<f4"), e=np.round(load,2).tolist(),fx=fx,q=np.round(ss.swing(clip,body=body),4)[:len(mats)].tolist(), abd=np.round(ss.abdominal_channels(clip,body,rig,name),6)[:len(mats)].tolist())
    data = json.dumps(dict(joints=len(rig.names), parts=parts, clips=clips)); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(pathlib.Path(__file__).with_suffix(".html").read_text("utf8").replace("/*DATA*/null", data), "utf8")
    print("skin", len(p), "muscle tris", n, "bone tris", len(tri), "clips", {k: v["f"] for k, v in clips.items()}, "MB", round(out.stat().st_size / 1e6, 1))


if __name__ == "__main__":
    main()
