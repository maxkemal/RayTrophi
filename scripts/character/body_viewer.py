"""Skins the body mesh with every gait and action, measures the deformation and writes a 3D viewer.

    python body_viewer.py BODY.json --out DIR [--stills]
"""
import argparse, base64, json, pathlib
import numpy as np
import body_cage as bc
import rig_actions as ra
import rig_motion as rm
from muscle_pose import MusclePose


class Recorder(rm.Rig):
    """Keeps the rotations of every solved pose; the gait code hands back positions only."""
    def __init__(self, spec):
        super().__init__(spec); self.log = {}

    def fk(self, local, root):
        pos, world = super().fk(local, root); self.log[id(pos)] = (pos, world); return pos, world


def clips(rig, selected=None):
    out = {}
    for name, gait in rig.motions["gaits"].items():
        if selected and name not in selected:
            continue
        rig.log = {}; poses = rm.measure(rig, gait, 48)[0]
        out[name] = dict(seconds=gait["seconds"], stride=gait["stride"], loop=True, frames=[rig.log[id(p)] for p in poses])
    for name, act in ra.actions(rig).items():
        if selected and name not in selected:
            continue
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
    ap.add_argument("--muscles", action="store_true", help="Use the rig's tissue profile")
    ap.add_argument("--legacy", action="store_true", help="Skip the horse corrective bake")
    ap.add_argument("--anatomy", action="store_true", help="Also export anatomy.html")
    ap.add_argument("--clips", nargs="+", help="Limit the preview to named clips")
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    body = json.loads(pathlib.Path(a.body).read_text(encoding="utf-8"))
    rig = Recorder(json.loads((rm.ASSETS / f"rigs/{body['rig']}.json").read_text(encoding="utf-8")))
    m = bc.make(rig, body); points, weights, quads = m["points"], m["weights"], np.array(m["faces"])
    muscles = None
    if a.muscles:
        path = rm.ASSETS / "tissues" / (body["rig"] + ".json")
        if not path.is_file():
            ap.error(f"No tissue profile: {path}")
        muscles = MusclePose(rig, body, m, json.loads(path.read_text(encoding="utf-8")))
    fit, skin_fx, relief = None, None, None
    if muscles and body["rig"] == "horse" and not a.legacy:
        try:
            from horse_correctives import HorseCorrectives
            from skin_effects import SkinEffects
        except ImportError as exc:
            ap.error(f"{exc}. Install scipy or use --legacy for the original viewer.")
        fit = HorseCorrectives(rig, m, muscles)
        skin_fx = SkinEffects(rig, body, m)
        from muscle_relief import build as build_relief
        relief = build_relief(rig, body, m, skin_fx)
    solved = clips(rig, a.clips)
    if a.clips and set(a.clips) - solved.keys():
        ap.error(f"Unknown clips: {sorted(set(a.clips) - solved.keys())}")
    rest, full = areas(points, quads), bc.volume(points, m["faces"]); report = {}
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    size = lambda q: np.einsum("ij,ij->i", q[tris[:, 0]], np.cross(q[tris[:, 1]], q[tris[:, 2]])).sum() / 6
    for name, clip in solved.items():
        volume, tight, low = [], (0, 0), 0
        corrections, bulges, ratios = [], [], []
        step = 1 if fit else max(1, len(clip["frames"]) // 16)
        for k in range(0, len(clip["frames"]), step):
            transform = matrices(rig, clip["frames"][k])
            if fit:
                old, base_q, delta, muscle = fit.solve(transform)
                q_a = base_q.copy()
                q_a[fit.ids] += delta + muscle
                if skin_fx:
                    # B = SkinEffects (rest space) -> LBS -> HorseCorrectives edge/volume ONLY (no old bulge)
                    q = skin(skin_fx.apply(transform), weights, transform)
                    q[fit.ids] += delta
                    ratios.append([round(100 * size(pose) / full, 2) for pose in (q_a, q)])
                else:
                    q = q_a
                    ratios.append([round(100 * size(pose) / full, 2) for pose in (old, q)])
                if not np.isfinite(q).all() or np.abs(delta).max() > .65:
                    raise ValueError(f"Invalid corrective in {name} frame {k}")
                corrections.append(np.rint(delta * 50000).astype("<i2"))
                bulges.append(np.rint(muscle * 5000).astype("i1"))
            else:
                q = skin(muscles.apply(transform) if muscles else points, weights, transform)
            r = areas(q, quads) / np.maximum(rest, 1e-9)
            volume.append(size(q) / full); tight = max(tight, (float((r[rest > 1e-7] < .3).mean()), k)); low = min(low, q[:, 1].min())
        if fit:
            clip["fit"] = dict(delta=pack(corrections, "<i2"), muscle=pack(bulges, "i1"),
                               volume=ratios)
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
            if name not in solved or frame >= len(solved[name]["frames"]):
                continue
            transform = matrices(rig, solved[name]["frames"][frame])
            source = P.copy()
            if muscles:
                source[:len(points)] = muscles.apply(transform)
            q = skin(source, W, transform)
            if fit:
                q[:len(points)] = fit.evaluate(transform)[1]
            bc.write_obj(out / f"pose_{name}_{frame}.obj", q, T.tolist())
    order = np.argsort(-W, axis=1)[:, :4]
    data = dict(e=pack(m["lines"], "u2"), p=pack(P, "f4"), n=pack(N, "f4"), c=pack(C, "f4"), t=pack(T, "u2"), j=pack(order, "u1"), w=pack(np.take_along_axis(W, order, 1), "f4"),
                bones=len(names), parents=[names.index(rig.parent[n]) if rig.parent[n] else -1 for n in names], rest=[round(float(x), 4) for n in names for x in rig.rest[n]],
                clips={k: dict(seconds=c["seconds"], stride=c["stride"], loop=c["loop"], count=len(c["frames"]), m=pack([matrices(rig, f) for f in c["frames"]], "f4")) for k, c in solved.items()})
    if muscles:
        active_pose = skin_fx if skin_fx else muscles
        if fit:
            data["patch"] = fit.ids.tolist()
            if skin_fx:
                data["skin_ab"] = True
            for name, clip in solved.items():
                data["clips"][name]["fit"] = clip["fit"]
        data["targets"] = [
            dict(label=t["label"], ids=t["ids"], dp=pack(t["dp"], "f4"), dn=pack(t["dn"], "f4"))
            for t in active_pose.targets()
        ]
        for name, clip in solved.items():
            data["clips"][name]["activity"] = [
                active_pose.coefficients(matrices(rig, frame)).round(6).tolist()
                for frame in clip["frames"]
            ]
        data["height"] = float(np.max(points[:, 1]))
        if relief is not None:
            from muscle_relief import weights as relief_weights, derivative_matrix
            selected = relief.selected
            remaining = np.ones(len(quads), dtype=bool)
            remaining[selected] = False
            # The base T starts with both triangle blocks, followed by eye/claw geometry.
            keep = np.r_[remaining, remaining, np.ones(len(T)-2*len(quads), dtype=bool)]
            faces = quads[selected]
            data["relief"] = dict(
                parent=pack(relief.parent, "u4"), bary=pack(relief.bary, "f4"),
                stencil_idx=pack(relief.stencil.indices, "u4"),
                stencil_ptr=pack(relief.stencil.indptr, "u4"),
                stencil_w=pack(relief.stencil.data, "f4"),
                grids=pack(relief.grids, "u4"), grid_size=relief.grids.shape[1],
                derivative=pack(derivative_matrix(), "f4"),
                fade=pack(relief.curve_fade, "f4"), coarse_quads=pack(quads, "u4"),
                dense_tri=pack(relief.tris, "u4"), rest_h=pack(relief.rest_h, "f4"),
                stress_h=pack(relief.stress_h, "f4"),
                dense_side=pack((relief.dense[:,0]<0).astype(np.float32), "f4"),
                game_corner=pack(faces, "u4"), game_uv=pack(relief.uv, "f4"),
                game_side=pack(np.repeat((points[faces,0].mean(axis=1)<0).astype(np.float32),4), "f4"),
                game_remaining=pack(T[keep], "u4"),
                extra_tri=pack(T[2*len(quads):], "u4"),
                normal_rest=pack(relief.rest_map, "u1"), normal_stress=pack(relief.stress_map, "u1"),
                atlas_size=int(relief.rest_map.shape[0]), coarse_vertices=len(points),
                dense_vertices=len(relief.dense))
            for name, clip in solved.items():
                data["clips"][name]["relief_weight"] = [
                    relief_weights(rig, matrices(rig, f)).round(6).tolist()
                    for f in clip["frames"]]

    page = pathlib.Path(__file__).with_name("body_viewer.html").read_text(encoding="utf-8")
    (out / "viewer.html").write_text(page.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    if a.anatomy:
        import anatomy_mesh
        path = rm.ASSETS / "anatomy" / (body["rig"] + ".json")
        if not path.is_file():
            ap.error(f"No anatomy profile for {body['rig']}")
        profile = json.loads(path.read_text(encoding="utf-8"))
        if profile["rig"] != body["rig"]:
            ap.error("Anatomy profile and body rig differ")
        clip_mats = {
            name: [matrices(rig, frame) for frame in clip["frames"]]
            for name, clip in solved.items()
        }
        data["anatomy"] = anatomy_mesh.package(rig, profile, clips=clip_mats)
        template = pathlib.Path(__file__).with_name("anatomy_viewer.html").read_text(encoding="utf8")
        payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        (out / "anatomy.html").write_text(template.replace("/*DATA*/null", payload), encoding="utf8")


if __name__ == "__main__":
    main()
