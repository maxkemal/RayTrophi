
"""KAVAL-1 offline rest-weight and isolated 100-degree wrist/hock challenge.

The wrist ROI is fixed in the rest frame: the authored band plus 5% of the
cannon at either end. Cap its actual oriented triangle boundaries to measure
local enclosed volume, not whole-body volume. Signed normal tests use the
weighted rigid transform of the reference normal, so a rigid turn isn't a flip.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "character"))
import body_cage as bc
import rig_motion as rm
import rig_actions as ra


def volume(p, tri):
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def capped_volume(p, tri):
    edges = {}
    for a, b, c in tri:
        for i, j in ((a, b), (b, c), (c, a)):
            key = (min(i, j), max(i, j))
            edges[key] = None if key in edges else (i, j)
    boundary = [e for e in edges.values() if e is not None]
    adjacency = defaultdict(set)
    for i, j in boundary:
        adjacency[i].add(j)
        adjacency[j].add(i)
    unseen = set(adjacency)
    centers, cap = [], []
    while unseen:
        todo = [unseen.pop()]
        ids = set(todo)
        while todo:
            for j in adjacency[todo.pop()]:
                if j in unseen:
                    unseen.remove(j)
                    ids.add(j)
                    todo.append(j)
        centers.append(p[sorted(ids)].mean(0))
        idx = len(p) + len(centers) - 1
        cap.extend((j, i, idx) for i, j in boundary if i in ids)
    if not cap:
        return volume(p, tri), 0
    return volume(np.vstack((p, centers)), np.vstack((tri, cap))), len(centers)


def intersections(points, tri):
    """Non-adjacent local triangle pairs with strict edge/face crossings.
    Coplanar overlap is not counted by this Moller-Trumbore check.
    """
    p = points[tri]
    lo, hi = p.min(1), p.max(1)
    i, j = np.where(np.all(lo[:, None] <= hi[None, :] + 1e-10, 2)
                    & np.all(hi[:, None] >= lo[None, :] - 1e-10, 2))
    keep = i < j
    i, j = i[keep], j[keep]
    keep = ~np.any(tri[i, :, None] == tri[j, None, :], axis=(1, 2))
    a, b = p[i[keep]], p[j[keep]]
    hit = np.zeros(len(a), bool)
    for x, y in ((a, b), (b, a)):
        e1, e2 = y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]
        for k in range(3):
            d = x[:, (k + 1) % 3] - x[:, k]
            h = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, h)
            valid = abs(det) > 1e-14
            inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
            s = x[:, k] - y[:, 0]
            u = np.einsum("ij,ij->i", s, h) * inv
            q = np.cross(s, e1)
            v = np.einsum("ij,ij->i", d, q) * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
            hit |= valid & (u > 1e-8) & (v > 1e-8) & (u+v < 1-1e-8) & (t > 1e-8) & (t < 1-1e-8)
    return int(hit.sum())


def measure(rig, points, weights, faces, limb, config, crossing=False):
    ids = [rig.names.index(f"{limb}.{n}") for n in ("lower", "wrist", "toe", "tip")]
    R = np.array([rig.rest[rig.names[k]] for k in ids])
    length = np.linalg.norm(np.diff(R, axis=0), axis=1)
    axis = (R[2] - R[1]) / length[1]
    t = (points - R[1]) @ axis / length[1]
    own = weights[:, ids].sum(1) > .98
    middle = own & (t >= .2) & (t <= .8)
    hind = "hind" in limb
    band = config["hind" if hind else "front"]
    tri = np.vstack((faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]))
    in_band = own[tri].all(1) & (t[tri].mean(1) >= -band[0] * length[0] / length[1] - .05) & (t[tri].mean(1) <= band[1] + .05)
    tr = tri[in_band]
    # At isolated wrist flexion all distal joints have the same rigid turn.
    # This is exact LBS, with everything else fixed in the rest pose.
    h = weights[:, ids[1:]].sum(1)
    turn = rm.pitch(-100 if hind else 100)
    q = points + h[:, None] * ((points - R[1]) @ turn.T - (points - R[1]))
    rest, now = points[tr], q[tr]
    n0 = np.cross(rest[:, 1] - rest[:, 0], rest[:, 2] - rest[:, 0])
    n1 = np.cross(now[:, 1] - now[:, 0], now[:, 2] - now[:, 0])
    share = h[tr].mean(1)[:, None]
    expected = (1-share)*n0 + share*(n0 @ turn.T)
    inv = (np.einsum("ij,ij->i", n1, expected) <= 0).sum()
    v0, c0 = capped_volume(points, tr)
    v1, c1 = capped_volume(q, tr)
    out = dict(mid_vertices=int(middle.sum()), rigid_vertices=int((weights[middle, ids[1]] > 1-1e-12).sum()),
               min_wrist=float(weights[middle, ids[1]].min(initial=1)), triangles=len(tr),
               flipped=int(inv), loss_pct=float((1-v1/v0)*100), boundary_loops=c0,
               posed_boundary_loops=c1, rest_litres=v0*1000)
    if hind:
        # Posterior hock skin; threshold scales with cannon length.
        heel = own & (abs(t) <= .128) & ((R[1, 2] - points[:, 2]) > .09*length[1])
        out["calcaneus_samples"] = int(heel.sum())
        out["calcaneus_wrist_min"] = float(weights[heel, ids[1]].min(initial=1))
        out["calcaneus_wrist_median"] = float(np.median(weights[heel, ids[1]])) if heel.any() else None
    if crossing:
        out["crossing_pairs"] = intersections(q, tr)
    return out


def tail_test():
    spec = json.loads((rm.ASSETS / "rigs/horse.json").read_text(encoding="utf8"))
    rig = rm.Rig(spec)
    act = ra.actions(rig)["rear"]
    # Reproduce the formerly inherited data by removing only the new optional channel.
    old = ra.Action(act.seconds, {k:v for k,v in act.c.items() if k!="tail_base"},
                    act.legs, act.phases, act.flight)
    frames0, frames1 = ra.solve(rig, old), ra.solve(rig, act)
    names = ["tail.1", "tail.2", "tail.3", "tail.4", "tail.tip"]
    peak = np.array([act.get("pitch", i/ra.FPS) < -40 for i in range(len(frames1))])
    def info(frames):
        p = np.array([[f["pos"][k] for k in names] for f in frames])
        d = np.diff(p, axis=1)
        tip = p[:, -1, 2] - p[:, 0, 2]
        return dict(tip_forward_max_mm=float(tip.max()*1000),
                    peak_tip_z_mm=[float(tip[peak].min()*1000),float(tip[peak].max()*1000)],
                    peak_segment_max_dy_mm=float(d[peak,:,1].max()*1000),
                    peak_segment_max_dz_mm=float(d[peak,:,2].max()*1000),
                    min_tail_y_mm=float(p[:,:,1].min()*1000))
    non = [k for k in rig.names if not k.startswith("tail")]
    position_equal = all(np.array_equal(a["pos"][k],b["pos"][k]) for a,b in zip(frames0,frames1) for k in non)
    rotation_equal = all(np.array_equal(a["world"][k],b["world"][k]) for a,b in zip(frames0,frames1) for k in non)
    return dict(before=info(frames0),after=info(frames1),non_tail_positions_bit_equal=position_equal,
                non_tail_rotations_bit_equal=rotation_equal)


def self_test():
    # Distinct triangles cross strictly through the interior, and a translated
    # copy does not. A rigid turn preserves closed volume and normal sign.
    p = np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.],
                  [-.1,-.1,-1.],[.2,-.1,1.],[.2,.5,1.]])
    tri = np.array([[0,1,2],[3,4,5]])
    assert intersections(p,tri) == 1
    p[3:,2] += 3
    assert intersections(p,tri) == 0
    v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces = np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    vol, loops = capped_volume(v,faces)
    moved = v @ rm.pitch(100).T + [2.,3.,4.]
    assert loops == 0 and abs(vol-1/6)<1e-12
    assert abs(capped_volume(moved,faces)[0]-vol)<1e-12
    n = np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]])
    normal = np.cross(moved[faces[:,1]]-moved[faces[:,0]],moved[faces[:,2]]-moved[faces[:,0]])
    assert (np.einsum("ij,ij->i",normal,n@rm.pitch(100).T)>0).all()
    print("PASS joint measure self-test (true crossing, separated, rigid volume/orientation)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    start = time.monotonic()
    report = {}
    gate_fail = []
    for path in sorted((rm.ASSETS / "bodies").glob("*.json")):
        body = json.loads(path.read_text(encoding="utf8"))
        if body.get("format") != "raytrophi.body" or body.get("plan") != "quadruped":
            continue
        rig = rm.Rig(json.loads((rm.ASSETS / "rigs" / (body["rig"]+".json")).read_text(encoding="utf8")))
        cfg = body["joint_band"]
        old = {k:v for k,v in body.items() if k!="joint_band"}
        candidate = {**body, "joint_band": {**cfg, "enabled": True}}
        m0, m1 = bc.make(rig, old), bc.make(rig, candidate)
        current_equal = None
        if not cfg["enabled"]:
            enabled = bc.make(rig, body)
            current_equal = all(np.array_equal(m0[key],enabled[key]) for key in ("points","faces","weights"))
            assert current_equal
        p, w, f = m1["points"], m1["weights"], np.asarray(m1["faces"])
        assert np.array_equal(m0["points"],p) and np.array_equal(m0["faces"],f)
        assert np.isfinite(w).all() and (w >= 0).all()
        assert np.max(abs(w.sum(1)-1)) < 1e-12 and (w>0).sum(1).max() <= 4
        idempotence = float(np.max(abs(w-bc.tight_joints(rig,p,w,candidate))))
        # Reapplying to top-four values may differ at the .98 eligibility edge;
        # the core raw-weight step is idempotent, inspect/report the real output.
        species = body["id"]
        out = dict(active=cfg["enabled"],disabled_default_bit_equal=current_equal,vertices=len(p),changed_vertices=int(np.any(w!=m0["weights"],axis=1).sum()),
                   geometry_bit_equal=True, reapply_delta=idempotence, legs={})
        for limb in rm.LEGS:
            x = measure(rig,p,m0["weights"],f,limb,cfg,species=="horse")
            y = measure(rig,p,w,f,limb,cfg,species=="horse")
            out["legs"][limb] = dict(before=x,after=y)
            if y["flipped"] or y["loss_pct"] > 15 or y.get("crossing_pairs",0):
                gate_fail.append(species+"/"+limb)
            if species == "horse" and y["rigid_vertices"] != y["mid_vertices"]:
                gate_fail.append("horse/"+limb+"/rigidity")
        report[species] = out
        print(species, "v",len(p), "rigid", [f"{v['after']['rigid_vertices']}/{v['after']['mid_vertices']}" for v in out["legs"].values()],
              "flip", [f"{v['before']['flipped']}->{v['after']['flipped']}" for v in out["legs"].values()],
              "loss", [round(v["after"]["loss_pct"],2) for v in out["legs"].values()],
              "reapply",idempotence, flush=True)
    tail = tail_test()
    assert tail["non_tail_positions_bit_equal"] and tail["non_tail_rotations_bit_equal"]
    assert tail["after"]["peak_segment_max_dz_mm"] < 0 and tail["after"]["peak_segment_max_dy_mm"] < 0
    elapsed = time.monotonic()-start
    result = dict(species=report,tail=tail,failed_100_degree=gate_fail,seconds=elapsed)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("rear PASS",tail,"elapsed",round(elapsed,2),flush=True)
    print("100-degree FAIL",len(gate_fail),"/",4*len(report),flush=True)
    raise SystemExit(1 if gate_fail else 0)


if __name__ == "__main__":
    main()
