"""D-1L dense source / baked game normals acceptance."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/character"))
import body_cage as bc
import body_viewer as bv
import rig_motion as rm
import muscle_relief as mr


def gates(m):
    failures=[]
    for predicate,name in [
        (m["rest_mm"]<=1.5+1e-5,"rest depth"),
        (m["stress_mm"]<=4+1e-5,"stress depth"),
        (m["stress_mm"]>m["rest_mm"]+.25,"stress not deeper"),
        (m["nonzero"]>100,"flat relief"),
        (15<=m["width_mm"]<=25,"groove width"),
        (m["cracked"]==0 and m["transition_mm"]<1e-6,"cracked seam"),
        (m["mirror_mm"]<1e-5 and m["mirror_geometry_mm"]<1e-5,"mirror"),
        (m["weight_sum_error"]<1e-8,"skin weights"),
        (m["rest_weight"]==0 and m["weight_min"]>=0 and m["weight_max"]<=1,"driver rest/range"),
        (m["weight_step"]<.2,"neighbor-frame weight jump"),
        (m["normal_mean_deg"]<=5,"normal error"),
        (m["all_muscles"] and m["required_pairs"],"missing muscle boundary"),
        (m["ridge_mm"]>0.1,"missing tendon ridge"),
        (m["elapsed"]<=30,"runtime"),
        (m["curve_normal_p95"]<=1,"curved normal P95"),
        (m["path_turn_p95"]<=25,"path turn P95"),
        (m["legacy_curve_normal_p95"]>1,"legacy normal false pass"),
        (m["legacy_path_turn_p95"]>25,"legacy path false pass"),
        (m["coarse_shift_mm"]<=1+1e-8,"coarse corner shift"),
        (m["shape_error"]<1e-10 and m["curve_sample_count"]>100,"CC shape transport / coverage"),
        (m["edge_relief_error"]<1e-9,"edge fade"),
    ]:
        if not predicate:failures.append(name)
    return failures


def self_test():
    good=dict(rest_mm=1.4,stress_mm=3.5,nonzero=200,width_mm=20,cracked=0,
              transition_mm=0,mirror_mm=0,mirror_geometry_mm=0,weight_sum_error=0,
              rest_weight=0,weight_min=0,weight_max=.8,weight_step=.05,
              normal_mean_deg=1,all_muscles=True,required_pairs=True,ridge_mm=.5,elapsed=20,curve_normal_p95=.5,path_turn_p95=20,legacy_curve_normal_p95=3,legacy_path_turn_p95=40,coarse_shift_mm=0,edge_relief_error=0,shape_error=0,curve_sample_count=1000)
    assert not gates(good)
    for key,bad in dict(rest_mm=1.6,stress_mm=4.1,nonzero=0,width_mm=30,
        cracked=1,transition_mm=.01,mirror_mm=.01,mirror_geometry_mm=.02,
        weight_sum_error=.2,rest_weight=.1,weight_step=.25,normal_mean_deg=6,
        all_muscles=False,required_pairs=False,ridge_mm=0,elapsed=31,curve_normal_p95=1.1,path_turn_p95=26,legacy_curve_normal_p95=.8,legacy_path_turn_p95=24,coarse_shift_mm=1.1,edge_relief_error=.1,shape_error=1e-5,curve_sample_count=0).items():
        assert gates({**good,key:bad}),key
    # Subdivide one of two neighbors and confirm the shared segments exist once
    # on each side (not T-junctions). Actual closed-body topology checked below.
    pts=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,0,0],[2,1,0]],float)
    faces=np.array([[0,1,2,3],[1,4,5,2]])
    d,p,w,tris,grids,trans=mr.subdivide(pts,faces,np.array([True,False]))
    seam=grids[0,:,-1]
    edges=np.sort(np.vstack((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]])),axis=1)
    for a,b in zip(seam[:-1],seam[1:]):
        assert ((edges==sorted((a,b))).all(axis=1)).sum()==2
    assert mr.strength_from_angles([0,0,0])==0
    assert mr.strength_from_angles([80,75,105])<=1
    print("PASS D-1M self-test: rejected gates and conforming edge split")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--self-test",action="store_true");args=ap.parse_args()
    if args.self_test:self_test();return 0
    t=time.perf_counter()
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text(encoding="utf8"))
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text(encoding="utf8")))
    mesh=bc.make(rig,body)
    r=mr.build(rig,body,mesh)
    edges=np.sort(np.vstack((r.tris[:,[0,1]],r.tris[:,[1,2]],r.tris[:,[2,0]])),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    mirrored=r.dense.copy();mirrored[:,0]*=-1
    dd,ids=cKDTree(r.dense).query(mirrored)
    identity=np.array([np.c_[np.eye(3),np.zeros(3)] for _ in rig.names])
    sequences=[];steps=[]
    for name,clip in bv.clips(rig,["gallop","sprint","kick"]).items():
        w=np.array([mr.weights(rig,bv.matrices(rig,f)) for f in clip["frames"]])
        sequences.extend(w.ravel());dw=np.diff(w,axis=0)
        if clip["loop"]:dw=np.vstack((dw,w[0]-w[-1]))
        steps.append(np.abs(dw).max())
    errors=mr.sample_normal_error(mesh,r)
    pair_ids={frozenset(k) for k,v in r.pairs.items() if v>0}
    found=set().union(*pair_ids)
    needed=(frozenset(("biceps_femoris","semitendinosus")) in pair_ids and
            any(frozenset((g,"biceps_femoris")) in pair_ids
                for g in ("gluteus_medius","gluteus_superficialis")))
    # Measure the distance-to-boundary half-depth profile on the actual dense
    # source. Pick full-strength groove samples, no tendon overlap.
    full=(r.ridge<.01)&(r.rest_h < -1.35e-3)
    near=(r.ridge<.01)&(r.rest_h<-.68e-3)&(r.rest_h>-.82e-3)
    width_mm=2000*float(np.median(r.boundary_distance[near])) if full.any() and near.any() else 0.
    # Independent envelope check for the geometric and normal collar.
    collar=mr.smooth(0,.060,r.edge_distance)
    edge_error=float(max(np.abs(r.curve_fade-collar)[r.grids.ravel()].max(),
                         np.abs(r.rest_h[r.transition]).max(),np.abs(r.stress_h[r.transition]).max(),
                         np.abs(r.rest_normal[r.transition]-r.base_normal[r.transition]).max()))
    m=dict(curve_normal_p95=r.curve_normal_p95,path_turn_p95=r.path_turn_p95,
           shape_error=r.shape_error,curve_sample_count=r.curve_sample_count,
           legacy_curve_normal_p95=r.legacy_curve_normal_p95,legacy_path_turn_p95=r.legacy_path_turn_p95,
           coarse_shift_mm=1000*float(np.linalg.norm(r.dense[:len(mesh["points"])]-mesh["points"],axis=1).max()),
           edge_relief_error=edge_error,rest_mm=1000*float(np.abs(r.rest_h).max()),stress_mm=1000*float(np.abs(r.stress_h).max()),
           nonzero=int(np.count_nonzero(np.abs(r.rest_h)>1e-5)),width_mm=width_mm,
           cracked=int((counts!=2).sum()),transition_mm=1000*float(np.abs(r.stress_h[r.transition]).max()),
           mirror_mm=1000*float(max(np.abs(r.rest_h-r.rest_h[ids]).max(),np.abs(r.stress_h-r.stress_h[ids]).max())),
           mirror_geometry_mm=1000*float(dd.max()),weight_sum_error=float(np.abs(r.skin_weights.sum(axis=1)-1).max()),
           rest_weight=float(mr.weights(rig,identity).max()),weight_min=float(min(sequences)),weight_max=float(max(sequences)),
           weight_step=float(max(steps)),normal_mean_deg=float(errors.mean()),all_muscles=set(mr.HORSE_REAR.muscles)<=found,
           required_pairs=needed,ridge_mm=1000*float(r.rest_h.max()),elapsed=time.perf_counter()-t)
    print("coarse/dense",len(mesh["points"]),len(r.dense),"selected quads",len(r.selected),
          "atlas",r.rest_map.shape,"normal p95/max",np.percentile(errors,95),errors.max(),
          "over5deg %",100*(errors>5).mean(),"pairs",r.pairs)
    print(json.dumps(m,indent=1))
    f=gates(m)
    print("PASS D-1M" if not f else "FAIL D-1M: "+", ".join(f))
    return int(bool(f))


if __name__=="__main__":raise SystemExit(main())

