"""KAS-2 offline full-horse skin/fat/binding solve on pinned KAT-2B fields."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/character"))
sys.path.insert(0,str(ROOT/"scripts/test"))
import muscle_skin_layer as sl
import muscle_layer as ml
import body_viewer as bv
import rig_motion as rm
import body_cage as bc
from check_muscle_structure import InsideIndex
import check_skin_topology as ag


def gates(m):
    return [name for ok,name in [
        (m["support_inside_vertices"]==0,"skin enters shared support"),
        (m["support_column_inside"]==0,"skin column crosses support"),
        (m["max_bone_slide_mm"]<=3.0001,"bone tether slide"),
        (m["strain_p95_pct"]<=20.,"strain P95"),
        (m["fat_volume_error_pct"]<=3.,"fat volume"),
        (m["skin_thickness_error_mm"]<=1e-5,"fixed skin thickness"),
        (m["bone_penetration_mm"]<=1.,"outer bone penetration"),
        (m["max_displacement_mm"]<=20.0001,"20mm pose correction"),
        (m["muscle_displacement_mm"]<=20.0001,"20mm frozen muscle"),
        (m["new_flips"]==0 and m["transported_flips"]==0,"inverted triangle"),
        (m["new_sharp_edges"]==0,"new >25deg edge"),
        (m["fat_thickness_min_mm"]>=0.,"fat thickness nonnegative"),
        (m["bound_difference_mm"]>.05,"bindings effective"),
        (m["elapsed_s"]<=10.,"pose runtime")
    ] if not ok]


def self_test():
    p=np.array([[0.,.30,0],[1,.30,0],[1,1.,0],[0,1.,0]])
    t=np.array([[0,1,2],[0,2,3]])
    R=np.tile([0,0,.006],(4,1));K=np.tile([0,0,.017],(4,1))
    f=ml.FrozenBulge(p,t,R,K)
    a=f.displacement(0);b=f.displacement(.25);c=f.displacement(1)
    assert np.array_equal(a[:2],c[:2])
    assert np.all(np.linalg.norm(a,axis=1)<=np.linalg.norm(b,axis=1))
    assert np.all(np.linalg.norm(b,axis=1)<=np.linalg.norm(c,axis=1))
    assert np.linalg.norm(c,axis=1).max()<=.02
    from check_skin_topology import measures
    good=dict(support_inside_vertices=0,support_column_inside=0,max_bone_slide_mm=2.,strain_p95_pct=10.,
        fat_volume_error_pct=1.,skin_thickness_error_mm=0.,bone_penetration_mm=0.,
        max_displacement_mm=20.,muscle_displacement_mm=19.,new_flips=0,transported_flips=0,
        new_sharp_edges=0,fat_thickness_min_mm=1.,bound_difference_mm=.5,elapsed_s=5.)
    assert not gates(good)
    for k,v in dict(support_inside_vertices=1,support_column_inside=1,max_bone_slide_mm=3.1,
        strain_p95_pct=20.1,fat_volume_error_pct=3.1,skin_thickness_error_mm=.1,bone_penetration_mm=1.1,
        max_displacement_mm=20.1,muscle_displacement_mm=20.1,new_flips=1,transported_flips=1,
        new_sharp_edges=1,fat_thickness_min_mm=-.1,bound_difference_mm=0.,elapsed_s=11.).items():
        assert gates({**good,k:v}),k
    print("PASS KAS-2 self-test: frozen monotonic mix, fixed distal field, soft cap and 15 fault injections")


def poses(rig):
    identity=np.repeat(np.c_[np.eye(3),np.zeros(3)][None],len(rig.names),axis=0)
    yield "rest",identity,.25,0
    clips=bv.clips(rig,["walk","gallop","graze"])
    for name,k,e in (("walk",12,.35),("gallop",22,.85),("graze",None,.25)):
        frames=clips[name]["frames"]
        if k is None:k=int(np.argmin([f[0]["head"][1] for f in frames]))
        yield name,bv.matrices(rig,frames[k]),e,k


def actual_penetration(solver,prepared,results):
    # Exact ray-parity on actual emitted unified support triangles; one
    # acceleration structure, both skin variants. Vertices are definitive
    # for the requested skin-to-support vertex gate.
    support=prepared["support"]
    index=InsideIndex(support,solver.tri)
    pts=np.vstack([r["points"] for r in results])
    inside=index.inside(pts)
    for i,r in enumerate(results):
        r["metric"]["support_inside_vertices"]=int(inside[i*len(support):(i+1)*len(support)].sum())
        r["metric"]["support_inside_sample_vertices"]=len(support)


def game_bake(solver,prepared,skin):
    # Offline sampled corrective and normal at CC descendants of original
    # game vertices. Game vertex count/topology unchanged.
    n=len(solver.model.map.p)
    base=bv.skin(solver.model.map.p,solver.model.mesh["weights"],prepared["mat"])
    delta=skin[:n]-prepared["base"][:n]
    normal=bc.normals(skin,solver.q)[:n]
    return base+delta,delta,normal


def run(base,source,out,only=None,viewer=None):
    start=time.perf_counter()
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text("utf8"))
    with np.load(base,allow_pickle=False) as z:mesh=dict(points=z["points"].astype(float),faces=z["faces"],weights=z["weights"].astype(float))
    filehash=hashlib.sha256(Path(source).read_bytes()).hexdigest()
    with np.load(source,allow_pickle=False) as z:frozen={k:z[k] for k in z.files}
    model=ml.CurveMuscleLayer(rig,body,mesh);solver=sl.SkinLayer(model,frozen)
    setup=time.perf_counter()-start
    print("KAS2 setup",round(setup,3),"s","dense",len(solver.p),"fat cm3",solver.reference_fat_volume*1e6,flush=True)
    arrays={};layers={};measure={};game={};t=solver.tri.astype(np.int32)
    coarse_q=model.map.q
    rnorm,_,_,_=ag.measures(model.map.p[coarse_q])
    for name,mat,e,frame in poses(rig):
        if only and name!=only:continue
        t0=time.perf_counter()
        prep=solver.prepare(mat,e)
        unbound=solver.solve(prep,False);bound=solver.solve(prep,True)
        print("KAS2 solved",name,"in",round(time.perf_counter()-t0,3),"sec",flush=True)
        actual_penetration(solver,prep,[unbound,bound])
        diff=np.linalg.norm(bound["points"]-unbound["points"],axis=1)
        elapsed=time.perf_counter()-t0
        for tag,r in (("unbound",unbound),("bound",bound)):
            r["metric"].update(bound_difference_mm=float(diff.max()*1000),
                bound_difference_p95_mm=float(np.percentile(diff,95)*1000),elapsed_s=elapsed)
            arrays[name+"_"+tag+"_points"]=r["points"].astype(np.float32)
            layers[name+"_"+tag+"_fat_outer"]=r["fat_outer"].astype(np.float32)
            layers[name+"_"+tag+"_fat_thickness"]=r["fat_thickness"].astype(np.float32)
            # Independent signed volume on the exact exported float32 meshes.
            ev=sl.layer_volume(prep["support"].astype(float),r["fat_outer"].astype(float),solver.tri)
            r["metric"]["export_fat_volume_error_pct"]=abs(ev/solver.reference_fat_volume-1)*100
            g,delta,norm=game_bake(solver,prep,r["points"])
            game[name+"_"+tag+"_points"]=g.astype(np.float32)
            game[name+"_"+tag+"_delta"]=delta.astype(np.float32)
            game[name+"_"+tag+"_normals"]=norm.astype(np.float32)
            _,corners,_,ang=ag.measures(g[coarse_q])
            wf=model.mesh["weights"][coarse_q].mean(1)
            rot=(wf@mat[:,:,:3].reshape(len(mat),9)).reshape(-1,3,3)
            ex=np.einsum("nij,nj->ni",rot,rnorm)
            flips=np.any(np.einsum("nki,ni->nk",corners,ex)>=-1e-14,axis=1)
            r["metric"]["game_min_angle_deg"]=float(ang.min());r["metric"]["game_inverted_quads"]=int(flips.sum())
            r["metric"]["selected_AG1_angle_gate"]=bool(ang.min()>=(20 if name=="rest" else 8) and not flips.any())
            r["metric"]["failures"]=gates(r["metric"])
        arrays[name+"_base_points"]=prep["base"].astype(np.float32)
        arrays[name+"_triangles"]=t
        layers[name+"_support"]=prep["support"].astype(np.float32)
        layers[name+"_matrices"]=mat
        measure[name]=dict(effort=e,frame_index=frame,elapsed_s=elapsed,
                           unbound=unbound["metric"],bound=bound["metric"])
        print("METRIC",name,json.dumps(measure[name]),flush=True)
    # Explicit selected-pose measurements; full AĞ-1 suite is separate and
    # does not inherit a PASS from only these four baked cases.
    maps=solver.maps
    measures=dict(setup_s=setup,total_s=time.perf_counter()-start,
        frozen_source_unchanged=hashlib.sha256(Path(source).read_bytes()).hexdigest()==filehash,
        dense_vertices=len(solver.p),dense_triangles=len(t),game_vertices=len(model.map.p),
        game_quads=len(coarse_q),tissues=dict(
            skin_mm=[float(maps["skin"].min()*1000),float(maps["skin"].max()*1000)],
            fat_mm=[float(maps["fat"].min()*1000),float(maps["fat"].max()*1000)],
            bind=[float(maps["bind"].min()),float(maps["bind"].max())],
            slide_mm=[float(maps["slide"].min()*1000),float(maps["slide"].max()*1000)],
            mirror_max=float(np.max(abs(maps["values"]-maps["values"][maps["mirror"]]))),
            bone_anchor_vertices=int(maps["bone_anchor"].sum())),poses=measure)
    if out:
        out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out,**arrays)
        np.savez_compressed(out.with_name("kas2_geometry.npz"),triangles=t,skin_thickness=maps["skin"].astype(np.float32),
            reference_fat_volume=solver.reference_fat_volume,bind=maps["bind"].astype(np.float32),
            slide=maps["slide"].astype(np.float32),bone_anchor=maps["bone_anchor"],**layers)
        np.savez_compressed(out.with_name("kas2_game_bake.npz"),quads=coarse_q.astype(np.int32),**game)
        out.with_name("measured.json").write_text(json.dumps(measures,indent=2),encoding="utf8")
    if viewer:
        arr=dict(rest_base_points=solver.p.astype(np.float32),rest_triangles=t)
        for e in (0,1):
            started=time.perf_counter()
            prepared=solver.prepare(model.identity,float(e))
            result=solver.solve(prepared,True)
            arr["rest_effort"+str(e)+"_points"]=result["points"].astype(np.float32)
            arr["rest_support"+str(e)+"_points"]=prepared["support"].astype(np.float32)
            print("VIEWER",e,"sec",time.perf_counter()-started,flush=True)
        np.savez_compressed(viewer,**arr)
        print("KAS2 viewer endpoint",str(viewer),flush=True)
    fail={name:items["bound"]["failures"] for name,items in measure.items() if items["bound"]["failures"]}
    print("KAS2","PASS" if not fail else "FAIL",json.dumps(fail),flush=True)
    return int(bool(fail))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,default=ROOT/"docs/dev/.captures/kat2_layer_review/base_fixed.npz")
    ap.add_argument("--frozen",type=Path,default=ROOT/"docs/dev/.captures/kat2b_review/layer_compare.npz")
    ap.add_argument("--out",type=Path,default=ROOT/"docs/dev/.captures/kas2_review/kas2_compare.npz")
    ap.add_argument("--only",choices=["rest","walk","gallop","graze"])
    ap.add_argument("--self-test",action="store_true");ap.add_argument("--viewer",type=Path)
    a=ap.parse_args()
    if a.self_test:self_test()
    else:raise SystemExit(run(a.base,a.frozen,a.out,a.only,a.viewer))
