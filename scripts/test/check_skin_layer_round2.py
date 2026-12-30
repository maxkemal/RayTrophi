"""KAS-2 second turn on exact ÖNB-1/KAVAL-1/GÖZ-1 source.

Actual emitted skin/support triangles, inside-only exact nearest P99,
reverse containment, signed winding diagnostics and actual bone form
vertex + triangle centroid. No alternative geometry fit.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/character"))
sys.path.insert(0,str(ROOT/"scripts/test"))
import muscle_skin_layer as sl
import muscle_layer as ml
import body_viewer as bv
import rig_motion as rm
import body_cage as bc
import skin_contact as sc
import check_skin_topology as ag
from check_skin_layer import poses,game_bake


def gates(m):
    return [name for ok,name in [
        (m["support_p99_mm"]<=2.0001,"actual inside-only P99 >2mm"),
        (m["bone_vertex_centroid_mm"]<=3.0001,"outer bone vertex+centroid >3mm"),
        (m["strain_p95_pct"]<=30.,"strain P95 >30%"),
        (m["export_fat_volume_error_pct"]<=3.,"fat volume >3%"),
        (m["max_bone_slide_mm"]<=3.0001,"bone slide >3mm"),
        (m["protected_eye_displacement_mm"]==0.,"GÖZ-1 moving"),
        (m["max_displacement_mm"]<=20.0001,"correction >20mm"),
        (m["skin_thickness_error_mm"]<=1e-5,"fixed skin thickness"),
        (m["bound_difference_mm"]>.05,"bindings ineffective"),
        (m["solve_seconds"]<=10.,"pose >10sec")
    ] if not ok]


def self_test():
    p=np.array([[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1],[-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]],float)
    q=np.array([[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    t=ml.triangulate(q)
    if sl.signed_volume(p,t)<0:t=t[:,::-1]
    shape=sc.ContactSurface(p,t)
    z=np.array([[0.,0.,0.],[.99,.2,.3],[1.1,0,0],[-.2,.4,.3]])
    w=shape.cross.winding(z);dist=shape.nearest.query(z)["distance"]
    assert np.array_equal(w,[1,1,0,1]),w
    assert np.allclose(dist,[1.,.01,.1,.6])
    good=dict(support_p99_mm=1.8,bone_vertex_centroid_mm=2.7,strain_p95_pct=28,
            export_fat_volume_error_pct=1.2,max_bone_slide_mm=2.5,
            protected_eye_displacement_mm=0.,max_displacement_mm=19,
            skin_thickness_error_mm=0.,bound_difference_mm=.5,solve_seconds=8.)
    assert not gates(good)
    for k,v in dict(support_p99_mm=2.1,bone_vertex_centroid_mm=3.1,strain_p95_pct=30.1,
            export_fat_volume_error_pct=3.1,max_bone_slide_mm=3.1,protected_eye_displacement_mm=.01,
            max_displacement_mm=20.1,skin_thickness_error_mm=.01,bound_difference_mm=0.,solve_seconds=11.).items():
        assert gates({**good,k:v}),k
    print("PASS KAS2 TUR2 selftest: signed winding, exact closest cube, 10 gate faults",flush=True)


def audit_export(solver,pr,p,support,fat_outer,mat):
    # All arrays correspond bitwise to emitted float32 values.
    p=p.astype(float);support=support.astype(float);fat_outer=fat_outer.astype(float)
    a=sc.audit(p,support,solver.tri,reverse=True)
    pts=np.vstack([p,p[solver.tri].mean(1)])
    d=solver.model.bones.evaluate(pts,mat);j=int(np.argmin(d))
    actual=sl.layer_volume(support,fat_outer,solver.tri)
    return dict(support_inside_vertices=a["count"],support_p99_mm=a["p99_mm"],support_max_mm=a["max_mm"],
                support_over2_vertices=a["over2"],nearest_outward_conflicts=a["nearest_outward_conflict"],
                support_inside_positive_winding=a["inside_positive_winding"],
                support_inside_negative_winding=a["inside_negative_winding"],
                support_even_nonzero_winding=a["even_nonzero_winding"],
                reverse_support_outside=a["reverse_outside_count"],
                reverse_support_outside_p99_mm=a["reverse_outside_p99_mm"],
                reverse_support_outside_max_mm=a["reverse_outside_max_mm"],
                reverse_support_outside_over2=a["reverse_outside_over2"],
                reverse_support_nonunit_winding=a["reverse_nonunit_winding_count"],
                bone_vertex_centroid_mm=float(np.maximum(0,-d).max()*1000),
                bone_worst_point_m=pts[j].tolist(),bone_worst_is_triangle_center=bool(j>=len(p)),
                bone_vertex_centroid_samples=len(pts),
                export_fat_volume_cm3=actual*1e6,
                export_fat_volume_error_pct=abs(actual/solver.reference_fat_volume-1)*100)


def run(base,source,out,only=None,viewer=True):
    start=time.perf_counter();oldphys=ROOT/"docs/dev/.captures/kat2_layer_review/layer_geometry.npz"
    frozen_hash=hashlib.sha256(source.read_bytes()).hexdigest();base_hash=hashlib.sha256(base.read_bytes()).hexdigest()
    physical_hash=hashlib.sha256(oldphys.read_bytes()).hexdigest()
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text("utf8"))
    with np.load(base,allow_pickle=False) as z:mesh=dict(points=z["points"].astype(float),faces=z["faces"],weights=z["weights"].astype(float))
    with np.load(source,allow_pickle=False) as z:frozen={k:z[k] for k in z.files}
    # ÖNB deliberately changed the accepted source geometry and can be
    # asymmetric. Never reconstruct a new symmetric muscle partition on it.
    # Carry the original signed scalar fields through the *same* explicit
    # source triangles used by the ÖNB R/K transfer. The archived physical
    # model supplies only attachment paths and group IDs, not new volumes.
    oldbase=ROOT/"docs/dev/.captures/kat2_layer_review/base_fixed.npz"
    with np.load(oldbase,allow_pickle=False) as z:
        prior=dict(points=z["points"].astype(float),faces=z["faces"],weights=z["weights"].astype(float))
    model=ml.CurveMuscleLayer(rig,body,prior)
    _,old_field,_,_=bc.subdivide(model.map.p,model.part.fields,model.map.q.tolist())
    with np.load(source.with_name("source_map.npz"),allow_pickle=False) as z:
        ref=z["source_refs"];bary=z["source_bary"]
    field=np.einsum("ni,nig->ng",bary,old_field[ref])
    frozen["dense_group_fields"]=field
    model.mesh=mesh;model.map.p=mesh["points"];model.map.q=np.asarray(mesh["faces"],int)
    model.part.fields=field[:len(mesh["points"])]
    solver=sl.SkinLayerRound2(model,frozen)
    print("TUR2 setup",round(time.perf_counter()-start,3),"s",len(solver.p),
          "fixed_eye",int(solver.eye_locked.sum()),"fat_ref_cm3",solver.reference_fat_volume*1e6,flush=True)
    setup=time.perf_counter()-start
    arrays={};layers={};game={};measure={};t=solver.tri.astype(np.int32);coarse_q=model.map.q
    rnorm,_,_,_=ag.measures(model.map.p[coarse_q])
    for name,mat,e,frame in poses(rig):
        if only and name!=only:continue
        begin=time.perf_counter();pr=solver.prepare(mat,e)
        print("TUR2 support",name,json.dumps(pr["nested"]),flush=True)
        u=solver.solve(pr,False);b=solver.solve(pr,True);solvetime=time.perf_counter()-begin
        print("TUR2 solved",name,round(solvetime,3),"s",flush=True)
        diff=np.linalg.norm(u["points"]-b["points"],axis=1)
        support=pr["support"].astype(np.float32)
        arrays[name+"_base_points"]=pr["base"].astype(np.float32);arrays[name+"_triangles"]=t
        layers[name+"_support"]=support;layers[name+"_matrices"]=mat
        for tag,result in (("unbound",u),("bound",b)):
            p=result["points"].astype(np.float32);f=result["fat_outer"].astype(np.float32)
            arrays[name+"_"+tag+"_points"]=p
            layers[name+"_"+tag+"_fat_outer"]=f
            layers[name+"_"+tag+"_fat_thickness"]=result["fat_thickness"].astype(np.float32)
            result["metric"].update(audit_export(solver,pr,p,support,f,mat),
                bound_difference_mm=float(diff.max()*1000),bound_difference_p95_mm=float(np.percentile(diff,95)*1000),
                solve_seconds=solvetime,
                protected_eye_displacement_mm=float(np.linalg.norm(p[solver.eye_locked]-arrays[name+"_base_points"][solver.eye_locked],axis=1).max(initial=0)*1000))
            g,delta,norm=game_bake(solver,pr,result["points"])
            game[name+"_"+tag+"_points"]=g.astype(np.float32);game[name+"_"+tag+"_delta"]=delta.astype(np.float32);game[name+"_"+tag+"_normals"]=norm.astype(np.float32)
            _,corners,_,ang=ag.measures(g[coarse_q]);wf=model.mesh["weights"][coarse_q].mean(1)
            rot=(wf@mat[:,:,:3].reshape(len(mat),9)).reshape(-1,3,3);ex=np.einsum("nij,nj->ni",rot,rnorm)
            result["metric"]["game_min_angle_deg"]=float(ang.min())
            result["metric"]["game_inverted_quads"]=int(np.any(np.einsum("nki,ni->nk",corners,ex)>=-1e-14,axis=1).sum())
            result["metric"]["failures"]=gates(result["metric"])
        elapsed=time.perf_counter()-begin
        measure[name]=dict(effort=e,frame_index=frame,solve_seconds=solvetime,elapsed_with_independent_audit_s=elapsed,
                           bound=b["metric"],unbound=u["metric"])
        for tag,result in (("unbound",u),("bound",b)):
            a=result["metric"]
            print("TUR2",name,tag,"P99",round(a["support_p99_mm"],3),"n",a["support_inside_vertices"],
                  "max",round(a["support_max_mm"],3),"bone",round(a["bone_vertex_centroid_mm"],3),
                  "strain",round(a["strain_p95_pct"],3),"fat%",round(a["export_fat_volume_error_pct"],5),
                  "eye",a["protected_eye_displacement_mm"],"reverse",a["reverse_support_outside"],
                  "fail",a["failures"],flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"kas2_compare.npz",**arrays)
    np.savez_compressed(out/"kas2_geometry.npz",triangles=t,skin_thickness=solver.maps["skin"].astype(np.float32),
        reference_fat_volume=solver.reference_fat_volume,bind=solver.maps["bind"],slide=solver.maps["slide"],
        bone_anchor=solver.maps["bone_anchor"],eye_protected=solver.eye_locked,**layers)
    np.savez_compressed(out/"kas2_game_bake.npz",quads=coarse_q.astype(np.int32),**game)
    total=time.perf_counter()-start
    report=dict(setup_seconds=setup,total_seconds_before_viewer=total,dense_vertices=len(solver.p),dense_triangles=len(t),
        exact_weights_error=float(np.max(abs(solver.w-frozen["rest_weights"]))),
        source_base_unchanged=hashlib.sha256(base.read_bytes()).hexdigest()==base_hash,
        source_frozen_unchanged=hashlib.sha256(source.read_bytes()).hexdigest()==frozen_hash,
        physical_muscle_archive_unchanged=hashlib.sha256(oldphys.read_bytes()).hexdigest()==physical_hash,
        eye_locked_vertices=int(solver.eye_locked.sum()),reference_fat_cm3=solver.reference_fat_volume*1e6,
        previous_round_reference_fat_cm3=24935.31595613363,poses=measure,viewer={})
    if viewer:
        va=dict(rest_base_points=solver.p.astype(np.float32),rest_triangles=t,rest_weights=solver.w)
        for e in (0,1):
            now=time.perf_counter();pr=solver.prepare(model.identity,float(e));res=solver.solve(pr,True)
            va["rest_effort"+str(e)+"_points"]=res["points"].astype(np.float32)
            va["rest_support"+str(e)+"_points"]=pr["support"].astype(np.float32)
            eye=float(np.linalg.norm(va["rest_effort"+str(e)+"_points"][solver.eye_locked]-va["rest_base_points"][solver.eye_locked],axis=1).max(initial=0)*1000)
            report["viewer"][str(e)]=dict(seconds=time.perf_counter()-now,protected_eye_displacement_mm=eye)
            print("VIEWER TUR2",e,round(time.perf_counter()-now,3),"s",flush=True)
        np.savez_compressed(out/"kas2_viewer.npz",**va)
    (out/"measured.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    fail={k:v["bound"]["failures"] for k,v in measure.items() if v["bound"]["failures"]}
    print("KAS2 TUR2", "PASS" if not fail else "FAIL",json.dumps(fail),flush=True)
    return int(bool(fail))


if __name__=="__main__":
    cap=ROOT/"docs/dev/.captures"
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,default=cap/"onb1_review/base.npz")
    ap.add_argument("--frozen",type=Path,default=cap/"onb1_review/frozen.npz")
    ap.add_argument("--out",type=Path,default=cap/"kas2b_round2_review")
    ap.add_argument("--only",choices=["rest","walk","gallop","graze"]);ap.add_argument("--no-viewer",action="store_true")
    ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test()
    else:raise SystemExit(run(a.base,a.frozen,a.out,a.only,not a.no_viewer))
