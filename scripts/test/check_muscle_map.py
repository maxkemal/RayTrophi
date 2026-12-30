"""KAT-2 stage 1 test: real manual closed curves on the saved AĞ-1 skin.

The checker never repairs components or edits the map. --npz audits the exact
original map artifact even while the separate AĞ-2 task changes its own files.
"""
from pathlib import Path
import sys
import json
import argparse
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/character"))
import muscle_map as mm
import rig_motion as rm
import body_viewer as bv


def gates(m):
    return [name for ok,name in [
        (m["groups"]==20,"8 hind + 12 body groups"),
        (not m["disconnected_groups"] and not m["empty_groups"],"one support component per side"),
        (m["overlap_vertices"]==0,"exclusive vertex field"),
        (m["painted_belly_faces"]==0,"bare abdomen"),
        (m["painted_bare_vertices"]==0,"explicit bare landmarks"),
        (m["mirror_error"]==0,"exact mirrored field"),
        (m["self_intersections"]==0 and m["max_closure_tangent_error"]<1e-10,"closed smooth non-selfcrossing curves"),
        (m["semimembranosus_lateral_visible_vertices"]==0,"medial-only semimembranosus"),
        (m["masseter_eye_clearance_mm"]>0,"masseter stays outside projected eye"),
        (m["pinned_reference_unchanged"],"exact original AĞ-1 reference"),
        (m["expected_names"],"group IDs match approved anatomy data"),
        (m["mesh_unchanged"],"original skin coordinates and topology unchanged"),
        (m["weight_export_error"]<=.0001 and m["color_export_error"]<=.0001,"same exported field"),
        (m["weight_range"],"finite weights RGB in range")
    ] if not ok]


def self_test():
    # Signed contour distance on a real authored polygon, not a label flood.
    poly=np.array([[0.,0.],[1,0],[1,1],[0,1]])
    pts=np.array([[.5,.5],[1.1,.5],[-.1,.5],[.01,.01]])
    d=mm.signed_distance(pts,poly,.2)
    assert np.allclose(d,[.5,-.1,-.1,.01])
    assert np.allclose(mm.smoothstep(np.array([-1.,0.,.5,1.,2.])),[0,0,.5,1,1])
    # Exact exclusivity of authored signed-mask precedence.
    raw=np.array([[.04,.02],[-.02,.03],[0.,0.]])
    a=mm.smoothstep(raw[:,0]/.02);b=mm.smoothstep(np.minimum(raw[:,1],-raw[:,0])/.02)
    assert np.all((np.c_[a,b]>0).sum(axis=1)<=1)
    good=dict(groups=20,disconnected_groups=[],empty_groups=[],overlap_vertices=0,painted_belly_faces=0,
              painted_bare_vertices=0,mirror_error=0.,self_intersections=0,max_closure_tangent_error=0.,
              semimembranosus_lateral_visible_vertices=0,masseter_eye_clearance_mm=10.,pinned_reference_unchanged=True,expected_names=True,mesh_unchanged=True,
              weight_export_error=0.,color_export_error=0.,weight_range=True)
    assert not gates(good)
    for key,bad in dict(groups=19,disconnected_groups=["ST"],empty_groups=["BF"],overlap_vertices=1,painted_belly_faces=1,
        painted_bare_vertices=1,mirror_error=.0001,self_intersections=1,max_closure_tangent_error=.01,
        semimembranosus_lateral_visible_vertices=1,masseter_eye_clearance_mm=-1.,pinned_reference_unchanged=False,expected_names=False,mesh_unchanged=False,
        weight_export_error=.001,color_export_error=.001,weight_range=False).items():assert gates({**good,key:bad}),key
    print("PASS KAT-2 self-test: signed curve, smooth taper, exclusive mask and 17 failure injections")


def run(path=None,reference=None,species="horse"):
    start=time.perf_counter()
    rig=bv.Recorder(json.loads((rm.ASSETS/f"rigs/{species}.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/f"bodies/{species}.json").read_text("utf8"))
    if path:
        with np.load(path,allow_pickle=False) as z:old={k:z[k] for k in z.files}
        model=mm.MuscleMap(rig,body,mesh=mm.reference_mesh(reference or path))
    else:
        model=mm.MuscleMap(rig,body,mesh=mm.reference_mesh(reference) if reference else None);old=None
    data,m,per,curves=model.bake()
    if old is None:old=data
    # Test the actual exported field as well as independently recomputed curves
    # from the saved original (float32 storage tolerance).
    w=old["weights"];v=old["colors"]
    m["mesh_unchanged"]=bool(np.array_equal(old["points"],data["points"]) and np.array_equal(old["triangles"],data["triangles"]))
    m["pinned_reference_unchanged"]=True
    if reference:
        with np.load(reference,allow_pickle=False) as z:
            m["pinned_reference_unchanged"]=bool(np.array_equal(z["points"],old["points"]) and np.array_equal(z["triangles"],old["triangles"]))
    eye=np.asarray(body["eye"]["center"]);radius=body["eye"]["radius"]
    j=list(old["groups"]).index("masseter_group"); active=(w[:,j]>0)
    m["masseter_eye_clearance_mm"]=float(1000*(np.linalg.norm(old["points"][active][:,[1,2]]-eye[[1,2]],axis=1).min()-radius)) if active.any() else -1.
    m["weight_range"]=bool(np.isfinite(w).all() and np.isfinite(v).all() and w.min()>=0 and w.max()<=1 and v.min()>=0 and v.max()<=1)
    m["weight_export_error"]=float(abs(w-data["weights"]).max());m["color_export_error"]=float(abs(v-data["colors"]).max())
    m["overlap_vertices"]=max(m["overlap_vertices"],int(np.count_nonzero((w>0).sum(axis=1)>1)))
    m["mirror_error"]=max(m["mirror_error"],float(abs(w-w[model.mirror]).max()))
    raw_bare=np.full(len(model.left),-1.)
    for c in model.spec["bare_curves"]:raw_bare=np.maximum(raw_bare,model._margin(c)[0])
    ids=model.left[raw_bare>0];ids=np.unique(np.r_[ids,model.mirror[ids]])
    m["explicit_bare_vertices"]=int(len(ids));m["painted_bare_vertices"]=int(np.count_nonzero(w[ids].max(axis=1)>0))
    hind=json.loads((rm.ASSETS/"anatomy/horse.json").read_text("utf8"))["muscle_structure"]["groups"] if species=="horse" else []
    torso=json.loads((rm.ASSETS/f"anatomy/{species}_body.json").read_text("utf8"))["muscle_groups"]
    expected={g["id"] for g in hind+torso if not g["filler"]}
    m["expected_names"]=bool(set(old["groups"].tolist())==expected==set(data["groups"].tolist()))
    f=model.p[model.q];areas=.5*(np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1)+np.linalg.norm(np.cross(f[:,2]-f[:,0],f[:,3]-f[:,0]),axis=1))
    m["painted_area_fraction"]=float(areas[np.any(w[model.q].sum(axis=2)>0,axis=1)].sum()/areas.sum())
    m["weighted_area_fraction"]=float((w[model.q].sum(axis=2).mean(axis=1)*areas).sum()/areas.sum())
    m["transition_face_count"]=int(np.count_nonzero((w[model.q]>0).any(axis=1).sum(axis=1)>1))
    lf=f[:,:,0].mean(axis=1)>0
    for j,name in enumerate(data["groups"]):
        per[name]["left_weighted_area_cm2"]=float(1e4*np.sum(areas[lf]*w[model.q[lf],j].mean(axis=1)))
    elapsed=time.perf_counter()-start;m["elapsed_s"]=elapsed
    print("per group",json.dumps(per),flush=True);print("metrics",json.dumps(m),flush=True)
    failed=gates(m);print("PASS KAT-2 MAP" if not failed else "FAIL KAT-2 MAP: "+", ".join(failed),flush=True)
    return int(bool(failed))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--self-test",action="store_true");ap.add_argument("--npz",type=Path);ap.add_argument("--reference",type=Path);ap.add_argument("--species",default="horse");a=ap.parse_args()
    if a.self_test:self_test()
    else:raise SystemExit(run(a.npz,a.reference,a.species))
