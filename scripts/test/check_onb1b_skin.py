"""ÖNB-1B phase 4: fresh true cage rebase, exactly ONE existing KAS-2
routine run, then fixed-domain sharp-edge audit and matched comparisons.

No solver tuning or new physical muscle fitting. Old archives untouched.
Run with --run only after both coarse shape and head weight sources ready.
--audit-only inspects an existing routine result without solving again.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
CAP=ROOT/"docs/dev/.captures"
sys.path.insert(0,str(ROOT/"scripts/character"))
sys.path.insert(0,str(ROOT/"scripts/test"))
sys.path.insert(0,str(CAP/"kat2_review"))
import body_viewer as bv
import rig_motion as rm
import rebase_kaval_skin as rebase
import check_skin_layer_round2 as kas2
import render_map as renderer

PRIOR=CAP/"kas2b_round2_review"
OLD_BASE=CAP/"onb1_review"
KAVAL=CAP/"kaval1_review"


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def hashes():
    paths=[CAP/"kat2_layer_review/layer_geometry.npz",CAP/"kat2b_review/layer_compare.npz",
           KAVAL/"base.npz",KAVAL/"frozen.npz",KAVAL/"source_map.npz",KAVAL/"kas2_viewer.npz",
           OLD_BASE/"base.npz",OLD_BASE/"frozen.npz",OLD_BASE/"source_map.npz",OLD_BASE/"kas2_viewer.npz",
           PRIOR/"kas2_compare.npz",PRIOR/"kas2_geometry.npz",PRIOR/"kas2_viewer.npz",PRIOR/"measured.json"]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def render_pair(old,new,pose,direction,path,height=840):
    # Actual solved arrays and each mesh's own topology; shared camera,
    # scale, lighting and world origin, smooth corner-normal shading.
    models=[]
    for data in (old,new):
        p=data[pose+"_bound_points"];t=data[pose+"_triangles"]
        models.append(renderer.mesh(dict(points=p,triangles=t,colors=np.tile([.74,.74,.74],(len(p),1)))))
    rot=renderer.camera(direction);fr=renderer.fit(models,[rot],height)
    pics=[renderer.render(x,rot,fr) for x in models]
    w,h=pics[0].size;header=38
    im=Image.new("RGB",(2*w+1,h+header),(20,24,31));draw=ImageDraw.Draw(im)
    try:font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",20)
    except OSError:font=ImageFont.load_default()
    for k,caption in enumerate(("ONB-1 / KAS-2 tur 2", "ONB-1B / ayni KAS-2 rutin")):
        x=k*(w+1);im.paste(pics[k],(x,header))
        draw.text((x+w//2,header//2),caption,fill=(230,230,230),font=font,anchor="mm")
    draw.line((w,0,w,h+header),fill=(95,99,104))
    im.save(path)


def audit(out):
    # Same exact region selector authored by ÖNB-1B coarse-shape worker.
    from onb1b_fore_review import edge_metrics
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    a=load(KAVAL/"frozen.npz");b=load(OLD_BASE/"frozen.npz");c=load(out/"frozen.npz")
    old=load(PRIOR/"kas2_compare.npz");new=load(out/"kas2_compare.npz")
    cases={
      "kaval_base":(a["rest_base_points"],a["rest_triangles"],a["rest_weights"]),
      "onb1_base":(b["rest_base_points"],b["rest_triangles"],b["rest_weights"]),
      "kas2_tur2_old":(old["rest_bound_points"],old["rest_triangles"],b["rest_weights"]),
      "onb1b_base_before_routine":(c["rest_base_points"],c["rest_triangles"],c["rest_weights"]),
      "onb1b_after_same_kas2_routine":(new["rest_bound_points"],new["rest_triangles"],c["rest_weights"])}
    sharp={name:edge_metrics(p,t,w,rig) for name,(p,t,w) in cases.items()}
    d0=json.loads((PRIOR/"measured.json").read_text("utf8"));d1=json.loads((out/"measured.json").read_text("utf8"))
    go=load(PRIOR/"kas2_geometry.npz");gn=load(out/"kas2_geometry.npz")
    comparison={}
    for k in ("rest","walk","gallop","graze"):
        oldm=d0["poses"][k]["bound"];newm=d1["poses"][k]["bound"]
        comparison[k]=dict(old_frame=d0["poses"][k]["frame_index"],new_frame=d1["poses"][k]["frame_index"],
            exact_same_pose=bool(np.array_equal(go[k+"_matrices"],gn[k+"_matrices"])),
            old_inside=oldm["support_inside_vertices"],new_inside=newm["support_inside_vertices"],
            old_inside_p99_mm=oldm["support_p99_mm"],new_inside_p99_mm=newm["support_p99_mm"],
            old_bone_mm=oldm["bone_vertex_centroid_mm"],new_bone_mm=newm["bone_vertex_centroid_mm"],
            old_strain_pct=oldm["strain_p95_pct"],new_strain_pct=newm["strain_p95_pct"],
            new_fat_volume_error_pct=newm["export_fat_volume_error_pct"],
            new_eye_displacement_mm=newm["protected_eye_displacement_mm"],
            new_solve_seconds=newm["solve_seconds"])
    report=dict(region="worker onb1b_fore_review.edge_metrics; same spatial region on all actual meshes",
                routine_only=True,sharp=sharp,comparison=comparison)
    (out/"kas2_routine_audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    render_pair(old,new,"rest",(.75,-.48,1.),out/"rest_front_under_old_new.png")
    render_pair(old,new,"graze",(1.,0.,0.),out/"graze_side_old_new.png")
    print("ONB1B routine actual metrics",json.dumps(report,ensure_ascii=False),flush=True)


def run(out):
    out=Path(out)
    if (out/"measured.json").exists():
        raise ValueError("one routine already measured in destination; use --audit-only")
    preserved=hashes()
    rebase.run(out)
    shutil.copyfile(out/"kas2_viewer.npz",out/"kas2_viewer_transferred.npz")
    result=kas2.run(out/"base.npz",out/"frozen.npz",out,None,True)
    assert hashes()==preserved,"historical source/archive changed"
    (out/"historical_hashes.json").write_text(json.dumps(preserved,indent=2),encoding="utf8")
    audit(out)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=CAP/"onb1b_review")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--audit-only",action="store_true")
    a=ap.parse_args()
    if a.run==a.audit_only:ap.error("choose --run (one fresh source routine) or --audit-only")
    if a.audit_only:audit(a.out)
    else:raise SystemExit(run(a.out))
