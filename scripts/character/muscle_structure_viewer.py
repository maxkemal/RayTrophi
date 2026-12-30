"""Bake KAS-1 review as independent closed plates and bones. No skin or live solver."""
import base64
import gzip
import json
from pathlib import Path
import numpy as np
import body_viewer as bv

def geometry(label,side,layer,points,tri):
    def pack(v,dtype):return base64.b64encode(np.asarray(v,dtype=dtype).tobytes()).decode("ascii")
    p=np.asarray(points)
    if np.max(np.abs(p))>=3.2767:raise ValueError("review position overflow")
    kind="<u2" if len(p)<65536 else "<u4"
    return [label,side,layer,pack(np.rint(p*10000),"<i2"),pack(tri,kind),int(kind[-1])]


def bake_mode(out,mode,picks):
    import anatomy_muscle as am
    import rig_motion as rm
    import time
    start=time.perf_counter()
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    profile=json.loads((rm.ASSETS/"anatomy/horse.json").read_text("utf8"))
    m=am.MuscleStructure(rig,profile,mode)
    clip=bv.clips(rig,["gallop"])["gallop"]
    for fno,idx in enumerate([None]+picks):
        mats=m.eye if idx is None else bv.matrices(rig,clip["frames"][idx])
        meshes=[];volume={};env=0.
        for b in m.bones:
            tr=mats[b["joint"]];p=b["points"]@tr[:,:3].T+tr[:,3]
            meshes.append(geometry(b["id"],b["side"],"bone",p,b["triangles"]))
        for side in ("left","right"):
            heads=m.solve(side,None if idx is None else mats)
            for h in heads:
                meshes.append(geometry(h["id"]+"/"+h["head"],side,"belly",h["points"],h["triangles"]))
                for band in h["attachments"]:
                    meshes.append(geometry(h["id"]+"/"+h["head"],side,"attachment",band["points"],band["triangles"]))
                if side=="left":volume[h["id"]]=volume.get(h["id"],0.)+am._signed_volume(h["points"],h["triangles"])*1e6
            if side=="left":env=heads[0]["envelope_volume"]
        blob=json.dumps(meshes,separators=(",",":")).encode("ascii")
        payload=base64.b64encode(gzip.compress(blob,compresslevel=2,mtime=0)).decode("ascii")
        (out/(mode+"_pose_%02d.js"%fno)).write_text("window.KAS['"+mode+"']["+str(fno)+"]='"+payload+"';","ascii")
        worst=max(abs(volume[h["id"]]/h["target_cm3"]-1)*100 for h in m.spec["muscles"])
        print("baked",mode,fno,idx,len(meshes),len(payload),"elapsed",round(time.perf_counter()-start,2),
              "left_volume_error_pct",round(worst,3),"left_gap_pct",round((env-sum(volume.values())*1e-6)/env*100,3),flush=True)


def write(out,rig,model):
    from concurrent.futures import ProcessPoolExecutor
    import rig_motion as rm
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=out/"full_legacy_viewer.html"
    if (out/"viewer.html").exists() and not old.exists():
        old.write_bytes((out/"viewer.html").read_bytes())
    profile=json.loads((rm.ASSETS/"anatomy/horse.json").read_text("utf8"))
    clip=bv.clips(rig,["gallop"])["gallop"]
    choices=[("groups",[0,22]),("full",[22])]
    manifest={}
    for mode,picks in choices:
        key="groups" if mode=="groups" else "muscles"
        manifest[mode]=dict(names=[m["id"] for m in profile["muscle_structure"][key]],frames=picks,
                            count=len(clip["frames"]),seconds=clip["seconds"])
    page=Path(__file__).with_suffix(".html").read_text("utf8")
    (out/"viewer.html").write_text(page.replace("/*MANIFEST*/null",json.dumps(manifest)),"utf8")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(bake_mode,out,mode,picks) for mode,picks in choices]
        for job in jobs:job.result()
    return out/"viewer.html"
